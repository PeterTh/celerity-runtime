#include "profiling.h"

#include "profiling_session.h"
#include "runtime.h"
#include "submission_profile.h"
#include "version.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if CELERITY_ENABLE_MPI
#include <mpi.h>
#endif


namespace celerity {
namespace {

	using ns = std::chrono::nanoseconds;
	using experimental::device_timestamp;
	using experimental::host_timestamp;

	// Use the same field order for transposing the node profiles and for exchanging them over MPI.
	template <typename Host, typename Device>
	constexpr auto host_members() {
		using fields = experimental::event_timestamps<Host, Device>;
		return std::array{&fields::submit, &fields::task_build_begin, &fields::task_build_end, &fields::command_build_begin, &fields::command_build_end,
		    &fields::instruction_build_begin, &fields::instruction_build_end, &fields::copy_begin, &fields::copy_end, &fields::network_begin,
		    &fields::network_end, &fields::transfer_begin, &fields::transfer_end, &fields::kernel_submit_begin, &fields::kernel_submit_end,
		    &fields::host_task_start, &fields::host_task_end, &fields::complete};
	}

	template <typename Host, typename Device>
	constexpr auto device_members() {
		using fields = experimental::event_timestamps<Host, Device>;
		return std::array{&fields::command_submit, &fields::command_start, &fields::command_end};
	}

	// A timestamp that is added to event_timestamps but not to these lists would silently be missing from all aggregates.
	template <typename Members>
	constexpr bool all_distinct(const Members& members) {
		for(size_t i = 0; i < members.size(); ++i) {
			for(size_t j = i + 1; j < members.size(); ++j) {
				if(members[i] == members[j]) return false;
			}
		}
		return true;
	}
	struct host_byte {
		char value;
	};
	struct device_byte {
		char value;
	};
	static_assert(sizeof(experimental::event_timestamps<host_byte, device_byte>)
	                      == host_members<host_byte, device_byte>().size() + device_members<host_byte, device_byte>().size()
	                  && all_distinct(host_members<host_byte, device_byte>()) && all_distinct(device_members<host_byte, device_byte>()),
	    "host_members() and device_members() must list every member of event_timestamps exactly once");

	constexpr auto host_fields = host_members<std::optional<host_timestamp>, std::optional<device_timestamp>>();
	constexpr auto device_fields = device_members<std::optional<host_timestamp>, std::optional<device_timestamp>>();

	// Differences of readings on one clock fit in a signed duration even when the native unsigned counter crosses the signed boundary.
	ns difference(const ns end, const ns begin) { return ns(static_cast<ns::rep>(static_cast<uint64_t>(end.count()) - static_cast<uint64_t>(begin.count()))); }

	template <typename Value>
	size_t count_present(const std::vector<std::optional<Value>>& values) {
		return std::count_if(values.begin(), values.end(), [](const auto& v) { return v.has_value(); });
	}

	template <typename Value, typename Before>
	std::optional<Value> extremum(const std::vector<std::optional<Value>>& values, const Before before) {
		std::optional<Value> selected;
		for(const auto& v : values) {
			if(v && (!selected || before(*v, *selected))) { selected = v; }
		}
		return selected;
	}

} // namespace

namespace experimental {

	size_t aggregate_duration::num_readings() const { return count_present(m_values); }

	std::optional<ns> aggregate_duration::min() const { return extremum(m_values, std::less{}); }

	std::optional<ns> aggregate_duration::max() const { return extremum(m_values, std::greater{}); }

	std::optional<aggregate_duration::average_duration> aggregate_duration::mean() const {
		long double sum = 0;
		size_t n = 0;
		for(const auto& t : m_values) {
			if(t) {
				sum += t->count();
				++n;
			}
		}
		if(n == 0) return std::nullopt;
		return average_duration(sum / n);
	}

	std::optional<aggregate_duration::average_duration> aggregate_duration::median() const {
		std::vector<ns> present;
		present.reserve(m_values.size());
		for(const auto& t : m_values) {
			if(t) { present.push_back(*t); }
		}
		if(present.empty()) return std::nullopt;
		const auto middle = present.begin() + std::ssize(present) / 2;
		std::nth_element(present.begin(), middle, present.end());
		if(present.size() % 2 == 1) return *middle;
		const auto lower = *std::max_element(present.begin(), middle);
		return (average_duration(lower) + average_duration(*middle)) / 2;
	}

	template <typename Timestamp>
	size_t aggregate_timestamp<Timestamp>::num_readings() const {
		return count_present(m_values);
	}

	namespace {
		void require_shared_clocks(const bool shared) {
			if(!shared) {
				throw std::logic_error("Timestamps of different nodes are only comparable with shared profiling clocks. "
				                       "Subtract two aggregate timestamps to compare the readings on each node.");
			}
		}
	} // namespace

	template <typename Timestamp>
	std::optional<Timestamp> aggregate_timestamp<Timestamp>::first() const {
		require_shared_clocks(m_shared);
		return extremum(m_values, std::less{});
	}

	template <typename Timestamp>
	std::optional<Timestamp> aggregate_timestamp<Timestamp>::last() const {
		require_shared_clocks(m_shared);
		return extremum(m_values, std::greater{});
	}

	template <typename Timestamp>
	aggregate_duration aggregate_timestamp<Timestamp>::operator-(const aggregate_timestamp& earlier) const {
		if(m_shared != earlier.m_shared) { throw std::invalid_argument("Cannot subtract profiling timestamps from different clock modes."); }
		if(m_values.size() != earlier.m_values.size()) { throw std::invalid_argument("Cannot subtract profiling timestamps with different node counts."); }

		// Shared timestamps of different submissions can stem from different calibrations, whereas a node's own clock keeps running.
		const bool same_clock = !m_clock_readings.empty() && !earlier.m_clock_readings.empty();
		std::vector<std::optional<ns>> elapsed(m_values.size());
		for(size_t i = 0; i < elapsed.size(); ++i) {
			if(!m_values[i] || !earlier.m_values[i]) continue;
			elapsed[i] = same_clock ? difference(*m_clock_readings[i], *earlier.m_clock_readings[i])
			                        : difference(m_values[i]->time_since_epoch(), earlier.m_values[i]->time_since_epoch());
		}
		return aggregate_duration(std::move(elapsed));
	}

	template <typename Timestamp>
	aggregate_timestamp<host_timestamp> aggregate_timestamp<Timestamp>::to_host_time() const
	    requires std::same_as<Timestamp, device_timestamp>
	{
		if(!m_shared) { throw std::logic_error("Device timestamps can only be placed on the host timeline with shared profiling clocks."); }
		aggregate_timestamp<host_timestamp> converted;
		converted.m_shared = true;
		converted.m_values.reserve(m_values.size());
		for(const auto& t : m_values) {
			converted.m_values.push_back(t ? std::optional(host_timestamp(t->time_since_epoch())) : std::nullopt);
		}
		return converted;
	}

	template class aggregate_timestamp<host_timestamp>;
	template class aggregate_timestamp<device_timestamp>;

	aggregated_event::aggregated_event(std::vector<event_profile> profiles) : m_profiles(std::move(profiles)) {
		if(m_profiles.empty()) { throw std::invalid_argument("An aggregated event requires at least one node profile."); }
		const bool shared = m_profiles.front().calibration.has_value();
		for(size_t i = 0; i < m_profiles.size(); ++i) {
			const auto& p = m_profiles[i];
			if(p.node_id != i || p.task_id != m_profiles.front().task_id || p.calibration.has_value() != shared) {
				throw std::invalid_argument("Expected profiles in node order for the same submission and clock mode.");
			}
		}

		// With local clocks the values are the clock readings. With shared clocks, recover the readings so that intervals do not depend on the calibration.
		const auto transpose = [&](auto& column, const auto field, const auto& clock_reading) {
			column.m_shared = shared;
			column.m_values.reserve(m_profiles.size());
			if(shared) { column.m_clock_readings.reserve(m_profiles.size()); }
			for(const auto& p : m_profiles) {
				const auto& value = p.*field;
				column.m_values.push_back(value);
				if(shared) { column.m_clock_readings.push_back(value ? std::optional<ns>(clock_reading(p, *value)) : std::nullopt); }
			}
		};

		constexpr auto host_columns = host_members<aggregate_timestamp<host_timestamp>, aggregate_timestamp<device_timestamp>>();
		for(size_t i = 0; i < host_fields.size(); ++i) {
			transpose(this->*host_columns[i], host_fields[i],
			    [](const event_profile& p, const host_timestamp value) { return value.time_since_epoch() + p.calibration->host_origin; });
		}

		// The launch that determines a device timestamp also provides its reading. Profiles without launches (which the runtime never
		// produces for a submission with device timestamps) fall back to the calibrated value.
		const auto device_reading = [](const auto raw_member, const bool latest) {
			return [=](const event_profile& p, const device_timestamp value) {
				std::optional<uint64_t> raw;
				for(const auto& k : p.kernels) {
					if(!k.command_start) continue; // the device does not report timestamps
					if(!raw || (latest ? k.*raw_member > *raw : k.*raw_member < *raw)) { raw = k.*raw_member; }
				}
				return raw ? ns(static_cast<ns::rep>(*raw)) : value.time_since_epoch();
			};
		};
		static_assert(device_fields.size() == 3, "add the reading of the new device timestamp below");
		transpose(command_submit, &event_profile::command_submit, device_reading(&kernel_profile::raw_command_submit, false));
		transpose(command_start, &event_profile::command_start, device_reading(&kernel_profile::raw_command_start, false));
		transpose(command_end, &event_profile::command_end, device_reading(&kernel_profile::raw_command_end, true));
	}

	std::vector<aggregated_event> aggregate_events(const std::span<const local_event> events) {
		if(!detail::runtime::has_instance()) { throw std::logic_error("Cannot aggregate events without a Celerity runtime."); }
		std::vector<std::shared_ptr<detail::submission_profile>> profiles;
		profiles.reserve(events.size());
		for(const auto& event : events) {
			profiles.push_back(event.m_profile);
		}
		return detail::runtime::get_instance().aggregate_events(profiles);
	}

	aggregated_event aggregate_event(const local_event& event) { return std::move(aggregate_events(std::span(&event, 1)).front()); }

} // namespace experimental

namespace detail {

	using profile_span = std::span<const std::shared_ptr<submission_profile>>;

#if CELERITY_ENABLE_MPI
	namespace {

		// Use explicit fixed-width words, never the object representation of optional, chrono, or vector.
		// Task and node ids are already known from the collective. Each launch has twelve words, in launch index order.
		constexpr size_t words_per_kernel = 12;

		std::vector<uint64_t> pack_profile(const experimental::event_profile& profile) {
			static_assert(host_fields.size() + device_fields.size() <= 64);
			std::vector<uint64_t> words;
			words.reserve(1 + host_fields.size() + device_fields.size() + 4 + words_per_kernel * profile.kernels.size());
			words.push_back(0); // presence mask
			const auto pack_duration = [&](const ns t) { words.push_back(static_cast<uint64_t>(t.count())); };
			const auto pack_time = [&](const auto t) { pack_duration(t.time_since_epoch()); };
			size_t bit = 0;
			const auto pack_fields = [&](const auto& fields) {
				for(const auto field : fields) {
					if(const auto& value = profile.*field) {
						words.front() |= uint64_t{1} << bit;
						pack_time(*value);
					}
					++bit;
				}
			};
			pack_fields(host_fields);
			pack_fields(device_fields);
			if(const auto& c = profile.calibration) {
				pack_duration(c->host_origin);
				pack_duration(c->age);
				pack_duration(c->host_uncertainty);
				pack_duration(c->device_uncertainty);
			}
			for(const auto& k : profile.kernels) {
				words.push_back(k.device_id);
				pack_time(k.kernel_submit_begin);
				pack_time(k.kernel_submit_end);
				pack_time(k.complete);
				words.push_back(k.command_start.has_value() ? 1 : 0); // device timestamps are all present or all absent
				pack_time(k.command_submit.value_or(device_timestamp{}));
				pack_time(k.command_start.value_or(device_timestamp{}));
				pack_time(k.command_end.value_or(device_timestamp{}));
				pack_duration(k.device_clock_correction);
				words.push_back(k.raw_command_submit);
				words.push_back(k.raw_command_start);
				words.push_back(k.raw_command_end);
			}
			return words;
		}

		experimental::event_profile unpack_profile(
		    std::span<const uint64_t> words, const size_t nid, const size_t tid, const experimental::profiling_clock mode) {
			experimental::event_profile profile;
			profile.node_id = nid;
			profile.task_id = tid;
			const auto unpack = [&] {
				assert(!words.empty());
				const auto word = words.front();
				words = words.subspan(1);
				return word;
			};
			const auto unpack_duration = [&] { return ns(static_cast<ns::rep>(unpack())); };
			const auto unpack_host = [&] { return host_timestamp(unpack_duration()); };
			const auto unpack_device = [&] { return device_timestamp(unpack_duration()); };
			const auto mask = unpack();
			size_t bit = 0;
			for(const auto field : host_fields) {
				if((mask & (uint64_t{1} << bit++)) != 0) { profile.*field = unpack_host(); }
			}
			for(const auto field : device_fields) {
				if((mask & (uint64_t{1} << bit++)) != 0) { profile.*field = unpack_device(); }
			}
			if(mode == experimental::profiling_clock::shared) {
				profile.calibration = experimental::clock_calibration{unpack_duration(), unpack_duration(), unpack_duration(), unpack_duration()};
			}
			assert(words.size() % words_per_kernel == 0);
			profile.kernels.reserve(words.size() / words_per_kernel);
			while(!words.empty()) {
				auto& k = profile.kernels.emplace_back();
				k.device_id = static_cast<size_t>(unpack());
				k.launch_index = profile.kernels.size() - 1;
				k.kernel_submit_begin = unpack_host();
				k.kernel_submit_end = unpack_host();
				k.complete = unpack_host();
				const bool has_device_times = unpack() != 0;
				const std::array device_times{unpack_device(), unpack_device(), unpack_device()};
				if(has_device_times) {
					k.command_submit = device_times[0];
					k.command_start = device_times[1];
					k.command_end = device_times[2];
				}
				k.device_clock_correction = unpack_duration();
				k.raw_command_submit = unpack();
				k.raw_command_start = unpack();
				k.raw_command_end = unpack();
			}
			return profile;
		}

		// Exchange a small, fixed number of words per node before the variable-length payload.
		template <size_t N>
		std::vector<uint64_t> gather_metadata(const MPI_Comm comm, const size_t num_nodes, const std::array<uint64_t, N>& local) {
			std::vector<uint64_t> received(N * num_nodes);
			// NOLINTNEXTLINE(mpi-type-mismatch) clang-tidy looks through the uint64_t typedef for vector::data().
			MPI_Allgather(local.data(), N, MPI_UINT64_T, received.data(), N, MPI_UINT64_T, comm);
			return received;
		}

		// An order-dependent digest lets all nodes compare their requests with a fixed number of words.
		uint64_t digest_submissions(const profile_span profiles) {
			uint64_t digest = 0xcbf29ce484222325u;
			for(const auto& profile : profiles) {
				digest = (digest ^ (profile ? profile->data.task_id : 0)) * 0x100000001b3u;
			}
			return digest;
		}

		// Each event is preceded by its length. The total is at least one word unless the batch is empty, so zero can report a failure.
		struct packed_batch {
			std::vector<uint64_t> words;
			std::exception_ptr error;

			uint64_t size() const { return error ? 0 : words.size(); }
		};

		packed_batch pack_batch(const profile_span profiles) {
			packed_batch batch;
			try {
				for(const auto& profile : profiles) {
					const auto words = pack_profile(profile->get());
					batch.words.push_back(words.size());
					batch.words.insert(batch.words.end(), words.begin(), words.end());
				}
			} catch(...) { batch.error = std::current_exception(); }
			return batch;
		}

		std::vector<experimental::aggregated_event> gather_profiles(
		    const MPI_Comm comm, const size_t num_nodes, const profile_span profiles, const experimental::profiling_clock mode, runtime& rt) {
			constexpr uint64_t invalid = 1;
			constexpr uint64_t pending = 2;
			uint64_t local_state = 0;
			for(const auto& profile : profiles) {
				if(!profile) {
					local_state |= invalid;
				} else if(!profile->is_ready()) {
					local_state |= pending;
				}
			}

			// A node whose submissions have completed announces its payload size right away, which saves a collective operation in the common case.
			packed_batch send;
			if(local_state == 0) { send = pack_batch(profiles); }

			// Validate on all nodes before waiting. A mismatched task might itself require communication from a node still holding it in lookahead.
			const auto digest = digest_submissions(profiles);
			const auto requests = gather_metadata(comm, num_nodes, std::array<uint64_t, 4>{profiles.size(), digest, local_state, send.size()});
			bool any_pending = false;
			std::vector<uint64_t> sizes(num_nodes);
			for(size_t i = 0; i < num_nodes; ++i) {
				if(requests[4 * i] != profiles.size() || requests[4 * i + 1] != digest || (requests[4 * i + 2] & invalid) != 0) {
					throw std::logic_error("All nodes must aggregate valid events for the same submissions in the same order.");
				}
				any_pending |= (requests[4 * i + 2] & pending) != 0;
				sizes[i] = requests[4 * i + 3];
			}
			if(profiles.empty()) return {};

			if(any_pending) {
				rt.flush_scheduler();
				for(const auto& profile : profiles) {
					profile->wait();
				}
				if(local_state != 0) { send = pack_batch(profiles); }
				sizes = gather_metadata(comm, num_nodes, std::array{send.size()});
			}

			// A zero size reports an extraction error to the other nodes, so none of them will wait in Allgatherv.
			std::vector<int> counts(num_nodes);
			std::vector<int> offsets(num_nodes);
			int total = 0;
			for(size_t i = 0; i < num_nodes; ++i) {
				if(sizes[i] == 0) {
					if(send.error) std::rethrow_exception(send.error);
					throw std::runtime_error("Failed to query profiling data on another node.");
				}
				if(sizes[i] > static_cast<uint64_t>(std::numeric_limits<int>::max() - total)) {
					throw std::length_error("Aggregated profiling data exceeds the MPI count limit.");
				}
				counts[i] = static_cast<int>(sizes[i]);
				offsets[i] = total;
				total += counts[i];
			}

			std::vector<uint64_t> received(total);
			MPI_Allgatherv(
			    send.words.data(), static_cast<int>(send.words.size()), MPI_UINT64_T, received.data(), counts.data(), offsets.data(), MPI_UINT64_T, comm);

			// Every node sent its events in the same order, so advance one cursor per node.
			std::vector<std::span<const uint64_t>> remaining(num_nodes);
			for(size_t i = 0; i < num_nodes; ++i) {
				remaining[i] = std::span(received).subspan(offsets[i], counts[i]);
			}
			std::vector<experimental::aggregated_event> events;
			events.reserve(profiles.size());
			for(const auto& profile : profiles) {
				std::vector<experimental::event_profile> node_profiles;
				node_profiles.reserve(num_nodes);
				for(size_t i = 0; i < num_nodes; ++i) {
					const auto length = remaining[i].front();
					node_profiles.push_back(unpack_profile(remaining[i].subspan(1, length), i, profile->data.task_id, mode));
					remaining[i] = remaining[i].subspan(1 + length);
				}
				events.emplace_back(std::move(node_profiles));
			}
			return events;
		}

	} // namespace
#endif

	std::vector<experimental::aggregated_event> profiling_session::aggregate(runtime& rt, const profile_span profiles) const {
#if CELERITY_ENABLE_MPI
		if(m_communicator) { return gather_profiles(m_communicator->get_native(), m_num_nodes, profiles, m_mode, rt); }
#endif
		if(std::any_of(profiles.begin(), profiles.end(), [](const auto& profile) { return profile == nullptr; })) {
			throw std::logic_error("Cannot aggregate an empty local_event.");
		}
		if(std::any_of(profiles.begin(), profiles.end(), [](const auto& profile) { return !profile->is_ready(); })) {
			rt.flush_scheduler();
			for(const auto& profile : profiles) {
				profile->wait();
			}
		}
		std::vector<experimental::aggregated_event> events;
		events.reserve(profiles.size());
		for(const auto& profile : profiles) {
			events.emplace_back(std::vector{profile->get()});
		}
		return events;
	}

} // namespace detail
} // namespace celerity
