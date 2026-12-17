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
	using reading = std::optional<ns>;

	// Use the same field order for transposing the node profiles and for exchanging them over MPI.
	template <typename Timestamp>
	constexpr auto timestamp_members() {
		using fields = experimental::event_timestamps<Timestamp>;
		return std::array{&fields::submit, &fields::task_build_begin, &fields::task_build_end, &fields::command_build_begin, &fields::command_build_end,
		    &fields::instruction_build_begin, &fields::instruction_build_end, &fields::copy_begin, &fields::copy_end, &fields::network_begin,
		    &fields::network_end, &fields::transfer_begin, &fields::transfer_end, &fields::kernel_submit_begin, &fields::kernel_submit_end,
		    &fields::command_submit, &fields::command_start, &fields::command_end, &fields::host_task_start, &fields::host_task_end, &fields::complete};
	}

	constexpr auto profile_fields = timestamp_members<reading>();

	// Differences of readings on one clock fit in a signed duration even when the native unsigned counter crosses the signed boundary.
	ns difference(const ns end, const ns begin) { return ns(static_cast<ns::rep>(static_cast<uint64_t>(end.count()) - static_cast<uint64_t>(begin.count()))); }

} // namespace

namespace experimental {

	size_t aggregate_timestamp::count() const {
		return std::count_if(m_values.begin(), m_values.end(), [](const auto& t) { return t.has_value(); });
	}

	reading aggregate_timestamp::first() const {
		reading earliest;
		for(const auto& t : m_values) {
			if(t && (!earliest || *t < *earliest)) { earliest = t; }
		}
		return earliest;
	}

	reading aggregate_timestamp::last() const {
		reading latest;
		for(const auto& t : m_values) {
			if(t && (!latest || *t > *latest)) { latest = t; }
		}
		return latest;
	}

	std::optional<aggregate_timestamp::average_duration> aggregate_timestamp::mean() const {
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

	std::optional<aggregate_timestamp::average_duration> aggregate_timestamp::median() const {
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

	aggregate_timestamp aggregate_timestamp::operator-(const aggregate_timestamp& earlier) const {
		if(m_domain != earlier.m_domain) { throw std::invalid_argument("Cannot subtract profiling timestamps from different clock domains."); }
		if(m_values.size() != earlier.m_values.size()) { throw std::invalid_argument("Cannot subtract profiling timestamps with different node counts."); }

		// In local mode the display offsets can have a different origin for each submission.
		const auto& ends = m_local_readings.empty() ? m_values : m_local_readings;
		const auto& begins = earlier.m_local_readings.empty() ? earlier.m_values : earlier.m_local_readings;
		aggregate_timestamp result;
		result.m_values.resize(ends.size());
		for(size_t i = 0; i < ends.size(); ++i) {
			if(ends[i] && begins[i]) { result.m_values[i] = difference(*ends[i], *begins[i]); }
		}
		return result;
	}

	aggregated_event::aggregated_event(std::vector<event_profile> profiles) : m_profiles(std::move(profiles)) {
		if(m_profiles.empty()) { throw std::invalid_argument("An aggregated event requires at least one node profile."); }
		const bool shared = m_profiles.front().calibration.has_value();
		for(size_t i = 0; i < m_profiles.size(); ++i) {
			const auto& p = m_profiles[i];
			if(p.node_id != i || p.task_id != m_profiles.front().task_id || p.calibration.has_value() != shared) {
				throw std::invalid_argument("Expected profiles in node order for the same submission and clock mode.");
			}
		}

		using domain = aggregate_timestamp::domain;
		constexpr auto aggregate_fields = timestamp_members<aggregate_timestamp>();
		for(size_t i = 0; i < profile_fields.size(); ++i) {
			const auto field = profile_fields[i];
			const bool device = field == &event_profile::command_submit || field == &event_profile::command_start || field == &event_profile::command_end;
			auto& column = this->*aggregate_fields[i];
			column.m_values.reserve(m_profiles.size());
			if(shared) {
				column.m_domain = domain::shared;
			} else {
				column.m_domain = device ? domain::local_device : domain::local_host;
				column.m_local_readings.reserve(m_profiles.size());
			}
			for(const auto& p : m_profiles) {
				auto value = p.*field;
				if(!shared) {
					column.m_local_readings.push_back(value);
					if(value) {
						const auto origin = device ? p.command_submit : p.submit;
						if(!origin) { throw std::invalid_argument("Missing time origin for a local profiling timestamp."); }
						value = difference(*value, *origin);
					}
				}
				column.m_values.push_back(value);
			}
		}
	}

	aggregated_event aggregate_event(const local_event& event) {
		if(!detail::runtime::has_instance()) { throw std::logic_error("Cannot aggregate an event without a Celerity runtime."); }
		return detail::runtime::get_instance().aggregate_event(event.m_profile);
	}

} // namespace experimental

namespace detail {

#if CELERITY_ENABLE_MPI
	namespace {

		// Use explicit fixed-width words, never the object representation of optional, chrono, or vector.
		// Task and node ids are already known from the collective. Each launch has nine words, in launch index order.
		constexpr size_t words_per_kernel = 9;

		std::vector<uint64_t> pack_profile(const experimental::event_profile& profile) {
			static_assert(profile_fields.size() <= 64);
			std::vector<uint64_t> words;
			words.reserve(1 + profile_fields.size() + 4 + words_per_kernel * profile.kernels.size());
			words.push_back(0); // presence mask
			const auto pack_time = [&](const ns t) { words.push_back(static_cast<uint64_t>(t.count())); };
			for(size_t i = 0; i < profile_fields.size(); ++i) {
				if(const auto value = profile.*profile_fields[i]) {
					words.front() |= uint64_t{1} << i;
					pack_time(*value);
				}
			}
			if(const auto& c = profile.calibration) {
				pack_time(c->host_origin);
				pack_time(c->age);
				pack_time(c->host_uncertainty);
				pack_time(c->device_uncertainty);
			}
			for(const auto& k : profile.kernels) {
				words.push_back(k.device_id);
				pack_time(k.kernel_submit_begin);
				pack_time(k.kernel_submit_end);
				pack_time(k.command_submit);
				pack_time(k.command_start);
				pack_time(k.command_end);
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
			const auto unpack_time = [&] { return ns(static_cast<ns::rep>(unpack())); };
			const auto mask = unpack();
			for(size_t i = 0; i < profile_fields.size(); ++i) {
				if((mask & (uint64_t{1} << i)) != 0) { profile.*profile_fields[i] = unpack_time(); }
			}
			if(mode == experimental::profiling_clock::shared) {
				profile.calibration = experimental::clock_calibration{unpack_time(), unpack_time(), unpack_time(), unpack_time()};
			}
			assert(words.size() % words_per_kernel == 0);
			profile.kernels.reserve(words.size() / words_per_kernel);
			while(!words.empty()) {
				profile.kernels.push_back({static_cast<size_t>(unpack()), profile.kernels.size(), unpack_time(), unpack_time(), unpack_time(), unpack_time(),
				    unpack_time(), unpack(), unpack(), unpack()});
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

		// Validate on all ranks before waiting. A mismatched task might itself require communication from a rank still holding it in lookahead.
		bool check_submission(const MPI_Comm comm, const size_t num_nodes, const submission_profile* const profile) {
			constexpr auto invalid = std::numeric_limits<uint64_t>::max();
			const auto tid = profile != nullptr ? profile->data.task_id : invalid;
			const bool local_pending = profile != nullptr && !profile->is_ready();
			const auto requests = gather_metadata(comm, num_nodes, std::array<uint64_t, 2>{tid, static_cast<uint64_t>(local_pending)});
			bool pending = false;
			for(size_t i = 0; i < num_nodes; ++i) {
				if(requests[2 * i] == invalid || requests[2 * i] != tid) {
					throw std::logic_error("All nodes must aggregate valid events for the same submission.");
				}
				pending |= requests[2 * i + 1] != 0;
			}
			return pending;
		}

		std::vector<experimental::event_profile> gather_profiles(
		    const MPI_Comm comm, const size_t num_nodes, submission_profile& profile, const experimental::profiling_clock mode) {
			std::vector<uint64_t> send;
			std::exception_ptr error;
			try {
				send = pack_profile(profile.get());
			} catch(...) { error = std::current_exception(); }

			// A zero size reports an extraction error to the other nodes, so none of them will wait in Allgatherv.
			const uint64_t local_size = send.size();
			const auto sizes = gather_metadata(comm, num_nodes, std::array{local_size});
			std::vector<int> counts(num_nodes);
			std::vector<int> offsets(num_nodes);
			int total = 0;
			for(size_t i = 0; i < num_nodes; ++i) {
				if(sizes[i] == 0) {
					if(error) std::rethrow_exception(error);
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
			MPI_Allgatherv(send.data(), static_cast<int>(local_size), MPI_UINT64_T, received.data(), counts.data(), offsets.data(), MPI_UINT64_T, comm);
			std::vector<experimental::event_profile> profiles;
			profiles.reserve(num_nodes);
			for(size_t i = 0; i < num_nodes; ++i) {
				profiles.push_back(unpack_profile(std::span(received).subspan(offsets[i], counts[i]), i, profile.data.task_id, mode));
			}
			return profiles;
		}

	} // namespace
#endif

	experimental::aggregated_event profiling_session::aggregate(runtime& rt, const std::shared_ptr<submission_profile>& profile) const {
		bool pending = profile && !profile->is_ready();
#if CELERITY_ENABLE_MPI
		if(m_communicator) { pending = check_submission(m_communicator->get_native(), m_num_nodes, profile.get()); }
#endif
		if(!profile) { throw std::logic_error("Cannot aggregate an empty local_event."); }
		if(pending) {
			rt.flush_scheduler();
			profile->wait();
		}
#if CELERITY_ENABLE_MPI
		if(m_communicator) { return experimental::aggregated_event(gather_profiles(m_communicator->get_native(), m_num_nodes, *profile, m_mode)); }
#endif
		return experimental::aggregated_event({profile->get()});
	}

} // namespace detail
} // namespace celerity
