#pragma once

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>


namespace celerity {
class queue;
namespace detail {
	struct submission_profile;
}
} // namespace celerity

namespace celerity::experimental {

/// Shared timestamps estimate time since profiling started on node zero. Local timestamps use the issuing host and SYCL clocks independently.
enum class profiling_clock { shared, local };

/// Profile every submission of the Celerity runtime. Profiling is a property of the runtime, so call this on every node before the runtime starts:
/// before `runtime::init` and before constructing the first buffer, queue or host object. Starting the runtime then calibrates shared clocks.
/// Repeating the call for a running runtime with the same clock has no effect. Any other call after startup throws std::logic_error.
///
/// Profiles contain what the system can measure. A device without `sycl::aspect::queue_profiling` reports no device timestamps, and a dry run
/// reports the scheduling of its single process but no execution.
void enable_profiling(profiling_clock clock = profiling_clock::shared);

/// Tags readings of the host's steady clock. This is only a tag for std::chrono::time_point and cannot be read like a clock.
struct host_timeline {
	using duration = std::chrono::nanoseconds;
	using rep = duration::rep;
	using period = duration::period;
	using time_point = std::chrono::time_point<host_timeline>;
	static constexpr bool is_steady = true;
};

/// Tags readings of the clock behind SYCL event profiling information. Like `host_timeline`, this is only a tag.
struct device_timeline {
	using duration = std::chrono::nanoseconds;
	using rep = duration::rep;
	using period = duration::period;
	using time_point = std::chrono::time_point<device_timeline>;
	static constexpr bool is_steady = true;
};

/// With shared clocks, an estimate of the time since profiling started on node zero. With local clocks, a reading of the node's steady clock.
using host_timestamp = host_timeline::time_point;

/// With shared clocks, an estimate of the time since profiling started on node zero. With local clocks, a timestamp as reported by SYCL.
/// A distinct type, because the two clocks are unrelated with local clocks and related only through a calibration with shared clocks.
/// Subtracting or comparing a host and a device timestamp therefore does not compile. See `event_profile::to_host_time`.
using device_timestamp = device_timeline::time_point;

/// The calibration in effect at submission. Add host_origin to a shared host timestamp to recover its raw steady-clock value.
struct clock_calibration {
	std::chrono::nanoseconds host_origin;
	std::chrono::nanoseconds age;
	std::chrono::nanoseconds host_uncertainty;
	std::chrono::nanoseconds device_uncertainty; ///< Includes host_uncertainty. Neither estimate accounts for subsequent clock drift.
	                                             ///< Equal to host_uncertainty if no device reports timestamps.
};

/// Milestones of one submission. If a stage has multiple operations, begin/start/submit denote the earliest and end the latest timestamp.
template <typename HostTimestamp, typename DeviceTimestamp>
struct event_timestamps {
	HostTimestamp submit;
	HostTimestamp task_build_begin;
	HostTimestamp task_build_end;
	HostTimestamp command_build_begin;
	HostTimestamp command_build_end;
	HostTimestamp instruction_build_begin;
	HostTimestamp instruction_build_end;
	HostTimestamp copy_begin;
	HostTimestamp copy_end;
	HostTimestamp network_begin;
	HostTimestamp network_end;
	HostTimestamp transfer_begin;
	HostTimestamp transfer_end;
	HostTimestamp kernel_submit_begin;
	HostTimestamp kernel_submit_end;
	DeviceTimestamp command_submit;
	DeviceTimestamp command_start;
	DeviceTimestamp command_end;
	HostTimestamp host_task_start;
	HostTimestamp host_task_end;
	HostTimestamp complete;
};

/// One local device launch. The host observes that the launch executes between `kernel_submit_begin` and `complete`.
///
/// The command timestamps are those of the SYCL event. They are empty, and the raw values zero, if the device lacks `sycl::aspect::queue_profiling`.
/// The raw values preserve the unmodified SYCL timestamps even when using a shared clock.
///
/// A device clock can drift against the host clock after calibration. With shared clocks, the command timestamps are therefore adjusted where
/// they contradict the host's observations: `command_submit` is confined to the submission interval, and `command_start` and `command_end` are
/// moved together by `device_clock_correction`, so that the launch neither starts before `command_submit` nor ends after `complete`. Their
/// difference is never changed. If the launch cannot satisfy both limits, it keeps the first. With local clocks nothing is adjusted.
struct kernel_profile {
	size_t device_id;
	size_t launch_index;
	host_timestamp kernel_submit_begin; ///< The submission thread is about to submit the kernel to SYCL.
	host_timestamp kernel_submit_end;   ///< The SYCL submission returned.
	host_timestamp complete;            ///< The executor observed that the launch has completed.
	std::optional<device_timestamp> command_submit;
	std::optional<device_timestamp> command_start;
	std::optional<device_timestamp> command_end;
	std::chrono::nanoseconds device_clock_correction; ///< Zero if the device timestamps were consistent with the host's observations.
	uint64_t raw_command_submit;
	uint64_t raw_command_start;
	uint64_t raw_command_end;
};

/// Completed measurements on one node. Stages that did not occur on this node have empty timestamps.
struct event_profile : event_timestamps<std::optional<host_timestamp>, std::optional<device_timestamp>> {
	size_t node_id = 0;
	size_t task_id = 0;
	std::optional<clock_calibration> calibration; ///< Present only in shared clock mode.
	std::vector<kernel_profile> kernels;          ///< In instruction generation order, independent of completion order.

	/// Place a device timestamp of this profile on the host timeline to compare it with host timestamps. Requires shared clocks, throws
	/// std::logic_error otherwise. The result is an estimate: it was exact to within `calibration->device_uncertainty` when the clocks were
	/// sampled, and a device clock that has drifted since is only known to within the bounds described for `kernel_profile`.
	host_timestamp to_host_time(device_timestamp time) const;
};

/// An interval on each participating node. All statistics skip nodes without a value and are empty if no node has one.
class aggregate_duration {
  public:
	using duration = std::chrono::nanoseconds;
	using average_duration = std::chrono::duration<double, std::nano>;

	aggregate_duration() = default;
	explicit aggregate_duration(std::vector<std::optional<duration>> values) : m_values(std::move(values)) {}

	/// Indexed by node id, including empty entries for nodes on which one of the stages did not occur.
	const std::vector<std::optional<duration>>& values() const { return m_values; }

	/// The number of nodes that have a value.
	size_t num_readings() const;

	std::optional<duration> min() const;
	std::optional<duration> max() const;
	std::optional<average_duration> mean() const;
	std::optional<average_duration> median() const;

  private:
	std::vector<std::optional<duration>> m_values;
};

/// The timestamp of one stage on each participating node. Instantiated for `host_timestamp` and `device_timestamp`.
template <typename Timestamp>
class aggregate_timestamp {
  public:
	/// Indexed by node id, including empty entries for nodes on which this stage did not occur.
	/// With shared clocks, all readings are on the common timeline. With local clocks every node reports its own clock,
	/// so readings of different nodes are unrelated. Subtract two aggregates to compare readings node by node.
	const std::vector<std::optional<Timestamp>>& values() const { return m_values; }

	/// The number of nodes on which this stage occurred.
	size_t num_readings() const;

	/// The earliest and the latest reading on any node, or empty if no node has one. Both require shared clocks and throw std::logic_error otherwise.
	std::optional<Timestamp> first() const;
	std::optional<Timestamp> last() const;

	/// Time elapsed since `earlier` on each node where both stages occurred. The operands can belong to different submissions.
	/// Each difference is taken on the node's original clock readings, so it is unaffected by the calibration of shared clocks.
	/// Throws std::invalid_argument if the clock modes or node counts do not match.
	aggregate_duration operator-(const aggregate_timestamp& earlier) const;

	/// Place device timestamps on the host timeline to compare them with host timestamps. See `event_profile::to_host_time` for the accuracy.
	/// Requires shared clocks, throws std::logic_error otherwise.
	aggregate_timestamp<host_timestamp> to_host_time() const
	    requires std::same_as<Timestamp, device_timestamp>;

  private:
	friend struct aggregated_event;
	template <typename>
	friend class aggregate_timestamp;

	bool m_shared = false;
	std::vector<std::optional<Timestamp>> m_values;
	/// The underlying readings of each node's own clock where these differ from `m_values`, i.e. for shared clocks.
	/// Empty after a conversion between timelines, which has no such reading.
	std::vector<std::optional<std::chrono::nanoseconds>> m_clock_readings;
};

/// Measurements from one submission on all nodes.
struct aggregated_event : event_timestamps<aggregate_timestamp<host_timestamp>, aggregate_timestamp<device_timestamp>> {
	/// Build statistics from completed profiles in node order, as returned by aggregate_event.
	explicit aggregated_event(std::vector<event_profile> profiles);

	/// Original profiles in node order, including each individual kernel launch and calibration.
	const std::vector<event_profile>& profiles() const { return m_profiles; }

  private:
	std::vector<event_profile> m_profiles;
};

/// A copyable handle to a single submission. Destruction never waits for the submission.
class local_event {
  public:
	local_event() = default;

	/// True for a submission to a runtime with profiling enabled.
	bool valid() const { return m_profile != nullptr; }

	/// Return an empty optional while local work is pending. This never flushes the scheduler. Throws std::logic_error for an invalid event.
	[[nodiscard]] std::optional<event_profile> try_get_profiling_info() const;

	/// Wait until this node has completed its part of the submission and return its profile. Throws std::logic_error for an invalid event.
	/// Unlike `aggregate_event`, this involves no other node and no queue-wide synchronization. While local work is pending, call it on the
	/// application thread, because it flushes the scheduler lookahead of this node. Work that depends on other nodes completes only when they
	/// execute their part, for which they may have to flush as well.
	[[nodiscard]] event_profile get_profiling_info() const;

  private:
	friend class celerity::queue;
	friend std::vector<aggregated_event> aggregate_events(std::span<const local_event> events);
	explicit local_event(std::shared_ptr<detail::submission_profile> profile) : m_profile(std::move(profile)) {}

	std::shared_ptr<detail::submission_profile> m_profile;
};

/// Collectively obtain a completed profile on all nodes. Call on the application thread for the same submission on every node.
/// This can flush scheduler lookahead and waits for the selected submission without inserting a queue-wide synchronization.
[[nodiscard]] aggregated_event aggregate_event(const local_event& event);

/// Collectively obtain the completed profiles of several submissions at the communication cost of one. The result has one entry per event.
/// Call on the application thread with the same submissions in the same order on every node.
[[nodiscard]] std::vector<aggregated_event> aggregate_events(std::span<const local_event> events);
[[nodiscard]] inline std::vector<aggregated_event> aggregate_events(const std::initializer_list<local_event> events) {
	return aggregate_events(std::span(events.begin(), events.size()));
}

/// Collectively resample the shared clocks. Existing submissions retain their original calibration.
void recalibrate_profiling_clocks(queue& q);

} // namespace celerity::experimental
