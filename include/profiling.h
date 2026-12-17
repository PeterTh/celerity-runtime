#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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

/// The calibration in effect at submission. Add host_origin to a shared host timestamp to recover its raw steady-clock value.
struct clock_calibration {
	std::chrono::nanoseconds host_origin;
	std::chrono::nanoseconds age;
	std::chrono::nanoseconds host_uncertainty;
	std::chrono::nanoseconds device_uncertainty; ///< Includes host_uncertainty. Neither estimate accounts for subsequent clock drift.
};

/// Milestones of one submission. If a stage has multiple operations, begin/start/submit denote the earliest and end the latest timestamp.
template <typename Timestamp>
struct event_timestamps {
	Timestamp submit;
	Timestamp task_build_begin;
	Timestamp task_build_end;
	Timestamp command_build_begin;
	Timestamp command_build_end;
	Timestamp instruction_build_begin;
	Timestamp instruction_build_end;
	Timestamp copy_begin;
	Timestamp copy_end;
	Timestamp network_begin;
	Timestamp network_end;
	Timestamp transfer_begin;
	Timestamp transfer_end;
	Timestamp kernel_submit_begin;
	Timestamp kernel_submit_end;
	Timestamp command_submit;
	Timestamp command_start;
	Timestamp command_end;
	Timestamp host_task_start;
	Timestamp host_task_end;
	Timestamp complete;
};

/// One local device launch. Preserve the unmodified SYCL timestamps even when using a shared clock.
struct kernel_profile {
	size_t device_id;
	size_t launch_index;
	std::chrono::nanoseconds kernel_submit_begin;
	std::chrono::nanoseconds kernel_submit_end;
	std::chrono::nanoseconds command_submit;
	std::chrono::nanoseconds command_start;
	std::chrono::nanoseconds command_end;
	uint64_t raw_command_submit;
	uint64_t raw_command_start;
	uint64_t raw_command_end;
};

/// Completed measurements on one node. Stages that did not occur on this node have empty timestamps.
struct event_profile : event_timestamps<std::optional<std::chrono::nanoseconds>> {
	size_t node_id = 0;
	size_t task_id = 0;
	std::optional<clock_calibration> calibration; ///< Present only in shared clock mode.
	std::vector<kernel_profile> kernels;          ///< In instruction generation order, independent of completion order.
};

struct aggregated_event;

/// A copyable handle to a single submission. Destruction never waits for the submission.
class local_event {
  public:
	local_event() = default;

	/// True for a submission to a profiling-enabled queue.
	bool valid() const { return m_profile != nullptr; }

	/// Return an empty optional while local work is pending. This never flushes the scheduler. Throws std::logic_error for an invalid event.
	[[nodiscard]] std::optional<event_profile> try_get_profiling_info() const;

  private:
	friend class celerity::queue;
	friend aggregated_event aggregate_event(const local_event& event);
	explicit local_event(std::shared_ptr<detail::submission_profile> profile);

	std::shared_ptr<detail::submission_profile> m_profile;
};

/// Collectively resample the shared clocks. Existing submissions retain their original calibration.
void recalibrate_profiling_clocks(queue& q);

} // namespace celerity::experimental
