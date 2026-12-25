#include "profiling.h"

#include "instruction_batch.h"
#include "instruction_graph.h"
#include "runtime.h"
#include "submission_profile.h"

#include <cassert>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include <matchbox.hh>


namespace celerity::detail {

template <typename Timestamp>
static void record_first(std::optional<Timestamp>& field, const Timestamp time) {
	if(!field || *field > time) { field = time; }
}

template <typename Timestamp>
static void record_last(std::optional<Timestamp>& field, const Timestamp time) {
	if(!field || *field < time) { field = time; }
}

submission_profile::submission_profile(const profiling_clock_mapping& mapping, const node_id nid, const clock::time_point submitted_at) : mapping(mapping) {
	data.node_id = nid;
	data.submit = mapping.from_host(submitted_at);
	data.calibration = mapping.calibration;
	if(data.calibration) { data.calibration->age = std::chrono::duration_cast<ns>(submitted_at - mapping.sampled_at); }
}

void submission_profile::record_copy_begin() {
	if(!data.copy_begin) { data.copy_begin = mapping.now(); }
}

void submission_profile::record_copy_end() { data.copy_end = mapping.now(); }

void submission_profile::record_network_begin() {
	if(!data.network_begin) { data.network_begin = mapping.now(); }
}

void submission_profile::record_network_end() { data.network_end = mapping.now(); }

void submission_profile::record_host_task(const host_time_interval& interval) {
	record_first(data.host_task_start, mapping.from_host(interval.begin));
	record_last(data.host_task_end, mapping.from_host(interval.end));
}

void submission_profile::complete_if_ready() {
	if(!all_batches_received || pending_instructions != 0) return;
	assert(!is_ready());
	data.complete = mapping.now();
	data.transfer_begin = data.copy_begin;
	data.transfer_end = data.copy_end;
	if(data.network_begin) { record_first(data.transfer_begin, *data.network_begin); }
	if(data.network_end) { record_last(data.transfer_end, *data.network_end); }
	m_ready.store(true, std::memory_order_release);
	m_ready.notify_all();
}

const experimental::event_profile& submission_profile::get() {
	assert(is_ready());
	std::call_once(m_query, [&] {
		// Native queries can take several microseconds per kernel. Keep them out of executor retirement, even when the application keeps no handle.
		try {
			data.kernels.reserve(kernels.size());
			for(const auto& kernel : kernels) {
				const auto times = kernel.event.get_kernel_timestamps();
				if(!times) { throw std::runtime_error("Missing timestamps for a profiled kernel."); }
				auto& launch = data.kernels.emplace_back();
				launch.device_id = kernel.device;
				launch.launch_index = data.kernels.size() - 1;
				launch.kernel_submit_begin = mapping.from_host(times->submission.begin);
				launch.kernel_submit_end = mapping.from_host(times->submission.end);
				record_first(data.kernel_submit_begin, launch.kernel_submit_begin);
				record_last(data.kernel_submit_end, launch.kernel_submit_end);
				if(const auto& device = times->device) { // absent on devices that cannot profile their queues
					launch.command_submit = mapping.from_device(device->command_submit);
					launch.command_start = mapping.from_device(device->command_start);
					launch.command_end = mapping.from_device(device->command_end);
					launch.raw_command_submit = device->command_submit;
					launch.raw_command_start = device->command_start;
					launch.raw_command_end = device->command_end;
					record_first(data.command_submit, *launch.command_submit);
					record_first(data.command_start, *launch.command_start);
					record_last(data.command_end, *launch.command_end);
				}
			}
		} catch(...) { m_error = std::current_exception(); }
		kernels.clear();
	});
	if(m_error) { std::rethrow_exception(m_error); }
	return data;
}

void instruction_profiler::track(const instruction_batch& batch, const batch_profile& origin) {
	auto& profile = *origin.profile;
	assert(!profile.all_batches_received);
	profile.pending_instructions += batch.instructions.size();
	for(const auto instr : batch.instructions) {
		const auto [it, inserted] = m_pending.emplace(instr->get_id(), entry{origin.profile});
		assert(inserted);
		auto& tracked = it->second;
		tracked.op = matchbox::match(
		    *instr,
		    [&](const device_kernel_instruction& kernel) {
			    tracked.launch_index = profile.kernels.size();
			    profile.kernels.push_back({kernel.get_device_id(), {}});
			    return operation::kernel;
		    },
		    [](const host_task_instruction&) { return operation::host_task; }, [](const copy_instruction&) { return operation::copy; },
		    [](const send_instruction&) { return operation::network; }, [](const receive_instruction&) { return operation::network; },
		    [](const gather_receive_instruction&) { return operation::network; }, [](const split_receive_instruction&) { return operation::split_receive; },
		    [](const await_receive_instruction&) { return operation::await_receive; }, [](const auto&) { return operation::other; });
	}
	profile.all_batches_received = origin.last;
	profile.complete_if_ready();
}

void instruction_profiler::issue(const instruction_id iid) {
	const auto it = m_pending.find(iid);
	if(it == m_pending.end()) return;
	const auto& tracked = it->second;
	if(tracked.op == operation::copy) { tracked.profile->record_copy_begin(); }
	if(tracked.op == operation::network || tracked.op == operation::split_receive) { tracked.profile->record_network_begin(); }
}

void instruction_profiler::retire(const instruction_id iid, async_event* const event) {
	const auto it = m_pending.find(iid);
	if(it == m_pending.end()) return;
	const auto& tracked = it->second;
	auto& profile = *tracked.profile;
	switch(tracked.op) {
	case operation::kernel: profile.kernels[tracked.launch_index].event = std::move(*event); break;
	case operation::host_task: profile.record_host_task(event->get_host_execution_interval().value()); break;
	case operation::copy: profile.record_copy_end(); break;
	case operation::network:
	case operation::await_receive: profile.record_network_end(); break;
	case operation::split_receive: // Synchronous registration only. The associated awaits observe completion.
	case operation::other: break;
	}

	assert(profile.pending_instructions > 0);
	--profile.pending_instructions;
	profile.complete_if_ready();
	m_pending.erase(it);
}

} // namespace celerity::detail

namespace celerity::experimental {

host_timestamp event_profile::to_host_time(const device_timestamp time) const {
	if(!calibration) { throw std::logic_error("Device timestamps can only be placed on the host timeline with shared profiling clocks."); }
	return host_timestamp(time.time_since_epoch()); // already mapped at submission, the types only keep the two origins apart
}

std::optional<event_profile> local_event::try_get_profiling_info() const {
	if(!valid()) { throw std::logic_error("Cannot query an empty local_event. Call experimental::enable_profiling() before the runtime starts."); }
	if(!m_profile->is_ready()) return std::nullopt;
	return m_profile->get();
}

event_profile local_event::get_profiling_info() const {
	if(!valid()) { throw std::logic_error("Cannot query an empty local_event. Call experimental::enable_profiling() before the runtime starts."); }
	if(!m_profile->is_ready()) {
		// All submissions complete before the runtime shuts down, so a pending profile implies a live runtime.
		detail::runtime::get_instance().flush_scheduler();
		m_profile->wait();
	}
	return m_profile->get();
}

void enable_profiling(const profiling_clock clock) { detail::runtime::request_profiling(clock); }

void recalibrate_profiling_clocks(queue& /* q */) { detail::runtime::get_instance().recalibrate_profiling_clocks(); }

} // namespace celerity::experimental
