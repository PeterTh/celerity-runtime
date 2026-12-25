---
id: profiling
title: Profiling queue submissions
sidebar_label: Profiling
---

Use submission profiling to measure where a command group spends time, from the call to
`queue::submit` through scheduling, data movement, device execution and local completion.
It is opt-in. The event and analysis APIs are experimental.

## Measure a submission

```cpp
#include <celerity.h>
#include <cstdio>

namespace cx = celerity::experimental;

int main() {
    cx::enable_profiling(); // before the runtime starts
    celerity::queue q;
    celerity::buffer<int, 1> buf(4096);
    auto event = q.submit([&](celerity::handler& cgh) {
        celerity::accessor out{buf, cgh, celerity::access::one_to_one{}, celerity::write_only, celerity::no_init};
        cgh.parallel_for(buf.get_range(), [=](celerity::item<1> i) { out[i] = 42; });
    });

    // Submit more work here. All nodes must make the following call for the same submission.
    const auto all = cx::aggregate_event(event);
    const auto local = event.get_profiling_info(); // complete after aggregation
    if(local.node_id == 0) {
        const auto execution = all.command_end - all.command_start;
        if(const auto t = execution.median()) {
            std::printf("Median device execution window across %zu nodes = %.1f ns\n", execution.num_readings(), t->count());
        }
    }
}
```

Profiling is a property of the Celerity runtime, not of a queue. Call `cx::enable_profiling()` before the
runtime starts, which is before `celerity::runtime::init` and before the first buffer, queue or host object
is constructed. Every queue then returns profiled events. Once the runtime has started, the setting and the
clock mode are fixed. A later call that asks for anything else throws `std::logic_error`.

**Make the same call on every node, or on none of them.** The runtime compares the requests of all nodes
when it starts and throws `std::logic_error` on every node if they differ.

A profile contains what the system can measure. Kernels on a device without `sycl::aspect::queue_profiling`
report their host-side timestamps but no device timestamps, and the runtime logs a warning at startup.
A dry run profiles the scheduling of its single process and reports no execution.

Without the call, `submit` returns an empty `cx::local_event`. Its `valid()` returns false.
Querying or aggregating an empty event throws `std::logic_error`. Diagnostic settings such as
[`CELERITY_PROFILE_KERNEL` and Tracy](configuration.md#environment-variables-for-debugging-and-profiling)
can enable backend timing independently. Only `cx::enable_profiling()` requests submission profiles.

## Read local results

A `cx::local_event` is a copyable handle. Dropping the handle never waits. A retained event can still be read
after the queue is destroyed and after Celerity has pruned the corresponding graph nodes.

```cpp
const auto profile = event.get_profiling_info();
for(const auto& launch : profile.kernels) {
    if(launch.command_start) { // empty if the device cannot profile its queue
        const auto elapsed = *launch.command_end - *launch.command_start;
        // Inspect elapsed, launch.device_id and launch.launch_index here.
    }
}
```

`get_profiling_info()` waits until this node has completed its part of the submission. It involves no other
node and inserts no synchronization into the queue. While local work is pending, call it on the application
thread, because it flushes the scheduler lookahead of this node. A submission that receives data from other
nodes completes only once they send it, for which they may have to flush as well.

`try_get_profiling_info()` returns `std::nullopt` while local work is pending. It never flushes the scheduler,
so polling alone can wait indefinitely for a submission that the scheduler still holds back.

The first query after completion reads the SYCL events and caches their timestamps across handle copies.
Concurrent readers share this work. Each successful query returns a copy of the `cx::event_profile`.
A native query failure is cached and reported to each caller.
Retaining an unread event keeps one backend event per launch alive. Sample a few submissions or consume
results periodically to bound memory use. Trace logging and full Tracy instrumentation can also read native timings.

### What gets measured

Each profile records the Celerity `task_id` and `node_id` (MPI rank). Each timestamp is optional.
An empty timestamp means the stage did not occur on this node. For stages with multiple operations, the
window spans the earliest start and the latest end. Windows can overlap and include gaps between operations.

| Fields | Meaning on this node |
| --- | --- |
| `submit` | Entry into the profiled submission, before invoking the command group function. |
| `task_build_begin`, `task_build_end` | Task creation and dependency analysis on the application thread. |
| `command_build_begin`, `command_build_end` | Generation of local commands on the scheduler thread. |
| `instruction_build_begin`, `instruction_build_end` | First through last local command compilation. Scheduler lookahead can delay the first compilation. |
| `copy_begin`, `copy_end` | Local copy instructions, including staging and movement between memories. |
| `network_begin`, `network_end` | Payload sends and receives, including split receives and reduction gathers. |
| `transfer_begin`, `transfer_end` | Combined window covering both local copies and network transfers. |
| `kernel_submit_begin`, `kernel_submit_end` | Host calls to the underlying SYCL queue's `submit`, measured on the actual submission thread. |
| `command_submit`, `command_start`, `command_end` | SYCL event profiling times for device kernels. Earliest submission, earliest start and latest end across launches. |
| `host_task_start`, `host_task_end` | Execution of [host tasks](host-tasks.md) on host worker threads. |
| `complete` | The executor has received the final instruction batch and retired all local instructions for this submission. |

The three `command_*` fields are `cx::device_timestamp` values, read from the clock behind SYCL event profiling.
All other fields are `cx::host_timestamp` values, read from the host's steady clock. Both are
`std::chrono::time_point` types with nanosecond resolution. Two timestamps of the same type subtract to
`std::chrono::nanoseconds`. Subtracting or comparing a host and a device timestamp does not compile, because
the two clocks are unrelated unless they have been calibrated. See [Choose a clock](#choose-a-clock).

Transfer windows run from instruction issue to observed completion. They include queueing and polling delays.
They exclude control messages. Attribute a transfer to the submission that needs the data. A node may send
data for a task that executes entirely elsewhere. A reduction that gets finalized on a later read contributes
that work to the reader. A node with no local commands still reports submission, task and command generation,
and completion.

A submission can launch several kernels on a node, for instance when using multiple devices or oversubscription.
`profile.kernels` contains one `cx::kernel_profile` per launch in instruction generation order. It includes the
local `device_id`, a zero-based `launch_index` and three host timestamps: `kernel_submit_begin` and
`kernel_submit_end` enclose the SYCL submission, and `complete` is when the executor observed that the launch
had finished. The launch executed between the first and the last of these. The profile also includes the
SYCL timestamps `command_submit`, `command_start` and `command_end`, and their original unsigned values
`raw_command_submit`, `raw_command_start` and `raw_command_end`.

## Aggregate across nodes

Call `cx::aggregate_event(event)` on the application thread for the same submission in the same order on every
node, including nodes with no local work. It returns a `cx::aggregated_event` on each node. A pending submission
can cause a scheduler flush. Aggregation waits for that submission and exchanges results on a dedicated
communicator. It does not insert an epoch or call `queue::wait`. A single node needs no MPI exchange.
Calling from just one rank can deadlock. Mismatched submissions are rejected on all participating nodes.

Every node receives the profiles of all nodes. One aggregation takes two collective MPI operations if the
submission has completed everywhere and three otherwise. To aggregate several submissions at that same cost,
pass them to `cx::aggregate_events` in the same order on every node. It returns one `cx::aggregated_event`
per submission.

```cpp
const auto events = cx::aggregate_events({first_iteration, last_iteration});
```

The result exposes the same fields as the local profile. Each is a `cx::aggregate_timestamp` of host or device
timestamps. `values()` returns one optional reading per node in rank order and `num_readings()` counts the present
entries. With shared clocks, `first()` and `last()` return the earliest and the latest reading on any node.
Use `profiles()` to retrieve each original profile, including its kernel launches.

Subtracting two aggregate timestamps of the same type yields a `cx::aggregate_duration` with one interval for
each node on which both stages occurred. Its `min()`, `max()`, `mean()` and `median()` skip the other nodes and
return an empty optional when no node has a value. `mean()` and `median()` return floating-point nanoseconds.
Each interval is computed from the original clock readings of its node. It therefore has the resolution of that
clock in either clock mode, also when the two timestamps belong to different submissions.

For throughput, retain two events in a loop and aggregate them **after** submitting the loop.
The subtraction keeps the two endpoints on the same node even if the fastest node changes between iterations.

```cpp
const auto events = cx::aggregate_events({first_iteration, last_iteration});
const auto elapsed = events[1].command_end - events[0].command_end;
if(auto median = elapsed.median()) {
    const auto time_per_iteration = *median / (num_iterations - 1); // num_iterations >= 2
}
```

See the [complete profiling example](https://github.com/celerity/celerity-runtime/tree/master/examples/profiling)
for a loop that measures both iteration time and transfers to a host task.

## Choose a clock

**Shared clocks** are the default. Timestamps estimate the time since profiling started on node zero, so
readings of different nodes can be compared. Runtime startup samples offsets from node zero using eight round
trips per peer. It also warms up a profiling queue and submits eight timed markers per local device. Each node
uses the shortest round trip and the narrowest host submission interval for its backend clock. Calibration can
be expensive, so start the runtime outside the timed region.

`profile.calibration` records the calibration age at submission and estimated `host_uncertainty` and
`device_uncertainty`. The host estimate is half the shortest round trip to node zero, or zero on node zero.
The device estimate adds half the narrowest host submission interval. Both describe the sampling intervals
at the time of calibration. Add `host_origin` to the time since epoch of a host timestamp to recover the
original steady-clock reading. To refresh the estimates, call `cx::recalibrate_profiling_clocks(q)` collectively
on the application thread. Earlier submissions keep their original calibration, so two shared timestamps of
one node from before and after a recalibration differ by the measured interval and the correction.
Subtract aggregate timestamps to obtain the interval alone.

**Local clocks** skip the clock sampling. Select them when enabling profiling.

```cpp
cx::enable_profiling(cx::profiling_clock::local);
```

Host timestamps are then readings of the local steady clock, and device timestamps are the values that SYCL
reports. The epochs differ across nodes and between the two clocks on the same node. `first()` and `last()` of an
aggregate timestamp throw `std::logic_error`, because readings of different nodes cannot be ordered. Intervals on
each node remain available by subtraction. Recalibration requires shared clocks.

### Compare host and device timestamps

With shared clocks, `profile.to_host_time(t)` places a device timestamp on the host timeline, and
`to_host_time()` does the same for an aggregate device timestamp. Both throw `std::logic_error` with local clocks.

```cpp
const auto queued = profile.to_host_time(*profile.command_start) - *profile.kernel_submit_end;
const auto observed = all.complete - all.command_end.to_host_time(); // one interval per node
```

The conversion is explicit because its result is an estimate, unlike a difference of two readings of one clock.
Its accuracy depends on the SYCL implementation.

- The calibration samples a temporary queue once. A device clock that runs faster or slower than the host
  clock drifts away from it afterwards, and a recalibration cannot observe the queues that execute kernels.
- AdaptiveCpp on CUDA computes `command_start` and `command_end` from a reference taken when the queue was
  created and the time that the device reports to have elapsed since. On a new queue these values can be a few
  microseconds ahead of the host clock. As the queue ages they fall behind it, by 3 to 50 µs per second on the
  GPUs we measured. They are also quantized, because CUDA reports elapsed time as a single-precision number
  of milliseconds: to about 4 µs after one minute and to 250 µs after one hour. `command_submit` is a host
  clock reading and is not affected, so the raw interval from `command_submit` to `command_start` changes by
  the same amount and can turn negative. The interval from `command_start` to `command_end` remains accurate.
- The runtime assumes that all devices of a node share a timebase, which SYCL guarantees for devices of one
  backend. This has not been verified with DPC++.

To bound these errors, shared device timestamps are reconciled with what the host observed for each launch.
`command_submit` is confined to the submission interval. `command_start` and `command_end` are moved together
so that the launch does not start before `command_submit` and does not end after the `complete` timestamp of the
launch. Their difference never changes. `kernel_profile::device_clock_correction` reports the adjustment and is
zero if the timestamps were consistent. After a positive correction, `command_start` is the earliest time at
which the kernel can have started. After a negative one, `command_end` is the latest time at which it can have
finished. With local clocks, all values are reported as SYCL returns them.
