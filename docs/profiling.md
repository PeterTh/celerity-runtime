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
    const auto local = event.try_get_profiling_info().value(); // ready after aggregation
    if(local.node_id == 0) {
        const auto execution = all.command_end - all.command_start;
        if(const auto t = execution.median()) {
            std::printf("Median device execution window across %zu nodes = %.1f ns\n", execution.count(), t->count());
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
report their host-side submission but no device timestamps, and the runtime logs a warning at startup.
A dry run profiles the scheduling of its single process and reports no execution.

Without the call, `submit` returns an empty `cx::local_event`. Its `valid()` returns false.
Querying or aggregating an empty event throws `std::logic_error`. Diagnostic settings such as
[`CELERITY_PROFILE_KERNEL` and Tracy](configuration.md#environment-variables-for-debugging-and-profiling)
can enable backend timing independently. Only `cx::enable_profiling()` requests submission profiles.

## Read local results

A `cx::local_event` is a copyable handle. Dropping the handle never waits. A retained event can still be read
after the queue is destroyed and after Celerity has pruned the corresponding graph nodes.

```cpp
if(auto profile = event.try_get_profiling_info()) {
    for(const auto& launch : profile->kernels) {
        const auto elapsed = launch.command_end - launch.command_start;
        // Inspect elapsed, launch.device_id and launch.launch_index here.
    }
}
```

`try_get_profiling_info()` returns `std::nullopt` while local work is pending. It never flushes the scheduler
or communicates with other nodes. Polling alone can therefore stall with scheduler lookahead. Collect results
after a natural synchronization point or use `aggregate_event` when you need to wait for a particular submission.

The first query after completion reads the SYCL events and caches their timestamps across handle copies.
Concurrent readers share this work. Each successful query returns a copy of the `cx::event_profile`.
A native query failure is cached and reported to each caller.
Retaining an unread event keeps one backend event per launch alive. Sample a few submissions or consume
results periodically to bound memory use. Trace logging and full Tracy instrumentation can also read native timings.

### What gets measured

Each profile records the Celerity `task_id` and `node_id` (MPI rank). Each timestamp is an optional
`std::chrono::nanoseconds`. An empty timestamp means the stage did not occur on this node. Zero is a valid
measurement. For stages with multiple operations, the window spans the earliest start and the latest end.
Windows can overlap and include gaps between operations.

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

Transfer windows run from instruction issue to observed completion. They include queueing and polling delays.
They exclude control messages. Attribute a transfer to the submission that needs the data. A node may send
data for a task that executes entirely elsewhere. A reduction that gets finalized on a later read contributes
that work to the reader. A node with no local commands still reports submission, task and command generation,
and completion.

A submission can launch several kernels on a node, for instance when using multiple devices or oversubscription.
`profile.kernels` contains one `cx::kernel_profile` per launch in instruction generation order. It includes the
local `device_id`, a zero-based `launch_index`, the five host and SYCL kernel timestamps, plus the original
unsigned SYCL values `raw_command_submit`, `raw_command_start` and `raw_command_end`.

## Aggregate across nodes

Call `cx::aggregate_event(event)` on the application thread for the same submission in the same order on every
node, including nodes with no local work. It returns a `cx::aggregated_event` on each node. A pending submission
can cause a scheduler flush. Aggregation waits for that submission and exchanges results on a dedicated
communicator. It does not insert an epoch or call `queue::wait`. A single node needs no MPI exchange.
Calling from just one rank can deadlock. Mismatched task ids are rejected on all participating nodes.

The result exposes the same timestamp fields as the local profile. Each is a `cx::aggregate_timestamp`.
`values()` returns one optional reading per node in rank order. `count()` counts the present entries.
`first()` and `last()` return the minimum and maximum. `mean()` and `median()` return durations with
floating-point nanosecond counts. All four statistics skip missing entries and return an empty optional when
there are no measurements. Use `profiles()` to retrieve each original profile, including its kernel launches.

For throughput, retain two events in a loop and aggregate them **after** submitting the loop.
Subtracting aggregate timestamps computes one interval per node that participated in both measurements.
This keeps the two endpoints on the same node even if the fastest node changes between iterations.

```cpp
const auto begin = cx::aggregate_event(first_iteration);
const auto end = cx::aggregate_event(last_iteration);
const auto elapsed = end.command_end - begin.command_end;
if(auto median = elapsed.median()) {
    const auto time_per_iteration = *median / (num_iterations - 1); // num_iterations >= 2
}
```

See the [complete profiling example](https://github.com/celerity/celerity-runtime/tree/master/examples/profiling)
for a loop that measures both iteration time and transfers to a host task.

## Choose a clock

**Shared clocks** are the default. Timestamps estimate nanoseconds since profiling started on node zero.
Runtime startup samples offsets from node zero using eight round trips per peer. It also warms up
a profiling queue and submits eight timed markers per local device. Each node uses the shortest round trip
and the narrowest host submission interval for its backend clock. Calibration can be expensive, so start
the runtime outside the timed region.

`profile.calibration` records the calibration age at submission and estimated `host_uncertainty` and
`device_uncertainty`. The host estimate is half the shortest round trip to node zero, or zero on node zero.
The device estimate adds half the narrowest host submission interval. These estimates describe the sampling intervals.
Clock drift, timer resolution and implementation-specific timestamp behavior can cause further error.
Small apparent inversions are preserved. Add `host_origin` to a host timestamp to recover the original
steady-clock reading. To refresh the estimates, call `cx::recalibrate_profiling_clocks(q)` collectively on the
application thread. Earlier submissions keep their original calibration.

**Local clocks** skip the clock sampling. Select them when enabling profiling.

```cpp
cx::enable_profiling(cx::profiling_clock::local);
```

Host timestamps then use the local steady clock. Device timestamps use the SYCL backend clock. The epochs
can differ across nodes and between clocks on the same node. In this mode, aggregate `values()` and statistics
use offsets from each node's `submit` for host fields and its earliest `command_submit` for device fields.
Subtraction uses the original readings, so it still works across submissions. Subtracting a local host
timestamp from a device timestamp, or combining aggregates with different node counts, throws
`std::invalid_argument`. Recalibration requires shared clocks.
