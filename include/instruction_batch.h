#pragma once

#include "pilot.h"

#include <memory>
#include <vector>


namespace celerity::detail {

class instruction;
struct submission_profile;

/// A topologically ordered batch from the instruction generator.
struct instruction_batch {
	std::vector<const instruction*> instructions;
	std::vector<outbound_pilot> pilots;
};

/// Attributes a batch to a profiled submission, which can emit multiple batches including an empty final one.
/// This travels next to the batch instead of inside it: the scheduler hands every batch to the executor through a queue shared by both threads, and
/// growing the queued element by these few bytes measurably slows down that hand-off even for submissions that are not profiled.
struct batch_profile {
	std::shared_ptr<submission_profile> profile = nullptr;
	bool last = false;
};

} // namespace celerity::detail
