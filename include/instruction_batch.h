#pragma once

#include "pilot.h"

#include <memory>
#include <vector>


namespace celerity::detail {

class instruction;
struct submission_profile;

/// A topologically ordered batch from the instruction generator. A profiled task can emit multiple batches, including an empty final one.
struct instruction_batch {
	std::vector<const instruction*> instructions;
	std::vector<outbound_pilot> pilots;
	std::shared_ptr<submission_profile> profile = nullptr;
	bool last_for_profile = false;
};

} // namespace celerity::detail
