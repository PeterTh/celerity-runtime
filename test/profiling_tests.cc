#include "instruction_batch.h"
#include "submission_profile.h"
#include "test_utils.h"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <libenvpp/env.hpp>


namespace celerity::detail {

namespace cx = experimental;
using property::queue::enable_profiling;
using namespace std::chrono_literals;

TEST_CASE_METHOD(test_utils::runtime_fixture, "ordinary queues do not expose profiling data", "[profiling]") {
	const auto diagnostic = GENERATE("on", "off");
	const env::scoped_test_environment env("CELERITY_PROFILE_KERNEL", diagnostic);
	queue q;
	const auto event = q.submit([](handler& cgh) { cgh.host_task(on_master_node, [] {}); });
	CHECK_FALSE(event.valid());
	CHECK_THROWS_AS(event.try_get_profiling_info(), std::logic_error);
	CHECK_THROWS_AS(cx::recalibrate_profiling_clocks(q), std::logic_error);
	CHECK_THROWS_AS(queue{enable_profiling{}}, std::logic_error);
}

TEST_CASE_METHOD(test_utils::runtime_fixture, "the first queue fixes the runtime's profiling settings", "[profiling]") {
	SECTION("an ordinary queue fixes the setting even after its destruction") {
		queue{};
		CHECK_THROWS_AS(queue{enable_profiling{}}, std::logic_error);
	}
	SECTION("a buffer may precede the first queue") {
		buffer<int, 1> buf(1);
		queue{enable_profiling{}, cx::profiling_clock::local};
		CHECK_THROWS_AS(queue{}, std::logic_error);
		CHECK_THROWS_AS(queue{enable_profiling{}}, std::logic_error);
		queue q{enable_profiling{}, cx::profiling_clock::local};
		CHECK_THROWS_AS(cx::recalibrate_profiling_clocks(q), std::logic_error);
	}
	SECTION("explicit initialization may precede the first queue") {
		runtime::init(nullptr, nullptr);
		queue q{enable_profiling{}};
		queue other{enable_profiling{}, cx::profiling_clock::shared};
		auto copy = q;
		CHECK(copy.submit([](handler& cgh) { cgh.host_task(on_master_node, [] {}); }).valid());
		CHECK_THROWS_AS((queue{enable_profiling{}, cx::profiling_clock::local}), std::logic_error);
	}
}

TEST_CASE_METHOD(test_utils::runtime_fixture, "a dry run cannot provide execution timestamps", "[profiling]") {
	test_utils::allow_max_log_level(log_level::warn);
	const env::scoped_test_environment env("CELERITY_DRY_RUN_NODES", "2");
	CHECK_THROWS_AS(queue{enable_profiling{}}, std::runtime_error);
	queue q;
}

static cx::local_event submit_write(queue& q, buffer<int, 1>& buf, const size_t oversubscription = 1) {
	return q.submit([&](handler& cgh) {
		accessor w{buf, cgh, access::one_to_one{}, write_only, no_init};
		if(oversubscription > 1) { cx::hint(cgh, cx::hints::oversubscribe{oversubscription}); }
		cgh.parallel_for(buf.get_range(), [=](item<1> i) { w[i] = 42; });
	});
}

static void check_build_timestamps(const cx::event_profile& p) {
	REQUIRE(p.submit);
	CHECK(p.submit <= p.task_build_begin);
	CHECK(p.task_build_begin <= p.task_build_end);
	CHECK(p.task_build_end <= p.command_build_begin);
	CHECK(p.command_build_begin <= p.command_build_end);
	CHECK(p.command_build_end <= p.instruction_build_begin);
	CHECK(p.instruction_build_begin <= p.instruction_build_end);
	CHECK(p.instruction_build_end <= p.complete);
}

TEST_CASE_METHOD(test_utils::runtime_fixture, "a local event outlives the queue and reports all device launches", "[profiling]") {
	const auto threads = GENERATE("on", "off");
	const auto mode = GENERATE(cx::profiling_clock::shared, cx::profiling_clock::local);
	const env::scoped_test_environment env(
	    std::unordered_map<std::string, std::string>{{"CELERITY_PROFILE_KERNEL", "off"}, {"CELERITY_BACKEND_DEVICE_SUBMISSION_THREADS", threads}});

	cx::local_event event;
	{
		queue q{enable_profiling{}, mode};
		cx::set_lookahead(q, cx::lookahead::infinite);
		buffer<int, 1> buf(1024);
		event = submit_write(q, buf, 2);
		CHECK(event.valid());
		CHECK_FALSE(event.try_get_profiling_info());
		q.wait();
		const auto read = q.submit([&](handler& cgh) {
			accessor r{buf, cgh, access::all{}, read_only_host_task};
			cgh.host_task(on_master_node, [=] { (void)r; });
		});
		q.wait();
		const auto info = read.try_get_profiling_info();
		REQUIRE(info);
		check_build_timestamps(*info);
		CHECK(info->kernels.empty());
		CHECK_FALSE(info->kernel_submit_begin);
		CHECK_FALSE(info->command_submit);
		CHECK_FALSE(info->command_start);
		CHECK_FALSE(info->command_end);
		CHECK_FALSE(info->network_begin);
		CHECK_FALSE(info->network_end);
		REQUIRE(info->copy_begin);
		CHECK(info->transfer_begin == info->copy_begin);
		CHECK(info->transfer_end == info->copy_end);
		CHECK(info->copy_begin <= info->copy_end);
		CHECK(info->copy_end <= info->host_task_start);
		CHECK(info->host_task_start <= info->host_task_end);
		CHECK(info->host_task_end <= info->complete);
	}

	const auto copy = event;
	const auto info = event.try_get_profiling_info();
	REQUIRE(info);
	check_build_timestamps(*info);
	CHECK(info->node_id == 0);
	CHECK(info->task_id > 0);
	CHECK_FALSE(info->host_task_start);
	CHECK_FALSE(info->host_task_end);
	CHECK_FALSE(info->transfer_begin);
	CHECK_FALSE(info->transfer_end);
	CHECK(info->calibration.has_value() == (mode == cx::profiling_clock::shared));
	if(info->calibration) {
		CHECK(info->calibration->age >= 0ns);
		CHECK(info->calibration->host_uncertainty == 0ns);
		CHECK(info->calibration->device_uncertainty >= 0ns);
	}
	const auto num_devices = runtime_testspy::get_num_local_devices(runtime::get_instance());
	REQUIRE(info->kernels.size() == num_devices * 2);
	CHECK(info->instruction_build_end <= info->kernel_submit_begin);
	CHECK(info->kernel_submit_end <= info->complete);
	for(size_t i = 0; i < info->kernels.size(); ++i) {
		const auto& k = info->kernels[i];
		CHECK(k.device_id < num_devices);
		CHECK(k.launch_index == i);
		CHECK(info->kernel_submit_begin <= k.kernel_submit_begin);
		CHECK(k.kernel_submit_begin <= k.kernel_submit_end);
		CHECK(k.kernel_submit_end <= info->kernel_submit_end);
		CHECK(info->command_submit <= k.command_submit);
		CHECK(info->command_start <= k.command_start);
		CHECK(k.command_end <= info->command_end);
		CHECK(k.command_end - k.command_start == std::chrono::nanoseconds(k.raw_command_end - k.raw_command_start));
		if(mode == cx::profiling_clock::local) {
			CHECK(k.command_submit == std::chrono::nanoseconds(k.raw_command_submit));
			CHECK(k.command_start == std::chrono::nanoseconds(k.raw_command_start));
			CHECK(k.command_end == std::chrono::nanoseconds(k.raw_command_end));
		}
	}
	const auto again = copy.try_get_profiling_info();
	REQUIRE(again);
	CHECK(again->complete == info->complete);
	CHECK(again->command_start == info->command_start);
	CHECK(again->command_end == info->command_end);
}

TEST_CASE("native timestamps are queried once and only on demand", "[profiling]") {
	struct counted_event : async_event_impl {
		explicit counted_event(int& queries) : queries(queries) {}
		bool is_complete() override { return true; }
		std::optional<kernel_timestamps> get_kernel_timestamps() override {
			++queries;
			return kernel_timestamps{{}, 42, 43, 45};
		}
		int& queries;
	};

	int queries = 0;
	{
		profiling_clock_mapping mapping;
		mapping.native_anchor = 44;
		submission_profile profile(mapping, 0, {});
		profile.kernels.push_back({0, make_async_event<counted_event>(queries)});
		profile.all_batches_received = true;
		profile.complete_if_ready();
		CHECK(profile.is_ready());
		CHECK(queries == 0);
		SECTION("reading twice") {
			CHECK(profile.get().command_submit == -2ns);
			CHECK(profile.get().command_start == -1ns);
			CHECK(profile.get().command_end == 1ns);
			CHECK(queries == 1);
			CHECK(profile.kernels.empty());
			return;
		}
		SECTION("discarding") {}
	}
	CHECK(queries == 0);
}

TEST_CASE("completion requires the final instruction batch even on an idle node", "[profiling]") {
	instruction_profiler profiler;
	const auto profile = std::make_shared<submission_profile>(profiling_clock_mapping{}, 0, submission_profile::clock::now());
	profiler.track({{}, {}, profile, false});
	CHECK_FALSE(profile->is_ready());
	profiler.track({{}, {}, profile, true});
	CHECK(profile->is_ready());
	CHECK(profile->get().complete >= profile->get().submit);
	CHECK(profiler.empty());
}

} // namespace celerity::detail
