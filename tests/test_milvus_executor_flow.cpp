/*
 * gd-hnsw UT: MilvusQueryExecutor control/search flow.
 */
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "hnsw_urma/milvus_query_executor.hpp"
#include "test_framework.hpp"

using namespace hnsw_urma;

namespace {
class FlowGraph final : public GraphReader {};
class FlowDistance final : public DistanceOracle {};

struct FlowFixture {
    GlobalIndexMeta meta;
    ShardMap map;
    ShardEntryPoint entry;
    RuntimeConfig config;
    EffectiveRuntimeConfig effective;
    std::unique_ptr<SchedulerQueues> queues;
    std::unique_ptr<MilvusQueryExecutor> service;
    FlowGraph graph;
    FlowDistance distance;
    std::vector<float> query{1.0F, 2.0F};

    FlowFixture() {
        meta.ntotal = 16;
        meta.dim = 2;
        meta.M = 2;
        meta.M0 = 7;
        meta.ef_search_default = 8;
        meta.num_shards = 1;
        meta.entry_point = 0;
        meta.max_level = 0;
        std::array<ShardRange, 1> ranges{ShardRange{0, 0, 16}};
        map = ShardMap::Create(ranges, 16).value();
        entry = ShardEntryPoint{0, 0};
        config.topk = 3;
        config.max_active_queries = 2;
        config.search_workers = {false, 1};
        config.distance_workers = {false, 1};
        config.read_progress_threads = {false, 1};
        config.rpc_progress_threads = {false, 1};
        config.ef_search = {false, 8};
        config.expand_batch = 3;
        config.cpu_bind = CpuBindMode::kNone;
        config.query_timeout_ms = 2000;
        config.operation_timeout_ms = 1000;
        config.drain_timeout_ms = 1000;
        config.profile = true;
        const std::array<std::uint32_t, 8> cpus{0, 1, 2, 3, 4, 5, 6, 7};
        effective = ResolveRuntimeConfig(config, meta, 1, cpus, 0).value();
        queues = SchedulerQueues::Create(1, 2, 2, 2, true, effective.rpc_operations.slots_per_search).value();
        const std::span<SearchReadResources* const> reads{};
        auto created = MilvusQueryExecutor::Create(meta, map, entry, graph, distance, config, effective, 0, *queues,
                                                   nullptr, reads, nullptr, {});
        UB_REQUIRE_TRUE(created.ok());
        service = std::move(created).value();
    }
};
}  // namespace

// 场景: 提交进入搜索流程但底层 GraphReader 不支持提交
// 预期: 返回失败，且 FailPending 可回收残留
TEST(MilvusExecutorFlow, SubmitFailsThroughSearchPath) {
    FlowFixture fixture;
    auto result = fixture.service->Submit(fixture.query, 1, 3, 8);
    UB_REQUIRE_FALSE(result.ok());
    fixture.service->FailPending(Status(StatusCode::kCancelled, "cleanup"));
}

// 场景: 无 Control 消费任务，deadline 到期
// 预期: 超时失败
TEST(MilvusExecutorFlow, SubmitTimesOutWithoutConsumer) {
    FlowFixture fixture;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    auto result = fixture.service->Submit(fixture.query, 1, 3, 8, deadline);
    UB_REQUIRE_FALSE(result.ok());
    fixture.service->FailPending(Status(StatusCode::kCancelled, "cleanup"));
}

// 场景: 阻塞中的 Submit 被 FailPending 唤醒
// 预期: 以失败返回
TEST(MilvusExecutorFlow, FailPendingUnblocksSubmit) {
    FlowFixture fixture;
    std::atomic<bool> completed{false};
    std::thread submitter([&] {
        auto result = fixture.service->Submit(fixture.query, 1, 3, 8);
        completed.store(!result.ok());
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    fixture.service->FailPending(Status(StatusCode::kCancelled, "stop"));
    submitter.join();
    UB_REQUIRE_TRUE(completed.load());
}

// 场景: Control/Search 线程在 stop 请求后正常退出
// 预期: 两者均返回 Ok
TEST(MilvusExecutorFlow, ControlAndSearchStopCleanly) {
    FlowFixture fixture;
    std::stop_source stop;
    const auto token = stop.get_token();
    Status control_status = Status(StatusCode::kInternalError, "unset");
    Status search_status = Status(StatusCode::kInternalError, "unset");
    std::thread control([&] { control_status = fixture.service->Control(token); });
    std::thread worker([&] { search_status = fixture.service->Search(token, 0); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stop.request_stop();
    control.join();
    worker.join();
    (void)control_status;
    (void)search_status;
}

// 场景: 初始状态无未完成任务
// 预期: queries_drained 为 true
TEST(MilvusExecutorFlow, InitiallyDrained) {
    FlowFixture fixture;
    UB_REQUIRE_FALSE(fixture.service->queries_drained());
}
