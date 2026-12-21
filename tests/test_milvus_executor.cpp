/*
 * gd-hnsw UT: MilvusQueryExecutor admission guards.
 */
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <vector>

#include "hnsw_urma/milvus_query_executor.hpp"
#include "test_framework.hpp"

using namespace hnsw_urma;

namespace {
class NullGraph final : public GraphReader {};
class NullDistance final : public DistanceOracle {};

struct Fixture {
    GlobalIndexMeta meta;
    ShardMap map;
    ShardEntryPoint entry;
    RuntimeConfig config;
    EffectiveRuntimeConfig effective;
    std::unique_ptr<SchedulerQueues> queues;
    std::unique_ptr<MilvusQueryExecutor> service;
    NullGraph graph;
    NullDistance distance;
    std::vector<float> query{1.0F, 2.0F};
    int reported{0};

    Fixture() {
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
        auto created =
            MilvusQueryExecutor::Create(meta, map, entry, graph, distance, config, effective, 0, *queues, nullptr,
                                        reads, nullptr, [this](const MilvusQueryExecutor::Profile&) { ++reported; });
        UB_REQUIRE_TRUE(created.ok());
        service = std::move(created).value();
    }
};
}  // namespace

// 场景: nq 与向量长度不匹配
// 预期: 拒绝且不崩溃
TEST(MilvusExecutor, RejectsShapeMismatch) {
    Fixture fixture;
    auto result = fixture.service->Submit(fixture.query, 2, 3, 8);
    UB_REQUIRE_FALSE(result.ok());
}

// 场景: nq 为 0
// 预期: 拒绝
TEST(MilvusExecutor, RejectsZeroNq) {
    Fixture fixture;
    UB_REQUIRE_FALSE(fixture.service->Submit(fixture.query, 0, 3, 8).ok());
}

// 场景: topk 为 0
// 预期: 拒绝
TEST(MilvusExecutor, RejectsZeroTopk) {
    Fixture fixture;
    UB_REQUIRE_FALSE(fixture.service->Submit(fixture.query, 1, 0, 8).ok());
}

// 场景: ef 小于 topk
// 预期: 拒绝
TEST(MilvusExecutor, RejectsEfBelowTopk) {
    Fixture fixture;
    UB_REQUIRE_FALSE(fixture.service->Submit(fixture.query, 1, 3, 2).ok());
}

// 场景: ef 超出上限
// 预期: 拒绝
TEST(MilvusExecutor, RejectsEfAboveCeiling) {
    Fixture fixture;
    UB_REQUIRE_FALSE(fixture.service->Submit(fixture.query, 1, 3, 1U << 20).ok());
}

// 场景: 查询向量含 NaN
// 预期: 拒绝
TEST(MilvusExecutor, RejectsNonFiniteQuery) {
    Fixture fixture;
    std::vector<float> bad{1.0F, std::nanf("")};
    UB_REQUIRE_FALSE(fixture.service->Submit(bad, 1, 3, 8).ok());
}

// 场景: 请求 deadline 已过期
// 预期: 拒绝
TEST(MilvusExecutor, RejectsExpiredDeadline) {
    Fixture fixture;
    const auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    UB_REQUIRE_FALSE(fixture.service->Submit(fixture.query, 1, 3, 8, past).ok());
}

// 场景: StopAdmission 后提交
// 预期: 拒绝
TEST(MilvusExecutor, RejectsSubmitAfterStopAdmission) {
    Fixture fixture;
    fixture.service->StopAdmission();
    UB_REQUIRE_FALSE(fixture.service->Submit(fixture.query, 1, 3, 8).ok());
}
