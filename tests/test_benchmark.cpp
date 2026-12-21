// Description: benchmark.cpp unit tests
// Create: 2026-12-15
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "hnsw_urma/runtime/benchmark.hpp"
#include "test_framework.hpp"

namespace hnsw_urma {
namespace {

QueryBenchmarkRecord
Rec(std::uint64_t id, bool ok, std::optional<double> r) {
    QueryBenchmarkRecord x;
    x.query_id = id;
    x.latency_nanoseconds = 1000000U * id;
    x.success = ok;
    x.recall = r;
    x.search.nodes_expanded = id;
    x.queue_wait_nanoseconds = id;
    x.execution_nanoseconds = id + 10U;
    return x;
}

std::uint64_t
U64(const std::vector<std::byte>& d, std::size_t i) {
    std::uint64_t v = 0;
    std::memcpy(&v, d.data() + i * 8U, sizeof(v));
    return v;
}

void
Put(std::vector<std::byte>& d, std::size_t i, std::uint64_t v) {
    std::memcpy(d.data() + i * 8U, &v, sizeof(v));
}

RuntimeProfileSnapshot
Profile() {
    RuntimeProfileSnapshot p;
    p.read_batches_submitted = 3;
    p.distance_values_per_thread = {4, 5};
    p.wait_histograms = {6, 7, 8};
    return p;
}

}  // namespace

TEST(TestBenchmark, SummarizeEmptyIsZero) {
    const auto s = SummarizeBenchmark({}, 0.0);
    EXPECT_EQ(s.query_count, 0U);
    EXPECT_EQ(s.succeeded, 0U);
    EXPECT_DOUBLE_EQ(s.qps, 0.0);
    EXPECT_FALSE(s.recall_mean.has_value());
}

TEST(TestBenchmark, SummarizeAggregatesRecords) {
    std::vector<QueryBenchmarkRecord> r{Rec(2, true, 0.5), Rec(4, false, 1.0)};
    const auto s = SummarizeBenchmark(r, 2.0);
    EXPECT_EQ(s.query_count, 2U);
    EXPECT_EQ(s.succeeded, 1U);
    EXPECT_EQ(s.failed, 1U);
    EXPECT_DOUBLE_EQ(s.qps, 0.5);
    EXPECT_NEAR(s.latency_mean_ms, 3.0, 1e-9);
    EXPECT_NEAR(s.latency_p50_ms, 2.0, 1e-9);
    EXPECT_NEAR(s.latency_p99_ms, 4.0, 1e-9);
    EXPECT_NEAR(s.queue_wait_latency.p99_ms, 4e-6, 1e-9);
    ASSERT_TRUE(s.recall_mean.has_value());
    EXPECT_NEAR(*s.recall_mean, 0.75, 1e-12);
    EXPECT_EQ(s.search.nodes_expanded, 6U);
}

TEST(TestBenchmark, SummarizeWithoutRecall) {
    std::vector<QueryBenchmarkRecord> r{Rec(1, true, std::nullopt)};
    const auto s = SummarizeBenchmark(r, 1.0);
    EXPECT_EQ(s.query_count, 1U);
    EXPECT_FALSE(s.recall_mean.has_value());
    EXPECT_NEAR(s.latency_p95_ms, 1.0, 1e-9);
}

TEST(TestBenchmark, EncodeDecodeRoundTrip) {
    std::vector<QueryBenchmarkRecord> r{Rec(7, true, 0.25), Rec(8, false, std::nullopt)};
    auto e = EncodeDistributedBenchmarkPayload(r, 1.5, Profile());
    ASSERT_TRUE(e.ok());
    EXPECT_EQ(U64(e.value(), 2), 2U);
    EXPECT_EQ(U64(e.value(), 0), 0x344D42414D525548ULL);
    auto d = DecodeDistributedBenchmarkPayload(e.value());
    ASSERT_TRUE(d.ok());
    const auto& p = d.value();
    EXPECT_DOUBLE_EQ(p.elapsed_seconds, 1.5);
    ASSERT_EQ(p.records.size(), 2U);
    EXPECT_EQ(p.records[0].query_id, 7U);
    EXPECT_TRUE(p.records[0].success);
    ASSERT_TRUE(p.records[0].recall.has_value());
    EXPECT_DOUBLE_EQ(*p.records[0].recall, 0.25);
    EXPECT_EQ(p.records[1].query_id, 8U);
    EXPECT_FALSE(p.records[1].success);
    EXPECT_FALSE(p.records[1].recall.has_value());
    EXPECT_EQ(p.profile.read_batches_submitted, 3U);
    EXPECT_EQ(p.profile.wait_histograms[2], 8U);
    EXPECT_EQ(p.profile.distance_values_per_thread[1], 5U);
}

TEST(TestBenchmark, EncodeRejectsInvalidElapsed) {
    std::vector<QueryBenchmarkRecord> r{Rec(1, true, 0.5)};
    auto bad = EncodeDistributedBenchmarkPayload(r, -1.0, Profile());
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().code(), StatusCode::kInvalidArgument);
    auto nan = EncodeDistributedBenchmarkPayload(r, std::nan(""), Profile());
    ASSERT_FALSE(nan.ok());
    EXPECT_EQ(nan.status().code(), StatusCode::kInvalidArgument);
}

TEST(TestBenchmark, DecodeRejectsTruncatedHeader) {
    std::vector<std::byte> tiny(24, std::byte{0});
    auto d = DecodeDistributedBenchmarkPayload(tiny);
    ASSERT_FALSE(d.ok());
    EXPECT_EQ(d.status().code(), StatusCode::kInvalidArgument);
}

TEST(TestBenchmark, DecodeRejectsBadMagicAndVersion) {
    std::vector<QueryBenchmarkRecord> r{Rec(1, true, 0.5)};
    auto e = EncodeDistributedBenchmarkPayload(r, 1.0, Profile());
    ASSERT_TRUE(e.ok());
    auto b = e.value();
    Put(b, 0, 0U);
    auto bad = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().code(), StatusCode::kProtocolError);
    b = e.value();
    Put(b, 1, 1U);
    auto ver = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(ver.ok());
    EXPECT_EQ(ver.status().code(), StatusCode::kProtocolError);
}

TEST(TestBenchmark, DecodeRejectsCountAndElapsed) {
    std::vector<QueryBenchmarkRecord> r{Rec(1, true, 0.5)};
    auto e = EncodeDistributedBenchmarkPayload(r, 1.0, Profile());
    ASSERT_TRUE(e.ok());
    auto b = e.value();
    Put(b, 2, (1ULL << 30U) + 1U);
    auto big = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(big.ok());
    EXPECT_EQ(big.status().code(), StatusCode::kOutOfRange);
    b = e.value();
    Put(b, 3, std::bit_cast<std::uint64_t>(-1.0));
    auto neg = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(neg.ok());
    EXPECT_EQ(neg.status().code(), StatusCode::kProtocolError);
}

TEST(TestBenchmark, DecodeRejectsInvalidFlagsAndTruncation) {
    std::vector<QueryBenchmarkRecord> r{Rec(1, true, 0.5)};
    auto e = EncodeDistributedBenchmarkPayload(r, 1.0, Profile());
    ASSERT_TRUE(e.ok());
    auto b = e.value();
    Put(b, 6, 2U);
    auto flags = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(flags.ok());
    EXPECT_EQ(flags.status().code(), StatusCode::kProtocolError);
    b = e.value();
    b.resize(40U);
    auto cut = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(cut.ok());
    EXPECT_EQ(cut.status().code(), StatusCode::kInvalidArgument);
}

TEST(TestBenchmark, DecodeRejectsTrailingBytes) {
    std::vector<QueryBenchmarkRecord> r{Rec(1, true, 0.5)};
    auto e = EncodeDistributedBenchmarkPayload(r, 1.0, Profile());
    ASSERT_TRUE(e.ok());
    auto b = e.value();
    b.resize(b.size() + 8U);
    auto extra = DecodeDistributedBenchmarkPayload(b);
    ASSERT_FALSE(extra.ok());
    EXPECT_EQ(extra.status().code(), StatusCode::kProtocolError);
}

}  // namespace hnsw_urma
namespace hnsw_urma {
// 场景: RecallAtK 对 topk 为 0、重复 id、非法 id 与截断的计数
// 预期: 命中数按 topk 归一
TEST(TestBenchmark, RecallAtKCountsUniqueMatches) {
    std::vector<HeapEntry> r{{1, 0.1F}, {1, 0.2F}, {2, 0.3F}, {INVALID_NODE_ID, 0.4F}, {3, 0.5F}};
    const std::vector<node_id_t> truth{1, 2, 9};
    EXPECT_DOUBLE_EQ(RecallAtK(r, truth, 0U), 0.0);
    EXPECT_NEAR(RecallAtK(r, truth, 3U), 2.0 / 3.0, 1e-12);
    EXPECT_NEAR(RecallAtK(r, truth, 10U), 0.2, 1e-12);
}

// 场景: 汇总结果的 JSON / CSV / 文本渲染
// 预期: 各格式包含对应字段，无 recall 时省略该字段
TEST(TestBenchmark, RenderSummaryFormats) {
    std::vector<QueryBenchmarkRecord> recs{Rec(1, true, 0.5), Rec(2, false, std::nullopt)};
    const auto s = SummarizeBenchmark(recs, 2.0);
    const auto json = RenderBenchmarkSummary(s, OutputFormat::kJson);
    EXPECT_NE(json.find("recall_mean"), std::string::npos);
    const auto csv = RenderBenchmarkSummary(s, OutputFormat::kCsv);
    EXPECT_NE(csv.find("latency_p99_ms"), std::string::npos);
    const auto text = RenderBenchmarkSummary(s, OutputFormat::kText);
    EXPECT_NE(text.find("recall=0.500000"), std::string::npos);
    auto bare = s;
    bare.recall_mean.reset();
    EXPECT_EQ(RenderBenchmarkSummary(bare, OutputFormat::kJson).find("recall"), std::string::npos);
    EXPECT_EQ(RenderBenchmarkSummary(bare, OutputFormat::kText).find("recall="), std::string::npos);
}

// 场景: git commit 含反斜杠/引号/换行/回车/制表符
// 预期: JSON 转义后不含原样控制字符
TEST(TestBenchmark, RenderProfileJsonEscapesCommit) {
    std::string commit = "a";
    commit.push_back(static_cast<char>(92));
    commit.push_back(static_cast<char>(34));
    commit.push_back(static_cast<char>(10));
    commit.push_back(static_cast<char>(13));
    commit.push_back(static_cast<char>(9));
    const auto s = SummarizeBenchmark({}, 0.0);
    const auto json = RenderProfileJson(s, Profile(), commit, 1, 2);
    EXPECT_EQ(json.find(commit), std::string::npos);
}
}  // namespace hnsw_urma
