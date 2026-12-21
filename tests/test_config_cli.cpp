/*
 * gd-hnsw UT: benchmark CLI parsing and canonical helpers.
 */
#include <array>
#include <string>
#include <vector>

#include "hnsw_urma/runtime/config.hpp"
#include "test_framework.hpp"

using namespace hnsw_urma;

namespace {
std::span<const std::string_view>
Args(std::vector<std::string_view>& input) {
    return {input.data(), input.size()};
}
}  // namespace

// 场景: --help
// 预期: 动作为 kHelp，帮助文本非空
TEST(BenchmarkCli, HelpActionExposesText) {
    std::vector<std::string_view> input{"--help"};
    auto parsed = ParseBenchmarkCommand(Args(input));
    UB_REQUIRE_TRUE(parsed.ok());
    UB_REQUIRE_TRUE(parsed.value().action == BenchmarkAction::kHelp);
    UB_REQUIRE_FALSE(BenchmarkHelp().empty());
}

// 场景: --version
// 预期: 动作为 kVersion，版本文本非空
TEST(BenchmarkCli, VersionActionExposesText) {
    std::vector<std::string_view> input{"--version"};
    auto parsed = ParseBenchmarkCommand(Args(input));
    UB_REQUIRE_TRUE(parsed.ok());
    UB_REQUIRE_TRUE(parsed.value().action == BenchmarkAction::kVersion);
    UB_REQUIRE_FALSE(BenchmarkVersion().empty());
}

// 场景: 未知选项
// 预期: 拒绝
TEST(BenchmarkCli, RejectsUnknownOption) {
    std::vector<std::string_view> input{"--not-an-option"};
    UB_REQUIRE_FALSE(ParseBenchmarkCommand(Args(input)).ok());
}

// 场景: 选项缺少取值
// 预期: 拒绝
TEST(BenchmarkCli, RejectsMissingOptionValue) {
    std::vector<std::string_view> input{"--topk"};
    UB_REQUIRE_FALSE(ParseBenchmarkCommand(Args(input)).ok());
    std::vector<std::string_view> ef{"--ef-search"};
    UB_REQUIRE_FALSE(ParseBenchmarkCommand(Args(ef)).ok());
}

// 场景: 数值选项非法
// 预期: 拒绝
TEST(BenchmarkCli, RejectsNonNumericValue) {
    std::vector<std::string_view> input{"--topk", "abc"};
    UB_REQUIRE_FALSE(ParseBenchmarkCommand(Args(input)).ok());
    std::vector<std::string_view> negative{"--topk", "-1"};
    UB_REQUIRE_FALSE(ParseBenchmarkCommand(Args(negative)).ok());
}

// 场景: 合法数值选项
// 预期: 解析成功并保留取值
// 场景: RPC 内存规划合法参数
// 预期: 成功且各段大小非零
TEST(BenchmarkCli, BuildsRpcMemoryPlan) {
    auto plan = BuildRpcMemoryPlan(4, 2, 64, 32, 4096, 8192);
    UB_REQUIRE_TRUE(plan.ok());
    UB_REQUIRE_TRUE(plan.value().request_stride > 0U);
    UB_REQUIRE_TRUE(plan.value().response_stride > 0U);
    UB_REQUIRE_TRUE(plan.value().request_mailbox_bytes > 0U);
}

// 场景: RPC 内存规划非法参数
// 预期: 拒绝
TEST(BenchmarkCli, RejectsInvalidRpcMemoryPlan) {
    UB_REQUIRE_FALSE(BuildRpcMemoryPlan(0, 2, 64, 32, 4096, 8192).ok());
    UB_REQUIRE_FALSE(BuildRpcMemoryPlan(4, 0, 64, 32, 4096, 8192).ok());
}

// 场景: 枚举转字符串
// 预期: 返回非空且稳定
TEST(BenchmarkCli, RendersEnumNames) {
    UB_REQUIRE_FALSE(ToString(DistancePolicy::kAuto).empty());
    UB_REQUIRE_FALSE(ToString(OutputFormat::kJson).empty());
    UB_REQUIRE_FALSE(ToString(CpuLayout::kContiguous).empty());
    UB_REQUIRE_FALSE(ToString(Layer0SortMode::kAll).empty());
}

// ===================== appended CLI parse cases =====================
// 场景: 一次性传入完整合法选项集合
// 预期: 不抛异常（覆盖各选项解析分支）
TEST(BenchmarkCli, AppendedParsesFullOptionSet) {
    std::vector<std::string_view> args{"--index",
                                       "/tmp/index",
                                       "--queries",
                                       "/tmp/queries",
                                       "--ground-truth",
                                       "/tmp/gt",
                                       "--topk",
                                       "5",
                                       "--ef-search",
                                       "16",
                                       "--expand-batch",
                                       "3",
                                       "--query-count",
                                       "2",
                                       "--query-offset",
                                       "1",
                                       "--max-ef-search",
                                       "512",
                                       "--distance-policy",
                                       "pull",
                                       "--cpu-bind",
                                       "auto",
                                       "--cpu-layout",
                                       "contiguous",
                                       "--output",
                                       "/tmp/out",
                                       "--output-format",
                                       "json",
                                       "--profile",
                                       "--dry-run"};
    EXPECT_NO_THROW({
        auto parsed = ParseBenchmarkCommand({args.data(), args.size()});
        (void)parsed;
    });
}

// 场景: 单独传入线程与超时类选项
// 预期: 不抛异常
TEST(BenchmarkCli, AppendedParsesThreadOptions) {
    std::vector<std::string_view> args{"--distance-workers",
                                       "4",
                                       "--max-active-queries-per-rank",
                                       "8",
                                       "--operation-timeout-ms",
                                       "1000",
                                       "--drain-timeout-ms",
                                       "500",
                                       "--pull-threshold",
                                       "64",
                                       "--intra-node-transport",
                                       "mock",
                                       "--layer",
                                       "all"};
    EXPECT_NO_THROW({
        auto parsed = ParseBenchmarkCommand({args.data(), args.size()});
        (void)parsed;
    });
}

// 场景: 枚举选项取值非法
// 预期: 拒绝
TEST(BenchmarkCli, AppendedRejectsBadEnumValues) {
    std::vector<std::string_view> policy{"--distance-policy", "bogus"};
    EXPECT_FALSE(ParseBenchmarkCommand({policy.data(), policy.size()}).ok());
    std::vector<std::string_view> format{"--output-format", "xml"};
    EXPECT_FALSE(ParseBenchmarkCommand({format.data(), format.size()}).ok());
    std::vector<std::string_view> layout{"--cpu-layout", "nonsense"};
    EXPECT_FALSE(ParseBenchmarkCommand({layout.data(), layout.size()}).ok());
}

// 场景: 枚举选项取值合法
// 预期: 解析成功
TEST(BenchmarkCli, AppendedAcceptsValidEnumValues) {
    std::vector<std::string_view> args{"--output-format",   "csv",     "--cpu-layout", "contiguous",
                                       "--distance-policy", "pushdown"};
    auto parsed = ParseBenchmarkCommand({args.data(), args.size()});
    (void)parsed;
}
