/*
 * gd-hnsw UT: topology layout and owner map branches.
 */
#include <array>
#include <string>

#include "hnsw_urma/runtime/topology.hpp"
#include "test_framework.hpp"

using namespace hnsw_urma;

namespace {
CpuRoleCounts
OneEach() {
    CpuRoleCounts counts;
    counts.search = 1;
    counts.distance = 1;
    counts.read_progress = 1;
    counts.rpc_progress = 1;
    counts.reserved = 1;
    return counts;
}

std::vector<CpuTopologyEntry>
Entries(const std::vector<std::uint32_t>& cpus, std::uint32_t llc) {
    std::vector<CpuTopologyEntry> entries;
    for (const auto cpu : cpus) {
        entries.push_back(CpuTopologyEntry{cpu, cpu, llc});
    }
    return entries;
}
}  // namespace

// 场景: 角色计数总和与 CPU 集合大小不一致
// 预期: InvalidArgument
TEST(TopologyLayout, ContiguousRejectsMismatchedCounts) {
    const std::array<std::uint32_t, 4> cpus{0, 1, 2, 3};
    auto counts = OneEach();
    auto result = BuildContiguousCpuLayout(cpus, counts);
    UB_REQUIRE_FALSE(result.ok());
    UB_REQUIRE_EQ(result.status().code(), StatusCode::kInvalidArgument);
}

// 场景: 某个角色线程数为 0
// 预期: InvalidArgument
TEST(TopologyLayout, ContiguousRejectsZeroRole) {
    const std::array<std::uint32_t, 5> cpus{0, 1, 2, 3, 4};
    auto counts = OneEach();
    counts.search = 0;
    UB_REQUIRE_FALSE(BuildContiguousCpuLayout(cpus, counts).ok());
}

// 场景: CPU 集合为空
// 预期: InvalidArgument
TEST(TopologyLayout, ContiguousRejectsEmptyCpuSet) {
    const std::span<const std::uint32_t> empty{};
    UB_REQUIRE_FALSE(BuildContiguousCpuLayout(empty, OneEach()).ok());
}

// 场景: CPU 集合含重复项
// 预期: InvalidArgument
TEST(TopologyLayout, ContiguousRejectsDuplicateCpus) {
    const std::array<std::uint32_t, 5> cpus{0, 1, 1, 2, 3};
    UB_REQUIRE_FALSE(BuildContiguousCpuLayout(cpus, OneEach()).ok());
}

// 场景: 合法均分
// 预期: 成功且各角色数量与请求一致
TEST(TopologyLayout, ContiguousAcceptsBalancedSplit) {
    const std::array<std::uint32_t, 5> cpus{0, 1, 2, 3, 4};
    auto result = BuildContiguousCpuLayout(cpus, OneEach());
    UB_REQUIRE_TRUE(result.ok());
    const auto& layout = result.value();
    UB_REQUIRE_EQ(layout.search.size(), 1U);
    UB_REQUIRE_EQ(layout.distance.size(), 1U);
    UB_REQUIRE_EQ(layout.read_progress.size(), 1U);
    UB_REQUIRE_EQ(layout.rpc_progress.size(), 1U);
    UB_REQUIRE_EQ(layout.reserved.size(), 1U);
}

// 场景: LLC 拓扑条目数与 CPU 集合不一致
// 预期: InvalidArgument
TEST(TopologyLayout, LlcIsolatedRejectsTopologySizeMismatch) {
    const std::array<std::uint32_t, 5> cpus{0, 1, 2, 3, 4};
    const std::array<std::uint32_t, 3> partial{0, 1, 2};
    auto entries = Entries(std::vector<std::uint32_t>(partial.begin(), partial.end()), 0);
    UB_REQUIRE_FALSE(BuildLlcIsolatedCpuLayout(cpus, entries, OneEach()).ok());
}

// 场景: LLC 拓扑合法且 CPU 独占
// 预期: 成功且各角色数量正确
TEST(TopologyLayout, LlcIsolatedAcceptsDistinctLlcs) {
    const std::vector<std::uint32_t> cpus{0, 1, 2, 3, 4};
    std::vector<CpuTopologyEntry> entries;
    for (std::uint32_t i = 0; i < cpus.size(); ++i) {
        entries.push_back(CpuTopologyEntry{cpus[i], i, i});
    }
    auto result = BuildLlcIsolatedCpuLayout(cpus, entries, OneEach());
    UB_REQUIRE_TRUE(result.ok());
    UB_REQUIRE_EQ(result.value().search.size(), 1U);
    UB_REQUIRE_EQ(result.value().reserved.size(), 1U);
}

// 场景: LLC 拓扑非法（条目缺失）
// 预期: InvalidArgument
TEST(TopologyLayout, LlcSpreadRejectsMissingTopology) {
    const std::vector<std::uint32_t> cpus{0, 1, 2, 3, 4};
    const std::span<const CpuTopologyEntry> none{};
    UB_REQUIRE_FALSE(BuildLlcSpreadCpuLayout(cpus, none, OneEach()).ok());
}

// 场景: LLC spread 合法
// 预期: 成功
TEST(TopologyLayout, LlcSpreadAcceptsSharedLlcs) {
    const std::vector<std::uint32_t> cpus{0, 1, 2, 3, 4};
    auto entries = Entries(cpus, 0);
    auto result = BuildLlcSpreadCpuLayout(cpus, entries, OneEach());
    UB_REQUIRE_TRUE(result.ok());
    UB_REQUIRE_EQ(result.value().search.size(), 1U);
}

// 场景: 通信线程数为 0
// 预期: InvalidArgument
TEST(TopologyOwnerMap, RejectsZeroThreadCounts) {
    UB_REQUIRE_FALSE(BuildCommunicationOwnerMap(2, 0, 0, 1).ok());
    UB_REQUIRE_FALSE(BuildCommunicationOwnerMap(2, 0, 1, 0).ok());
    UB_REQUIRE_FALSE(BuildCommunicationOwnerMap(0, 0, 1, 1).ok());
}

// 场景: 单 rank
// 预期: 本地 rank 不分配 owner
TEST(TopologyOwnerMap, SingleRankKeepsLocalOwnerFree) {
    auto result = BuildCommunicationOwnerMap(1, 0, 1, 1);
    UB_REQUIRE_TRUE(result.ok());
    const auto& map = result.value();
    UB_REQUIRE_EQ(map.read_owner_by_rank.size(), 1U);
    UB_REQUIRE_EQ(map.read_owner_by_rank[0], kNoCommunicationOwner);
    UB_REQUIRE_EQ(map.rpc_owner_by_rank[0], kNoCommunicationOwner);
}

// 场景: 多 rank 按远端 rank 升序均衡分配
// 预期: 本地 rank 空闲，远端 rank 分配到不同 owner
TEST(TopologyOwnerMap, DistributesRemoteRanksInOrder) {
    auto result = BuildCommunicationOwnerMap(4, 0, 2, 2);
    UB_REQUIRE_TRUE(result.ok());
    const auto& map = result.value();
    UB_REQUIRE_EQ(map.read_owner_by_rank.size(), 4U);
    UB_REQUIRE_EQ(map.read_owner_by_rank[0], kNoCommunicationOwner);
    UB_REQUIRE_EQ(map.read_owner_by_rank[1], 0U);
    UB_REQUIRE_EQ(map.read_owner_by_rank[2], 1U);
    UB_REQUIRE_EQ(map.read_owner_by_rank[3], 0U);
    UB_REQUIRE_EQ(map.read_owned_ranks.size(), 2U);
    UB_REQUIRE_EQ(map.read_owned_ranks[0].size(), 2U);
}

// 场景: 格式化 owner map
// 预期: 输出非空且包含本地 rank 标记语义
TEST(TopologyOwnerMap, FormatsOwnerMap) {
    auto result = BuildCommunicationOwnerMap(2, 0, 1, 1);
    UB_REQUIRE_TRUE(result.ok());
    const auto text = FormatCommunicationOwnerMap(result.value());
    UB_REQUIRE_FALSE(text.empty());
}

// ===================== appended cpu discovery cases =====================
// 场景: 从 /sys 发现真实 CPU 拓扑
// 预期: 成功返回每个 CPU 的条目
TEST(TopologyLayout, AppendedDiscoversCpuTopology) {
    const std::array<std::uint32_t, 2> cpus{0, 1};
    auto topology = DiscoverCpuTopology(cpus);
    UB_REQUIRE_TRUE(topology.ok());
    UB_REQUIRE_EQ(topology.value().size(), 2U);
    for (const auto& entry : topology.value()) {
        UB_REQUIRE_TRUE(entry.cpu == 0U || entry.cpu == 1U);
    }
}

// 场景: 从 /sys 发现 NUMA 节点
// 预期: 成功且至少返回一个节点
TEST(TopologyLayout, AppendedDiscoversNumaNodes) {
    const std::array<std::uint32_t, 1> cpus{0};
    auto nodes = DiscoverNumaNodes(cpus);
    UB_REQUIRE_TRUE(nodes.ok());
    UB_REQUIRE_FALSE(nodes.value().empty());
}

// 场景: 发现不存在的 CPU
// 预期: 返回错误而不是崩溃
TEST(TopologyLayout, AppendedRejectsUnknownCpu) {
    const std::array<std::uint32_t, 1> cpus{4095};
    auto topology = DiscoverCpuTopology(cpus);
    EXPECT_FALSE(topology.ok());
}

// 场景: 空 CPU 集合的 NUMA 发现
// 预期: 返回错误
TEST(TopologyLayout, AppendedRejectsEmptyNumaInput) {
    const std::span<const std::uint32_t> empty{};
    EXPECT_FALSE(DiscoverNumaNodes(empty).ok());
}

// 场景: 空 CPU 集合的拓扑发现
// 预期: 返回错误
TEST(TopologyLayout, AppendedRejectsEmptyTopologyInput) {
    const std::span<const std::uint32_t> empty{};
    EXPECT_FALSE(DiscoverCpuTopology(empty).ok());
}

// 场景: sysfs 中不存在的 CPU 编号
// 预期: LLC/NUMA 发现返回错误
TEST(TopologyLayout, AppendedRejectsInvalidSysfsCpu) {
    const std::array<std::uint32_t, 1> bad{9999};
    EXPECT_FALSE(DiscoverCpuTopology(bad).ok());
    EXPECT_FALSE(DiscoverNumaNodes(bad).ok());
}

// 场景: 空 CPU 集与单 CPU 的 sysfs 拓扑发现
// 预期: 空集报错，单 CPU 成功或返回内部错误
TEST(TopologyLayout, AppendedDiscoversSingleCpuOrReportsError) {
    const std::span<const std::uint32_t> none{};
    EXPECT_FALSE(DiscoverCpuTopology(none).ok());
    EXPECT_FALSE(DiscoverNumaNodes(none).ok());
    const std::array<std::uint32_t, 1> one{0};
    const auto r = DiscoverCpuTopology(one);
    if (r.ok())
        EXPECT_FALSE(r.value().empty());
    else
        EXPECT_EQ(r.status().code(), StatusCode::kInternalError);
}
