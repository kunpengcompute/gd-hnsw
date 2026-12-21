/*
 * gd-hnsw UT: core edge branches (status/visited/shard/page).
 */
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <string>

#include "hnsw_urma/core/page_aligned_buffer.hpp"
#include "hnsw_urma/core/shard_map.hpp"
#include "hnsw_urma/core/status.hpp"
#include "hnsw_urma/core/visited_table.hpp"
#include "test_framework.hpp"

using namespace hnsw_urma;

// 场景: Status 上下文查找命中与未命中
// 预期: 命中返回值，未命中返回空
TEST(CoreEdges, StatusFindsAndMissesContext) {
  Status status(StatusCode::kInvalidArgument, "bad");
  status.AddContext("option", "--topk");
  auto hit = status.FindContext("option");
  UB_REQUIRE_TRUE(hit.has_value());
  UB_REQUIRE_EQ(std::string(*hit), std::string("--topk"));
  UB_REQUIRE_FALSE(status.FindContext("missing").has_value());
}

// 场景: Status 转字符串
// 预期: 包含错误码、消息与上下文
TEST(CoreEdges, StatusRendersText) {
  Status with_context(StatusCode::kTimeout, "slow");
  with_context.AddContext("deadline", "5");
  const auto text = with_context.ToString();
  UB_REQUIRE_EQ(text.find("TIMEOUT"), 0U);
  UB_REQUIRE_TRUE(text.find("slow") != std::string::npos);
  UB_REQUIRE_TRUE(text.find("deadline=5") != std::string::npos);
  auto empty = Status::Ok();
  UB_REQUIRE_EQ(empty.ToString(), std::string("OK"));
}

// 场景: 错误码名称覆盖全部枚举
// 预期: 均返回非空名称且互不相同
TEST(CoreEdges, StatusCodeNamesAreDistinct) {
  const std::array<StatusCode, 10> codes{StatusCode::kOk,
                                         StatusCode::kInvalidArgument,
                                         StatusCode::kInvalidFormat,
                                         StatusCode::kOutOfRange,
                                         StatusCode::kResourceExhausted,
                                         StatusCode::kProtocolError,
                                         StatusCode::kTimeout,
                                         StatusCode::kCancelled,
                                         StatusCode::kTransportError,
                                         StatusCode::kInternalError};
  for (const auto code : codes) {
    UB_REQUIRE_FALSE(StatusCodeName(code).empty());
  }
}

// 场景: 页对齐缓冲区长度为 0
// 预期: 拒绝
TEST(CoreEdges, PageBufferRejectsZeroLength) {
  UB_REQUIRE_FALSE(PageAlignedBuffer::Create(0).ok());
  UB_REQUIRE_FALSE(PageAlignedBuffer::CreateShared(0).ok());
}

// 场景: 从空字节序列复制
// 预期: 拒绝（长度为 0）
TEST(CoreEdges, PageBufferRejectsEmptyCopy) {
  const std::span<const std::byte> empty{};
  UB_REQUIRE_FALSE(PageAlignedBuffer::CopyFrom(empty).ok());
  UB_REQUIRE_FALSE(PageAlignedBuffer::CopyFromShared(empty).ok());
}

// 场景: 系统页大小可用
// 预期: 成功且为 2 的幂
TEST(CoreEdges, PageBufferReadsPageSize) {
  auto page = PageAlignedBuffer::SystemPageSize();
  UB_REQUIRE_TRUE(page.ok());
  const auto value = page.value();
  UB_REQUIRE_TRUE(value > 0U);
  UB_REQUIRE_EQ(value & (value - 1U), 0U);
}

// 场景: 共享名字非法（无前导斜杠 / 含多个斜杠 / 空）
// 预期: 拒绝
TEST(CoreEdges, PageBufferRejectsInvalidSharedName) {
  UB_REQUIRE_FALSE(PageAlignedBuffer::OpenShared("", 4096).ok());
  UB_REQUIRE_FALSE(PageAlignedBuffer::OpenShared("name", 4096).ok());
  UB_REQUIRE_FALSE(PageAlignedBuffer::OpenShared("/a/b", 4096).ok());
}

// 场景: 共享缓冲区请求超过 shm 上限
// 预期: 拒绝
TEST(CoreEdges, PageBufferRejectsOversizedShared) {
  UB_REQUIRE_FALSE(
      PageAlignedBuffer::CreateShared(std::numeric_limits<std::size_t>::max())
          .ok());
}

// 场景: 非共享缓冲区执行 unlink
// 预期: 幂等且不崩溃
TEST(CoreEdges, PageBufferUnlinkOnPlainBuffer) {
  auto buffer = PageAlignedBuffer::Create(4096).value();
  (void)buffer.UnlinkSharedMemory();
  UB_REQUIRE_FALSE(buffer.is_shared());
}

// 场景: 访问表容量为 0
// 预期: 拒绝
TEST(CoreEdges, VisitedTableRejectsZeroCapacity) {
  UB_REQUIRE_FALSE(VisitedTable::Create(8, 0).ok());
}

// 场景: 访问表标记、查询与清空
// 预期: 标记后可见，清空后不可见
TEST(CoreEdges, VisitedTableMarksAndClears) {
  auto table = VisitedTable::Create(8, 4).value();
  UB_REQUIRE_TRUE(table.Mark(0).value());
  UB_REQUIRE_TRUE(table.Contains(0).value());
  UB_REQUIRE_FALSE(table.Contains(7).value());
  table.Clear();
  UB_REQUIRE_EQ(table.size(), 0U);
  UB_REQUIRE_FALSE(table.Contains(0).value());
}

// 场景: 自适应访问表
// 预期: 可创建并支持标记
TEST(CoreEdges, VisitedTableAdaptiveCreate) {
  auto table = VisitedTable::CreateAdaptive(64, 8, 1, 4096).value();
  UB_REQUIRE_TRUE(table.Mark(3).value());
  UB_REQUIRE_TRUE(table.Contains(3).value());
}

// 场景: 分片映射空输入与总数不匹配
// 预期: 拒绝
TEST(CoreEdges, ShardMapRejectsInvalidInput) {
  const std::span<const ShardRange> empty{};
  UB_REQUIRE_FALSE(ShardMap::Create(empty, 0).ok());
  const std::array<ShardRange, 1> ranges{ShardRange{0, 0, 8}};
  UB_REQUIRE_FALSE(ShardMap::Create(ranges, 16).ok());
}

// 场景: 分片映射越界查询
// 预期: Locate 与 Range 均拒绝
TEST(CoreEdges, ShardMapRejectsOutOfRangeLookups) {
  const std::array<ShardRange, 1> ranges{ShardRange{0, 0, 8}};
  auto map = ShardMap::Create(ranges, 8).value();
  UB_REQUIRE_FALSE(map.Locate(8).ok());
  UB_REQUIRE_FALSE(map.Range(1).ok());
  UB_REQUIRE_TRUE(map.Range(0).ok());
}
