/* Copyright (c) 2019-2026 The Khronos Group Inc.
 * Copyright (c) 2019-2026 Valve Corporation
 * Copyright (c) 2019-2026 LunarG, Inc.
 * Copyright (C) 2019-2026 Google Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "sync/sync_common.h"
#include "sync/sync_access_state.h"
#include "sync/sync_image_encoding.h"
#include "containers/range.h"
#include "containers/container_utils.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace syncval {

// An AccessMap value describing accesses for the key's range.
// In the common case, one access state covers the whole range.
// Strided encoding represents accesses to multiple subranges.
struct AccessEntry {
    struct StridedAccess {
        StridedRange range;
        AccessState access_state;  // State inside the strided segments
        bool has_outside_state;

        StridedAccess(const StridedRange& range, const AccessState& access_state, bool has_outside_state)
            : range(range), access_state(access_state), has_outside_state(has_outside_state) {}
    };

    AccessState access_state;  // State for the whole key, or outside the strided segments
    std::unique_ptr<StridedAccess> strided_access;

    AccessEntry(const AccessState& access_state) : access_state(access_state) {}
    AccessEntry(const AccessEntry& other) : access_state(other.access_state) {
        if (other.strided_access) {
            CopyStridedAccess(other);
        }
    }
    AccessEntry(AccessEntry&& other) noexcept = default;
    AccessEntry& operator=(const AccessEntry&) = delete;
    AccessEntry& operator=(AccessEntry&&) = delete;

    void Assign(const AccessState& access);
    void Resolve(const AccessEntry& other, const AccessStateFunction& apply_global_barriers, bool replace = false);
    void TryCollapseStridedAccess(const AccessRange& range);
    bool CanMerge(const AccessEntry& other) const;

    AccessState& GetInsideAccessState() { return strided_access ? strided_access->access_state : access_state; }
    const AccessState& GetInsideAccessState() const { return strided_access ? strided_access->access_state : access_state; }
    bool HasAbsentOutsideSpans() const { return strided_access && !strided_access->has_outside_state; }

    bool IsStridedRangeCompatible(const StridedRange& range) const { return !strided_access || strided_access->range == range; }
    bool IsStridedRangeCompatible(const AccessEntry& other) const {
        return !other.strided_access || IsStridedRangeCompatible(other.strided_access->range);
    }

    template <typename Action>
    void VisitStates(const Action& action) {
        if (!strided_access || strided_access->has_outside_state) {
            action(access_state);
        }
        if (strided_access) {
            action(strided_access->access_state);
        }
    }
    template <typename Action>
    void VisitStates(const Action& action) const {
        if (!strided_access || strided_access->has_outside_state) {
            action(access_state);
        }
        if (strided_access) {
            action(std::as_const(strided_access->access_state));
        }
    }

    template <typename Action>
    bool VisitStates(AccessRange range, const Action& action) const {
        if (!strided_access) {
            return action(range, &access_state);
        }
        if (range.empty()) {
            return false;
        }
        const AccessState* outside_state = strided_access->has_outside_state ? &access_state : nullptr;
        const AccessState* state;
        bool inside;

        // Spans alternate between inside and outside, so at most two spans need to be checked
        const AccessRange first = strided_access->range.NextSpan(range, inside);
        state = inside ? &strided_access->access_state : outside_state;
        if (state && action(first, state)) {
            return true;
        }
        const AccessRange second = strided_access->range.NextSpan({first.end, range.end}, inside);
        state = inside ? &strided_access->access_state : outside_state;
        if (state && second.non_empty() && action(second, state)) {
            return true;
        }
        return false;
    }

    template <typename Action>
    bool VisitSpans(AccessRange range, const Action& action) const {
        if (!strided_access) {
            return action(range, &access_state);
        }
        while (range.non_empty()) {
            bool inside;
            const AccessRange span = strided_access->range.NextSpan(range, inside);
            const AccessState* span_access = nullptr;
            if (inside) {
                span_access = &strided_access->access_state;
            } else if (strided_access->has_outside_state) {
                span_access = &access_state;
            }
            if (action(span, span_access)) {
                return true;
            }
            range.begin = span.end;
        }
        return false;
    }

  private:
    void CopyStridedAccess(const AccessEntry& other);
};

// Ordered map of non-overlapping, non-empty ranges backed by a 2-level flat block directory.
// Top level stores parallel sorted block max-ends (8 bytes/block) and block pointers.
// Each block stores up to 16 entries in SoA layout (ends[], begins[], entries[]) so lookups
// touch only contiguous 8-byte end keys.
class AccessMap {
    static constexpr uint16_t kBlockCap = 16;

    struct Block {
        ResourceAddress ends[kBlockCap];
        ResourceAddress begins[kBlockCap];
        uint16_t count = 0;
        uint16_t pad_[3];  // Aligns entry_storage without triggering MSVC C4324
        alignas(AccessEntry) unsigned char entry_storage[kBlockCap * sizeof(AccessEntry)];

        // Empty ctor avoids zero-initializing the uninitialized entry buffer.
        Block() noexcept {}

        void* RawSlot(uint16_t i) noexcept { return entry_storage + i * sizeof(AccessEntry); }
        AccessEntry* SlotPtr(uint16_t i) noexcept {
            return std::launder(reinterpret_cast<AccessEntry*>(entry_storage + i * sizeof(AccessEntry)));
        }
        const AccessEntry* SlotPtr(uint16_t i) const noexcept {
            return std::launder(reinterpret_cast<const AccessEntry*>(entry_storage + i * sizeof(AccessEntry)));
        }
    };

  public:
    template <bool IsConst>
    class IteratorBase {
        using MapPtr = std::conditional_t<IsConst, const AccessMap*, AccessMap*>;
        using BlockPtr = std::conditional_t<IsConst, const Block*, Block*>;
        using EntryRef = std::conditional_t<IsConst, const AccessEntry&, AccessEntry&>;

      public:
        IteratorBase() noexcept = default;
        template <bool OtherConst, typename = std::enable_if_t<IsConst && !OtherConst>>
        IteratorBase(const IteratorBase<OtherConst>& other) noexcept
            : map_(other.map_), block_(other.block_), block_idx_(other.block_idx_), slot_idx_(other.slot_idx_) {}

        bool Valid() const noexcept { return block_ != nullptr; }
        ResourceAddress Begin() const noexcept { return block_->begins[slot_idx_]; }
        ResourceAddress End() const noexcept { return block_->ends[slot_idx_]; }
        AccessRange Range() const noexcept { return {block_->begins[slot_idx_], block_->ends[slot_idx_]}; }
        EntryRef Entry() const noexcept { return *block_->SlotPtr(slot_idx_); }

        IteratorBase& operator++() noexcept {
            if (++slot_idx_ < block_->count) {
                return *this;
            }
            slot_idx_ = 0;
            if (++block_idx_ < map_->blocks_.size()) {
                block_ = map_->blocks_[block_idx_];
            } else {
                block_ = nullptr;
            }
            return *this;
        }

        bool operator==(const IteratorBase& rhs) const noexcept { return block_ == rhs.block_ && slot_idx_ == rhs.slot_idx_; }
        bool operator!=(const IteratorBase& rhs) const noexcept { return !(*this == rhs); }

      private:
        friend class AccessMap;
        template <bool>
        friend class IteratorBase;

        IteratorBase(MapPtr map, BlockPtr block, uint32_t block_idx, uint16_t slot_idx) noexcept
            : map_(map), block_(block), block_idx_(block_idx), slot_idx_(slot_idx) {}

        MapPtr map_ = nullptr;
        BlockPtr block_ = nullptr;
        uint32_t block_idx_ = 0;
        uint16_t slot_idx_ = 0;
    };

    using iterator = IteratorBase<false>;
    using const_iterator = IteratorBase<true>;

    AccessMap() noexcept = default;
    ~AccessMap() { Clear(); }
    AccessMap(const AccessMap&) = delete;
    AccessMap& operator=(const AccessMap&) = delete;
    AccessMap& operator=(AccessMap&&) = delete;

    // Explicit copy assignment to control all places where full map copies happen
    void Assign(const AccessMap& other);
    void Clear() noexcept;
    size_t Size() const noexcept { return size_; }

    iterator First() noexcept { return blocks_.empty() ? iterator() : iterator(this, blocks_[0], 0, 0); }
    const_iterator First() const noexcept { return blocks_.empty() ? const_iterator() : const_iterator(this, blocks_[0], 0, 0); }

    iterator LowerBound(ResourceAddress range_begin) noexcept {
        if (blocks_.empty() || range_begin >= block_max_ends_.back()) {
            return {};
        }
        const auto [bi, si] = FindLowerBound(range_begin);
        return iterator(this, blocks_[bi], bi, si);
    }
    const_iterator LowerBound(ResourceAddress range_begin) const noexcept {
        if (blocks_.empty() || range_begin >= block_max_ends_.back()) {
            return {};
        }
        const auto [bi, si] = FindLowerBound(range_begin);
        return const_iterator(this, blocks_[bi], bi, si);
    }

    template <typename Fn>
    void ForEach(Fn&& fn) {
        for (Block* blk : blocks_) {
            for (uint16_t i = 0; i < blk->count; ++i) {
                fn(AccessRange(blk->begins[i], blk->ends[i]), *blk->SlotPtr(i));
            }
        }
    }

    template <typename Fn>
    void ForEach(Fn&& fn) const {
        for (const Block* blk : blocks_) {
            for (uint16_t i = 0; i < blk->count; ++i) {
                fn(AccessRange(blk->begins[i], blk->ends[i]), *blk->SlotPtr(i));
            }
        }
    }

    // Insert a non-empty range into a known non-overlapping gap immediately before |pos|
    // (or at the end when !pos.Valid()). Returns an iterator to the inserted entry.
    iterator InsertBefore(iterator pos, const AccessRange& range, const AccessEntry& entry);
    iterator InsertBefore(iterator pos, const AccessRange& range, const AccessState& access_state);

    // Split entry at |pos| at |split_point|. Returns an iterator to the lower half.
    iterator Split(iterator pos, ResourceAddress split_point);

    // Erase entry at |pos|. Returns an iterator to the next entry (or invalid iterator).
    iterator Erase(iterator pos);

    // Merge |count| (>= 2) adjacent entries starting at |first|, retaining the last entry's state.
    // Returns an iterator to the merged entry.
    iterator Merge(iterator first, size_t count);

    void InfillGaps(const AccessRange& range, const AccessState& access_state);
    void ConvertToRegularEntries(AccessRange range);

  private:
    static inline uint32_t FindFirstGreater(const ResourceAddress* arr, uint32_t n, ResourceAddress x) noexcept {
        uint32_t lo = 0;
        uint32_t len = n;
        while (len > 1) {
            const uint32_t half = len >> 1;
            lo = (arr[lo + half - 1] <= x) ? (lo + half) : lo;
            len -= half;
        }
        return lo;
    }

    inline std::pair<uint32_t, uint16_t> FindLowerBound(ResourceAddress range_begin) const noexcept {
        const uint32_t num_blocks = static_cast<uint32_t>(blocks_.size());
        uint32_t bi = 0;
        if (num_blocks <= 16) {
            while (block_max_ends_[bi] <= range_begin) {
                ++bi;
            }
        } else {
            bi = FindFirstGreater(block_max_ends_.data(), num_blocks, range_begin);
        }
        const Block* blk = blocks_[bi];
        return {bi, static_cast<uint16_t>(FindFirstGreater(blk->ends, blk->count, range_begin))};
    }

    static void DestroyBlock(Block* blk) noexcept;
    static Block* CloneBlock(const Block& src);
    void SplitFullBlock(uint32_t block_idx);
    void TryCoalesceWithNext(uint32_t block_idx) noexcept;

    template <typename ConstructFn>
    iterator InsertAt(iterator pos, const AccessRange& range, ConstructFn&& construct_entry);

    std::vector<ResourceAddress> block_max_ends_;
    std::vector<Block*> blocks_;
    size_t size_ = 0;
};

// Split a range into pieces bound by the intersection of the iterator's range and the supplied range
AccessMap::iterator Split(AccessMap::iterator pos, AccessMap& map, const AccessRange& range);

// Combines directly adjacent ranges with equal AccessState
void Consolidate(AccessMap& map);

// Apply an operation over a range map, infilling where content is absent, updating where content is present.
// The passed pos must either be a lower bound (or invalid) or be strictly less than the range.
// Map entries that intersect range.begin or range.end are split at the intersection point.
template <typename InfillUpdateOps>
AccessMap::iterator InfillUpdateRange(AccessMap& map, AccessMap::iterator pos, const AccessRange& range,
                                      const InfillUpdateOps& ops) {
    assert(range.non_empty());
    assert(pos == map.LowerBound(range.begin) || pos.Range().strictly_less(range));

    if (pos.Valid() && pos.Range().strictly_less(range)) {
        // If ranges are monotonically increasing, the next map entry may be the lower bound
        ++pos;
        if (pos.Valid() && pos.Range().strictly_less(range)) {
            pos = map.LowerBound(range.begin);
        }
    }
    assert(pos == map.LowerBound(range.begin));

    if (pos.Valid() && range.begin > pos.Begin()) {
        pos = map.Split(pos, range.begin);
        ++pos;
    }

    ResourceAddress current_begin = range.begin;
    while (pos.Valid() && current_begin < range.end) {
        if (current_begin < pos.Begin()) {
            const AccessRange gap_range(current_begin, std::min(range.end, pos.Begin()));
            pos = ops.infill(map, pos, gap_range);
            current_begin = gap_range.end;
        } else {
            assert(current_begin == pos.Begin());
            if (pos.End() > range.end) {
                pos = map.Split(pos, range.end);
            }
            ops.update(pos);
            current_begin = pos.End();
            ++pos;
        }
    }

    if (current_begin < range.end) {
        pos = ops.infill(map, pos, AccessRange(current_begin, range.end));
    }
    return pos;
}

}  // namespace syncval
