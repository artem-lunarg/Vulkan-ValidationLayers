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
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#ifdef _MSC_VER
#include <intrin.h>
#endif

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

// Ordered map of non-overlapping, non-empty ranges backed by a Slotted SoA B+ Tree
// with a 64-entry thread-local leaf TLB cache.
// - Internal nodes hold 32 max_end keys + child pointers (tail padded with UINT64_MAX).
// - Leaf nodes hold 16 ends/begins/slot indices + 16 AccessEntry slots (zero intra-leaf entry moves).
class AccessMap {
    static constexpr uint16_t kLeafCap = 16;
    static constexpr uint16_t kInternalCap = 32;
    static constexpr uint16_t kLeafMergeThreshold = 4;
    static constexpr uint16_t kLeafCoalesceLimit = 12;
    static constexpr ResourceAddress kMaxAddress = std::numeric_limits<ResourceAddress>::max();

    struct InternalNode;

    struct Node {
        InternalNode* parent;
        uint16_t count;
        uint8_t is_leaf;
        uint8_t pad;
        uint32_t free_mask;  // Used by LeafNode (bit i == 1 means entry slot i is free)
    };

    struct InternalNode : Node {
        // Empty ctor avoids zero-initializing arrays before padding/filling.
        InternalNode() noexcept {}
        ResourceAddress max_end[kInternalCap];
        Node* children[kInternalCap];
    };

    struct LeafNode : Node {
        static constexpr uint32_t kFullMask = (1u << kLeafCap) - 1u;

        // Empty ctor avoids zero-initializing the uninitialized entry buffer.
        LeafNode() noexcept {}

        LeafNode* prev;
        LeafNode* next;
        ResourceAddress ends[kLeafCap];
        ResourceAddress begins[kLeafCap];
        uint8_t slot[kLeafCap];
        alignas(AccessEntry) unsigned char entry_storage[kLeafCap * sizeof(AccessEntry)];

        void* RawSlot(uint8_t s) noexcept { return entry_storage + s * sizeof(AccessEntry); }
        AccessEntry* SlotPtr(uint8_t s) noexcept {
            return std::launder(reinterpret_cast<AccessEntry*>(entry_storage + s * sizeof(AccessEntry)));
        }
        const AccessEntry* SlotPtr(uint8_t s) const noexcept {
            return std::launder(reinterpret_cast<const AccessEntry*>(entry_storage + s * sizeof(AccessEntry)));
        }
        AccessEntry& EntryAt(uint16_t i) noexcept { return *SlotPtr(slot[i]); }
        const AccessEntry& EntryAt(uint16_t i) const noexcept { return *SlotPtr(slot[i]); }

        static uint32_t FreeMaskAfterDense(uint16_t cnt) noexcept {
            return (cnt >= kLeafCap) ? 0u : (kFullMask & ~((1u << cnt) - 1u));
        }

        uint8_t AllocSlot() noexcept {
            assert(free_mask != 0);
            unsigned long bit = 0;
#ifdef _MSC_VER
            _BitScanForward(&bit, free_mask);
#else
            bit = static_cast<unsigned long>(__builtin_ctz(free_mask));
#endif
            free_mask &= ~(1u << bit);
            return static_cast<uint8_t>(bit);
        }

        void FreeSlot(uint8_t s) noexcept {
            assert(s < kLeafCap && (free_mask & (1u << s)) == 0);
            free_mask |= (1u << s);
        }
    };

    struct alignas(32) TlbEntry {
        uint64_t version;
        ResourceAddress min_end;
        ResourceAddress max_end;
        const LeafNode* leaf;
    };
    static constexpr size_t kTlbSize = 64;
    static thread_local TlbEntry tl_tlb_[kTlbSize];

    static inline size_t TlbIndex(uint64_t version, ResourceAddress x) noexcept {
        const uint64_t h = (version * 0x9E3779B97F4A7C15ULL) ^ ((x >> 10) * 0xBF58476D1CE4E5B9ULL);
        return static_cast<size_t>((h >> 58) & (kTlbSize - 1));
    }

  public:
    template <bool IsConst>
    class IteratorBase {
        using LeafPtr = std::conditional_t<IsConst, const LeafNode*, LeafNode*>;
        using EntryRef = std::conditional_t<IsConst, const AccessEntry&, AccessEntry&>;

      public:
        IteratorBase() noexcept = default;
        template <bool OtherConst, typename = std::enable_if_t<IsConst && !OtherConst>>
        IteratorBase(const IteratorBase<OtherConst>& other) noexcept : leaf_(other.leaf_), idx_(other.idx_) {}

        bool Valid() const noexcept { return leaf_ != nullptr; }
        ResourceAddress Begin() const noexcept { return leaf_->begins[idx_]; }
        ResourceAddress End() const noexcept { return leaf_->ends[idx_]; }
        AccessRange Range() const noexcept { return {leaf_->begins[idx_], leaf_->ends[idx_]}; }
        EntryRef Entry() const noexcept { return leaf_->EntryAt(idx_); }

        IteratorBase& operator++() noexcept {
            if (++idx_ == leaf_->count) {
                leaf_ = leaf_->next;
                idx_ = 0;
            }
            return *this;
        }

        bool operator==(const IteratorBase& rhs) const noexcept { return leaf_ == rhs.leaf_ && idx_ == rhs.idx_; }
        bool operator!=(const IteratorBase& rhs) const noexcept { return !(*this == rhs); }

      private:
        friend class AccessMap;
        template <bool>
        friend class IteratorBase;

        IteratorBase(LeafPtr leaf, uint16_t idx) noexcept : leaf_(leaf), idx_(idx) {}

        LeafPtr leaf_ = nullptr;
        uint16_t idx_ = 0;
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

    iterator First() noexcept { return iterator(head_, 0); }
    const_iterator First() const noexcept { return const_iterator(head_, 0); }

    iterator LowerBound(ResourceAddress range_begin) noexcept {
        auto [leaf, idx] = FindLowerBound(range_begin);
        return iterator(const_cast<LeafNode*>(leaf), idx);
    }
    const_iterator LowerBound(ResourceAddress range_begin) const noexcept {
        auto [leaf, idx] = FindLowerBound(range_begin);
        return const_iterator(leaf, idx);
    }

    template <typename Fn>
    void ForEach(Fn&& fn) {
        for (LeafNode* leaf = head_; leaf != nullptr; leaf = leaf->next) {
            for (uint16_t i = 0; i < leaf->count; ++i) {
                fn(AccessRange(leaf->begins[i], leaf->ends[i]), leaf->EntryAt(i));
            }
        }
    }

    template <typename Fn>
    void ForEach(Fn&& fn) const {
        for (const LeafNode* leaf = head_; leaf != nullptr; leaf = leaf->next) {
            for (uint16_t i = 0; i < leaf->count; ++i) {
                fn(AccessRange(leaf->begins[i], leaf->ends[i]), leaf->EntryAt(i));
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
    static inline uint16_t CountLessEq8(const ResourceAddress* a, ResourceAddress x) noexcept {
        const uint32_t c0 = static_cast<uint32_t>(a[0] <= x) + static_cast<uint32_t>(a[1] <= x) + static_cast<uint32_t>(a[2] <= x) +
                            static_cast<uint32_t>(a[3] <= x);
        const uint32_t c1 = static_cast<uint32_t>(a[4] <= x) + static_cast<uint32_t>(a[5] <= x) + static_cast<uint32_t>(a[6] <= x) +
                            static_cast<uint32_t>(a[7] <= x);
        return static_cast<uint16_t>(c0 + c1);
    }

    static inline uint16_t FindFirstGreater16(const ResourceAddress* a, ResourceAddress x) noexcept {
        const uint16_t off = (a[8] <= x) ? 8 : 0;
        return static_cast<uint16_t>(off + CountLessEq8(a + off, x));
    }

    static inline uint16_t FindFirstGreater32(const ResourceAddress* a, ResourceAddress x) noexcept {
        uint16_t off = (a[16] <= x) ? 16 : 0;
        off = static_cast<uint16_t>(off + ((a[off + 8] <= x) ? 8 : 0));
        return static_cast<uint16_t>(off + CountLessEq8(a + off, x));
    }

    inline std::pair<const LeafNode*, uint16_t> FindLowerBound(ResourceAddress range_begin) const noexcept {
        if (!root_) {
            return {nullptr, 0};
        }
        if (root_->is_leaf) {
            const auto* leaf = static_cast<const LeafNode*>(root_);
            if (leaf->ends[leaf->count - 1] <= range_begin) {
                return {nullptr, 0};
            }
            return {leaf, FindFirstGreater16(leaf->ends, range_begin)};
        }

        assert(version_ != 0);
        TlbEntry& te = tl_tlb_[TlbIndex(version_, range_begin)];
        if (te.version == version_ && range_begin >= te.min_end && range_begin < te.max_end) {
            return {te.leaf, FindFirstGreater16(te.leaf->ends, range_begin)};
        }

        const auto* root_in = static_cast<const InternalNode*>(root_);
        if (root_in->max_end[root_in->count - 1] <= range_begin) {
            return {nullptr, 0};
        }

        ResourceAddress min_end = 0;
        const Node* node = root_;
        do {
            const auto* in = static_cast<const InternalNode*>(node);
            const uint16_t ci = FindFirstGreater32(in->max_end, range_begin);
            if (ci > 0) {
                min_end = in->max_end[ci - 1];
            }
            node = in->children[ci];
        } while (!node->is_leaf);

        const auto* leaf = static_cast<const LeafNode*>(node);
        const uint16_t idx = FindFirstGreater16(leaf->ends, range_begin);
        te.version = version_;
        te.min_end = min_end;
        te.max_end = leaf->ends[leaf->count - 1];
        te.leaf = leaf;
        return {leaf, idx};
    }

    static InternalNode* AllocInternal();
    static LeafNode* AllocLeaf();
    static ResourceAddress NodeMaxEnd(const Node* node) noexcept;
    static uint16_t FindChildIndex(const InternalNode* parent, const Node* child) noexcept;
    static void DestroyEntryRange(LeafNode* leaf, uint16_t from, uint16_t to) noexcept;
    static void ShiftLeft(LeafNode* leaf, uint16_t dst, uint16_t src, uint16_t count) noexcept;
    static void ShiftRightByOne(LeafNode* leaf, uint16_t from, uint16_t count) noexcept;
    static void DestroySubtree(Node* node) noexcept;
    static Node* CloneSubtree(const Node* src, InternalNode* parent, LeafNode*& head, LeafNode*& prev);

    void BumpVersion() noexcept;
    void UpdateMaxEnd(Node* node) noexcept;
    void LinkLeafAfter(LeafNode* left, LeafNode* right) noexcept;
    void UnlinkLeaf(LeafNode* leaf) noexcept;
    void InsertChildAfter(Node* left, Node* right);
    void RemoveChild(Node* child) noexcept;
    LeafNode* SplitLeaf(LeafNode* leaf);
    void TryCoalesceWithNext(LeafNode* leaf) noexcept;

    template <typename ConstructFn>
    iterator InsertAt(iterator pos, const AccessRange& range, ConstructFn&& construct_entry);

    Node* root_ = nullptr;
    LeafNode* head_ = nullptr;
    LeafNode* tail_ = nullptr;
    size_t size_ = 0;
    uint64_t version_ = 0;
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
