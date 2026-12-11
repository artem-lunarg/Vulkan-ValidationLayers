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
 *
 * John Zulauf <jzulauf@lunarg.com>
 *
 */
#pragma once

#include "sync/sync_common.h"
#include "sync/sync_access_state.h"
#include "sync/sync_image_encoding.h"
#include "containers/range.h"
#include "containers/container_utils.h"

#include <algorithm>
#include <cassert>
#include <array>
#include <iterator>
#include <optional>
#include <vector>
#include <memory>
#include <utility>

namespace syncval {

// There are two types of comparisons of AccessMap ranges:
//  a)  Two non-empty, non-overlapping ranges.
//      This happens when we compare two ranges from the access map, for example, during insert operation.
//      The "less" comparison that works here is: (range_a.end <= range_b.begin)
//
//  b)  Non-empty range vs empty range. The empty range here is a single point passed to LowerBound.
//      We compare this single point against non-empty ranges from the access map.
//      The "less" comparison from a) works for b) too, except one configuration, when point A coincides
//      with the beginning of non-empty range B. The comparison must return false here (e.g. not less).
//      That's because the lower bound for such point A is a range B itself. The comparision from a) has
//      to be extended with additional check: (range_a.begin < range_b.begin). This correctly handles
//      this special case and does not affect result of (range_a.end <= range_b.begin) in all other cases.
struct AccessMapCompare {
    bool operator()(const AccessRange& a, const AccessRange& b) const { return a.end <= b.begin && a.begin < b.begin; }
};

// An AccessMap value describing accesses for the key's range.
// In the common case, one access state covers the whole range.
// Strided encoding represents accesses to multiple subranges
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
    AccessEntry(const AccessEntry& other);
    AccessEntry(AccessEntry&& other) = default;

    void Assign(const AccessState& access);

    // Resolve other into this entry.
    // Apply global barriers to this entry before merging.
    // If both entries are strided, their strided ranges must match
    void Resolve(const AccessEntry& other, const AccessStateFunction& apply_global_barriers, bool replace = false);

    // Replace the strided access with a regular access if one of its states covers range.
    // The entry must only be used within range afterwards
    void TryCollapseStridedAccess(const AccessRange& range);

    // Check whether this entry and the adjacent |other| entry can share one access state
    bool CanMerge(const AccessEntry& other) const;

    AccessState& GetInsideAccessState() { return strided_access ? strided_access->access_state : access_state; }
    const AccessState& GetInsideAccessState() const { return strided_access ? strided_access->access_state : access_state; }
    bool HasAbsentOutsideSpans() const { return strided_access && !strided_access->has_outside_state; }

    bool IsStridedRangeCompatible(const StridedRange& range) const { return !strided_access || strided_access->range == range; }
    bool IsStridedRangeCompatible(const AccessEntry& other) const {
        return !other.strided_access || IsStridedRangeCompatible(other.strided_access->range);
    }

    // Visit each stored access state once. An absent outside state is skipped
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

    // Visit each access state within range once, in address order. The action receives
    // the state's first span and a non-null state pointer. An absent outside state is skipped.
    // |range| must be contained within the entry's key range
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

    // Visit inside and outside spans of the strided range in address order,
    // or |range| for a regular entry. An absent outside state is reported as null.
    // |range| must be contained within the entry's key range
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
};

template <size_t LeafCapacity = 32>
class BlockedMap {
    using Value = std::pair<AccessRange, AccessEntry>;
    struct Leaf;
    struct Slot {
        std::optional<Value> value;
        Slot* next;
        Slot* prev;
        Leaf* leaf;
    };
    struct Leaf {
        std::array<ResourceAddress, LeafCapacity> ends;
        std::array<Slot*, LeafCapacity> slots;
        size_t used = 0;
        size_t directory_index = 0;

        size_t Find(ResourceAddress end) const {
            return std::lower_bound(ends.begin(), ends.begin() + used, end) - ends.begin();
        }
    };
    struct DirectoryEntry {
        ResourceAddress end;
        std::unique_ptr<Leaf> leaf;
    };
    std::vector<DirectoryEntry> directory_;
    std::vector<std::unique_ptr<Slot[]>> pages_;
    Slot* free_ = nullptr;
    Slot* first_ = nullptr;
    Slot* last_ = nullptr;
    size_t page_cursor_ = 0;
    size_t page_capacity_ = 0;
    size_t size_ = 0;

    Slot* Acquire() {
        if (free_) {
            auto slot = free_;
            free_ = free_->next;
            return slot;
        }
        if (page_cursor_ == page_capacity_) {
            const size_t capacity = std::clamp(page_capacity_ * 2, size_t(4), size_t(64));
            pages_.emplace_back(new Slot[capacity]);
            page_capacity_ = capacity;
            page_cursor_ = 0;
        }
        return pages_.back().get() + page_cursor_++;
    }

    Leaf* NewLeaf(size_t index) {
        auto entry = DirectoryEntry{0, std::make_unique<Leaf>()};
        auto leaf = entry.leaf.get();
        directory_.insert(directory_.begin() + index, std::move(entry));
        for (size_t i = index; i < directory_.size(); ++i) {
            directory_[i].leaf->directory_index = i;
        }
        return leaf;
    }

    void Refresh(const Leaf& leaf) {
        directory_[leaf.directory_index].end = leaf.ends[leaf.used - 1];
    }

    Leaf* MakeRoom(Leaf* leaf, size_t& pos) {
        auto right = NewLeaf(leaf->directory_index + 1);
        if (pos == LeafCapacity && right->directory_index + 1 == directory_.size()) {
            pos = 0;
            return right;
        }
        constexpr size_t mid = LeafCapacity / 2;
        right->used = LeafCapacity - mid;
        std::copy_n(leaf->ends.begin() + mid, right->used, right->ends.begin());
        std::copy_n(leaf->slots.begin() + mid, right->used, right->slots.begin());
        for (size_t i = 0; i < right->used; ++i) {
            right->slots[i]->leaf = right;
        }
        leaf->used = mid;
        Refresh(*leaf);
        Refresh(*right);
        if (pos >= mid) {
            pos -= mid;
            return right;
        }
        return leaf;
    }

    Slot* InsertOpen(Slot* successor, const AccessRange& range, const AccessEntry& entry) {
        Leaf* leaf = successor ? successor->leaf : (last_ ? last_->leaf : NewLeaf(0));
        size_t pos = successor ? leaf->Find(successor->value->first.end) : leaf->used;
        if (leaf->used == LeafCapacity) {
            leaf = MakeRoom(leaf, pos);
        }
        Slot* slot = Acquire();
        slot->value.emplace(range, entry);
        slot->leaf = leaf;
        slot->prev = successor ? successor->prev : last_;
        slot->next = successor;
        if (slot->prev) {
            slot->prev->next = slot;
        } else {
            first_ = slot;
        }
        if (successor) {
            successor->prev = slot;
        } else {
            last_ = slot;
        }
        std::copy_backward(leaf->ends.begin() + pos, leaf->ends.begin() + leaf->used, leaf->ends.begin() + leaf->used + 1);
        std::copy_backward(leaf->slots.begin() + pos, leaf->slots.begin() + leaf->used, leaf->slots.begin() + leaf->used + 1);
        leaf->ends[pos] = range.end;
        leaf->slots[pos] = slot;
        ++leaf->used;
        ++size_;
        Refresh(*leaf);
        return slot;
    }

    Slot* Lookup(ResourceAddress address) const {
        const auto dir = std::upper_bound(directory_.begin(), directory_.end(), address,
            [](ResourceAddress address, const DirectoryEntry& entry) { return address < entry.end; });
        if (dir == directory_.end()) {
            return nullptr;
        }
        const Leaf& leaf = *dir->leaf;
        auto it = std::upper_bound(leaf.ends.begin(), leaf.ends.begin() + leaf.used, address);
        return leaf.slots[it - leaf.ends.begin()];
    }

  public:
    template <bool Constant>
    class Iterator {
        friend class BlockedMap;
        template <bool> friend class Iterator;
        const BlockedMap* map_ = nullptr;
        Slot* slot_ = nullptr;
        Iterator(const BlockedMap* map, Slot* slot) : map_(map), slot_(slot) {}
      public:
        using iterator_category = std::bidirectional_iterator_tag;
        using difference_type = std::ptrdiff_t;
        using value_type = Value;
        using pointer = std::conditional_t<Constant, const Value*, Value*>;
        using reference = std::conditional_t<Constant, const Value&, Value&>;
        Iterator() = default;
        template <bool SourceConst, typename = std::enable_if_t<Constant && !SourceConst>>
        Iterator(const Iterator<SourceConst>& other) : map_(other.map_), slot_(other.slot_) {}
        pointer operator->() const { return &*slot_->value; }
        reference operator*() const { return *slot_->value; }
        Iterator& operator++() { slot_ = slot_->next; return *this; }
        Iterator& operator--() { slot_ = slot_ ? slot_->prev : map_->last_; return *this; }
        Iterator operator++(int) { auto old = *this; ++(*this); return old; }
        Iterator operator--(int) { auto old = *this; --(*this); return old; }
        template <bool Other> bool operator==(const Iterator<Other>& other) const {
            return slot_ == other.slot_ && map_ == other.map_;
        }
        template <bool Other> bool operator!=(const Iterator<Other>& other) const { return !(*this == other); }
    };
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;
    using value_type = Value;
    using index_type = ResourceAddress;
    iterator begin() { return iterator(this, first_); }
    iterator end() { return iterator(this, nullptr); }
    const_iterator begin() const { return const_iterator(this, first_); }
    const_iterator end() const { return const_iterator(this, nullptr); }
    iterator LowerBound(ResourceAddress address) { return iterator(this, Lookup(address)); }
    const_iterator LowerBound(ResourceAddress address) const { return const_iterator(this, Lookup(address)); }
    size_t Size() const { return size_; }
    iterator Insert(const_iterator hint, const AccessRange& range, const AccessEntry& entry) {
        Slot* right = hint.slot_;
        Slot* left = right ? right->prev : last_;
        if ((left && left->value->first.end > range.begin) || (right && range.end > right->value->first.begin)) {
            right = Lookup(range.begin);
            if (right && right->value->first.begin < range.end) {
                return iterator(this, right);
            }
        }
        return iterator(this, InsertOpen(right, range, entry));
    }
    iterator Split(iterator it, ResourceAddress address) {
        auto slot = it.slot_;
        auto& range = slot->value->first;
        if (address <= range.begin || address >= range.end) {
            return it;
        }
        auto leaf = slot->leaf;
        size_t pos = leaf->Find(range.end);
        const AccessRange upper(address, range.end);
        range.end = address;
        leaf->ends[pos] = address;
        Refresh(*leaf);
        auto other = InsertOpen(slot->next, upper, slot->value->second);
        other->value->second.TryCollapseStridedAccess(upper);
        slot->value->second.TryCollapseStridedAccess(range);
        return it;
    }
    iterator Erase(iterator it) {
        auto slot = it.slot_;
        auto leaf = slot->leaf;
        auto pos = leaf->Find(slot->value->first.end);
        std::copy(leaf->ends.begin() + pos + 1, leaf->ends.begin() + leaf->used, leaf->ends.begin() + pos);
        std::copy(leaf->slots.begin() + pos + 1, leaf->slots.begin() + leaf->used, leaf->slots.begin() + pos);
        --leaf->used;
        if (leaf->used) {
            Refresh(*leaf);
        } else {
            const auto idx = leaf->directory_index;
            directory_.erase(directory_.begin() + idx);
            for (size_t k = idx; k < directory_.size(); ++k) {
                directory_[k].leaf->directory_index = k;
            }
        }
        auto next = slot->next;
        if (slot->prev) {
            slot->prev->next = next;
        } else {
            first_ = next;
        }
        if (next) {
            next->prev = slot->prev;
        } else {
            last_ = slot->prev;
        }
        slot->value.reset();
        slot->next = free_;
        free_ = slot;
        --size_;
        return iterator(this, next);
    }
    void Erase(iterator first, iterator last) {
        while (first != last) {
            first = Erase(first);
        }
    }
    void Clear() { *this = BlockedMap{}; }
    iterator InfillGap(const_iterator hint, const AccessRange& range, const AccessState& access) {
        assert(hint == LowerBound(range.begin));
        assert(hint == end() || range.end <= hint->first.begin);
        return iterator(this, InsertOpen(hint.slot_, range, access));
    }
    iterator Merge(iterator first, iterator last) {
        const auto start = first->first.begin;
        auto keep = last;
        --keep;
        while (first != keep) {
            first = Erase(first);
        }
        keep->first.begin = start;
        return keep;
    }
    void Assign(const BlockedMap& other) {
        BlockedMap replacement;
        replacement.directory_.reserve((other.Size() + LeafCapacity - 1) / LeafCapacity);
        replacement.pages_.reserve(5 + other.Size() / 64);
        for (const auto& pair : other) {
            replacement.InsertOpen(nullptr, pair.first, pair.second);
        }
        *this = std::move(replacement);
    }
};

class AccessMap : public BlockedMap<> {
  public:
    AccessMap() = default;
    AccessMap& operator=(const AccessMap&) = delete;
    AccessMap& operator=(AccessMap&&) = delete;
    void InfillGaps(const AccessRange& range, const AccessState& access_state);
    void ConvertToRegularEntries(AccessRange range);
};

// Split a range into pieces bound by the intersection of the iterator's range and the supplied range
AccessMap::iterator Split(AccessMap::iterator pos, AccessMap& map, const AccessRange& range);

// Combines directly adjacent ranges with equal AccessState
void Consolidate(AccessMap& map);

// Apply an operation over a range map, infilling where content is absent, updating where content is present.
// The passed pos must either be a lower bound (can be the end iterator) or be strictly less than the range.
// Map entries that intersect range.begin or range.end are split at the intersection point.
template <typename InfillUpdateOps>
AccessMap::iterator InfillUpdateRange(AccessMap& map, AccessMap::iterator pos, const AccessRange& range,
                                      const InfillUpdateOps& ops) {
    assert(range.non_empty());

    const auto end = map.end();
    assert(pos == map.LowerBound(range.begin) || pos->first.strictly_less(range));

    if (pos != end && pos->first.strictly_less(range)) {
        // pos is not a lower bound for the range (pos < range), but if the range is
        // monotonically increasing, the next map entry may be the lower bound
        ++pos;

        // If the new pos is not a lower bound, run the full search
        if (pos != end && pos->first.strictly_less(range)) {
            pos = map.LowerBound(range.begin);
        }
    }
    assert(pos == map.LowerBound(range.begin));

    if (pos != end && range.begin > pos->first.begin) {
        // Lower bound starts before the range.
        // Split the entry so that a new entry starts exactly at the range.begin
        pos = map.Split(pos, range.begin);
        ++pos;
    }

    AccessMap::index_type current_begin = range.begin;
    while (pos != end && current_begin < range.end) {
        if (current_begin < pos->first.begin) {  // infill the gap
            const AccessRange gap_range(current_begin, std::min(range.end, pos->first.begin));

            ops.infill(map, pos, gap_range);

            // Advance current location.
            // Do not advance pos, as it's the next map entry to visit
            current_begin = pos->first.begin;
        } else {  // update existing entry
            assert(current_begin == pos->first.begin);

            // Split the current map entry if it goes beyond range.end.
            // This ensures the update is restricted to the given range.
            if (pos->first.end > range.end) {
                pos = map.Split(pos, range.end);
            }

            ops.update(pos);

            // Advance both current location and map entry
            current_begin = pos->first.end;
            ++pos;
        }
    }

    // Fill to the end if needed
    if (current_begin < range.end) {
        ops.infill(map, pos, AccessRange(current_begin, range.end));
    }
    return pos;
}

}  // namespace syncval
