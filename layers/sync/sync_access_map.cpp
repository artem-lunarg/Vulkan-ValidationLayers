/* Copyright (c) 2026 The Khronos Group Inc.
 * Copyright (c) 2026 Valve Corporation
 * Copyright (c) 2026 LunarG, Inc.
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

#include "sync_access_map.h"

namespace syncval {

namespace {

// Move-construct |count| entries into uninitialized destination slots [dst_idx..dst_idx+count)
// and destroy the moved-from source slots [src_idx..src_idx+count).
// Safe for disjoint blocks or same-block left shifts (dst_idx < src_idx).
template <typename Block>
void MoveEntriesForward(Block* dst_blk, uint16_t dst_idx, Block* src_blk, uint16_t src_idx, uint16_t count) noexcept {
    for (uint16_t i = 0; i < count; ++i) {
        AccessEntry* src = src_blk->SlotPtr(static_cast<uint16_t>(src_idx + i));
        ::new (dst_blk->RawSlot(static_cast<uint16_t>(dst_idx + i))) AccessEntry(std::move(*src));
        src->~AccessEntry();
    }
}

// Shift [from..from+count) right by one into uninitialized slot (from + count), leaving slot |from| uninitialized.
template <typename Block>
void ShiftEntriesRightByOne(Block* blk, uint16_t from, uint16_t count) noexcept {
    for (uint16_t i = count; i > 0; --i) {
        const uint16_t src_idx = static_cast<uint16_t>(from + i - 1);
        AccessEntry* src = blk->SlotPtr(src_idx);
        ::new (blk->RawSlot(static_cast<uint16_t>(src_idx + 1))) AccessEntry(std::move(*src));
        src->~AccessEntry();
    }
}

}  // namespace

void AccessEntry::CopyStridedAccess(const AccessEntry& other) {
    strided_access = std::make_unique<StridedAccess>(*other.strided_access);
}

void AccessEntry::Assign(const AccessState& access) {
    access_state.Assign(access);
    strided_access.reset();
}

void AccessEntry::Resolve(const AccessEntry& other, const AccessStateFunction& apply_global_barriers, bool replace) {
    assert(IsStridedRangeCompatible(other));

    if (replace && !other.strided_access) {
        Assign(other.access_state);
        return;
    }
    if (!strided_access && !other.strided_access) {
        apply_global_barriers(&access_state);
        access_state.Resolve(other.access_state);
        return;
    }

    if (!strided_access) {
        strided_access = std::make_unique<StridedAccess>(other.strided_access->range, access_state, true);
    }

    if (replace) {
        strided_access->access_state.Assign(other.GetInsideAccessState());
    } else {
        apply_global_barriers(&strided_access->access_state);
        strided_access->access_state.Resolve(other.GetInsideAccessState());
    }

    const bool other_has_outside = !other.strided_access || other.strided_access->has_outside_state;
    if (other_has_outside) {
        if (strided_access->has_outside_state && !replace) {
            apply_global_barriers(&access_state);
            access_state.Resolve(other.access_state);
        } else {
            access_state.Assign(other.access_state);
        }
        strided_access->has_outside_state = true;
    }
}

void AccessEntry::TryCollapseStridedAccess(const AccessRange& range) {
    if (strided_access) {
        if (strided_access->range.Covers(range)) {
            Assign(strided_access->access_state);
        } else if (strided_access->has_outside_state && !strided_access->range.Intersects(range)) {
            strided_access.reset();
        }
    }
}

bool AccessEntry::CanMerge(const AccessEntry& other) const {
    return !strided_access && !other.strided_access && access_state == other.access_state;
}

void AccessMap::DestroyBlock(Block* blk) noexcept {
    for (uint16_t i = 0; i < blk->count; ++i) {
        blk->SlotPtr(i)->~AccessEntry();
    }
    delete blk;
}

AccessMap::Block* AccessMap::CloneBlock(const Block& src) {
    Block* dst = new Block();
    const uint16_t count = src.count;
    dst->count = count;
    std::memcpy(dst->ends, src.ends, count * sizeof(ResourceAddress));
    std::memcpy(dst->begins, src.begins, count * sizeof(ResourceAddress));
    for (uint16_t i = 0; i < count; ++i) {
        ::new (dst->RawSlot(i)) AccessEntry(*src.SlotPtr(i));
    }
    return dst;
}

void AccessMap::Clear() noexcept {
    for (Block* blk : blocks_) {
        DestroyBlock(blk);
    }
    block_max_ends_.clear();
    blocks_.clear();
    size_ = 0;
}

void AccessMap::Assign(const AccessMap& other) {
    if (this == &other) {
        return;
    }
    Clear();
    if (other.blocks_.empty()) {
        return;
    }
    block_max_ends_ = other.block_max_ends_;
    blocks_.reserve(other.blocks_.size());
    for (const Block* src : other.blocks_) {
        blocks_.push_back(CloneBlock(*src));
    }
    size_ = other.size_;
}

void AccessMap::SplitFullBlock(uint32_t block_idx) {
    Block* left = blocks_[block_idx];
    assert(left->count == kBlockCap);
    constexpr uint16_t kLeftCount = kBlockCap / 2;
    constexpr uint16_t kRightCount = kBlockCap - kLeftCount;

    Block* right = new Block();
    right->count = kRightCount;
    std::memcpy(right->ends, left->ends + kLeftCount, kRightCount * sizeof(ResourceAddress));
    std::memcpy(right->begins, left->begins + kLeftCount, kRightCount * sizeof(ResourceAddress));
    MoveEntriesForward(right, 0, left, kLeftCount, kRightCount);

    left->count = kLeftCount;
    block_max_ends_[block_idx] = left->ends[kLeftCount - 1];
    block_max_ends_.insert(block_max_ends_.begin() + block_idx + 1, right->ends[kRightCount - 1]);
    blocks_.insert(blocks_.begin() + block_idx + 1, right);
}

void AccessMap::TryCoalesceWithNext(uint32_t block_idx) noexcept {
    if (block_idx + 1 >= blocks_.size()) {
        return;
    }
    Block* left = blocks_[block_idx];
    Block* right = blocks_[block_idx + 1];
    constexpr uint16_t kMergeMax = (kBlockCap * 3) / 4;
    if (left->count + right->count > kMergeMax) {
        return;
    }
    const uint16_t lc = left->count;
    const uint16_t rc = right->count;
    std::memcpy(left->ends + lc, right->ends, rc * sizeof(ResourceAddress));
    std::memcpy(left->begins + lc, right->begins, rc * sizeof(ResourceAddress));
    MoveEntriesForward(left, lc, right, 0, rc);
    left->count = static_cast<uint16_t>(lc + rc);
    block_max_ends_[block_idx] = left->ends[left->count - 1];
    delete right;
    block_max_ends_.erase(block_max_ends_.begin() + block_idx + 1);
    blocks_.erase(blocks_.begin() + block_idx + 1);
}

template <typename ConstructFn>
AccessMap::iterator AccessMap::InsertAt(iterator pos, const AccessRange& range, ConstructFn&& construct_entry) {
    assert(range.non_empty());
    assert(!pos.Valid() || range.end <= pos.Begin());

    if (!pos.Valid()) {
        if (!blocks_.empty() && blocks_.back()->count < kBlockCap) {
            const uint32_t bi = static_cast<uint32_t>(blocks_.size() - 1);
            Block* tail = blocks_[bi];
            const uint16_t si = tail->count;
            tail->begins[si] = range.begin;
            tail->ends[si] = range.end;
            construct_entry(tail->RawSlot(si));
            ++tail->count;
            block_max_ends_[bi] = range.end;
            ++size_;
            return iterator(this, tail, bi, si);
        }
        // Append a fresh tail block so monotonic appends pack blocks 100% full
        Block* blk = new Block();
        blk->begins[0] = range.begin;
        blk->ends[0] = range.end;
        construct_entry(blk->RawSlot(0));
        blk->count = 1;
        const uint32_t bi = static_cast<uint32_t>(blocks_.size());
        block_max_ends_.push_back(range.end);
        blocks_.push_back(blk);
        ++size_;
        return iterator(this, blk, bi, 0);
    }

    uint32_t bi = pos.block_idx_;
    uint16_t si = pos.slot_idx_;

    // Spill into previous block if inserting at index 0 of a full block and previous block has room
    if (si == 0 && bi > 0 && blocks_[bi]->count == kBlockCap && blocks_[bi - 1]->count < kBlockCap) {
        --bi;
        Block* prev = blocks_[bi];
        const uint16_t idx = prev->count;
        prev->begins[idx] = range.begin;
        prev->ends[idx] = range.end;
        construct_entry(prev->RawSlot(idx));
        ++prev->count;
        block_max_ends_[bi] = range.end;
        ++size_;
        return iterator(this, prev, bi, idx);
    }

    if (blocks_[bi]->count == kBlockCap) {
        SplitFullBlock(bi);
        if (si > blocks_[bi]->count) {
            si = static_cast<uint16_t>(si - blocks_[bi]->count);
            ++bi;
        }
    }

    Block* blk = blocks_[bi];
    const uint16_t tail = static_cast<uint16_t>(blk->count - si);
    if (tail > 0) {
        std::memmove(blk->ends + si + 1, blk->ends + si, tail * sizeof(ResourceAddress));
        std::memmove(blk->begins + si + 1, blk->begins + si, tail * sizeof(ResourceAddress));
        ShiftEntriesRightByOne(blk, si, tail);
    }
    blk->begins[si] = range.begin;
    blk->ends[si] = range.end;
    construct_entry(blk->RawSlot(si));
    ++blk->count;
    block_max_ends_[bi] = blk->ends[blk->count - 1];
    ++size_;
    return iterator(this, blk, bi, si);
}

AccessMap::iterator AccessMap::InsertBefore(iterator pos, const AccessRange& range, const AccessEntry& entry) {
    return InsertAt(pos, range, [&](void* dst) { ::new (dst) AccessEntry(entry); });
}

AccessMap::iterator AccessMap::InsertBefore(iterator pos, const AccessRange& range, const AccessState& access_state) {
    return InsertAt(pos, range, [&](void* dst) { ::new (dst) AccessEntry(access_state); });
}

AccessMap::iterator AccessMap::Erase(iterator pos) {
    assert(pos.Valid());
    const uint32_t bi = pos.block_idx_;
    const uint16_t si = pos.slot_idx_;
    Block* blk = blocks_[bi];

    blk->SlotPtr(si)->~AccessEntry();
    const uint16_t tail = static_cast<uint16_t>(blk->count - 1 - si);
    if (tail > 0) {
        std::memmove(blk->ends + si, blk->ends + si + 1, tail * sizeof(ResourceAddress));
        std::memmove(blk->begins + si, blk->begins + si + 1, tail * sizeof(ResourceAddress));
        MoveEntriesForward(blk, si, blk, static_cast<uint16_t>(si + 1), tail);
    }
    --blk->count;
    --size_;

    if (blk->count == 0) {
        delete blk;
        block_max_ends_.erase(block_max_ends_.begin() + bi);
        blocks_.erase(blocks_.begin() + bi);
        return (bi < blocks_.size()) ? iterator(this, blocks_[bi], bi, 0) : iterator();
    }

    block_max_ends_[bi] = blk->ends[blk->count - 1];
    if (blk->count <= kBlockCap / 4) {
        TryCoalesceWithNext(bi);
    }

    if (si < blk->count) {
        return iterator(this, blk, bi, si);
    }
    return (bi + 1 < blocks_.size()) ? iterator(this, blocks_[bi + 1], bi + 1, 0) : iterator();
}

AccessMap::iterator AccessMap::Merge(iterator first, size_t count) {
    assert(first.Valid() && count >= 2);
    const ResourceAddress merged_begin = first.Begin();

    // Fast intra-block merge: drop [first .. last-1] in one shift and retain last entry's state.
    const uint32_t bi = first.block_idx_;
    const uint16_t f = first.slot_idx_;
    Block* blk = blocks_[bi];
    if (f + count <= blk->count) {
        const uint16_t drop = static_cast<uint16_t>(count - 1);
        const uint16_t last = static_cast<uint16_t>(f + drop);
        for (uint16_t i = f; i < last; ++i) {
            blk->SlotPtr(i)->~AccessEntry();
        }
        blk->begins[last] = merged_begin;
        const uint16_t tail = static_cast<uint16_t>(blk->count - last);
        std::memmove(blk->ends + f, blk->ends + last, tail * sizeof(ResourceAddress));
        std::memmove(blk->begins + f, blk->begins + last, tail * sizeof(ResourceAddress));
        MoveEntriesForward(blk, f, blk, last, tail);
        blk->count = static_cast<uint16_t>(blk->count - drop);
        size_ -= drop;
        if (blk->count <= kBlockCap / 4) {
            TryCoalesceWithNext(bi);
        }
        return iterator(this, blk, bi, f);
    }

    // Cross-block merge: erase the first (count - 1) entries and extend the retained last entry's begin.
    iterator cur = first;
    for (size_t i = 0; i < count - 1; ++i) {
        cur = Erase(cur);
    }
    assert(cur.Valid());
    cur.block_->begins[cur.slot_idx_] = merged_begin;
    return cur;
}

AccessMap::iterator AccessMap::Split(iterator pos, ResourceAddress split_point) {
    assert(pos.Valid());
    uint32_t bi = pos.block_idx_;
    uint16_t si = pos.slot_idx_;
    Block* blk = blocks_[bi];
    const AccessRange range(blk->begins[si], blk->ends[si]);
    if (!range.includes(split_point) || split_point == range.begin) {
        return pos;
    }

    if (blk->count == kBlockCap) {
        SplitFullBlock(bi);
        if (si >= blocks_[bi]->count) {
            si = static_cast<uint16_t>(si - blocks_[bi]->count);
            ++bi;
        }
        blk = blocks_[bi];
    }

    const uint16_t tail = static_cast<uint16_t>(blk->count - 1 - si);
    if (tail > 0) {
        std::memmove(blk->ends + si + 2, blk->ends + si + 1, tail * sizeof(ResourceAddress));
        std::memmove(blk->begins + si + 2, blk->begins + si + 1, tail * sizeof(ResourceAddress));
        ShiftEntriesRightByOne(blk, static_cast<uint16_t>(si + 1), tail);
    }

    AccessEntry* lower = blk->SlotPtr(si);
    AccessEntry* upper = ::new (blk->RawSlot(static_cast<uint16_t>(si + 1))) AccessEntry(*lower);

    blk->ends[si] = split_point;
    blk->begins[si + 1] = split_point;
    blk->ends[si + 1] = range.end;
    ++blk->count;
    ++size_;

    if (lower->strided_access) {
        upper->TryCollapseStridedAccess({split_point, range.end});
        lower->TryCollapseStridedAccess({range.begin, split_point});
    }
    return iterator(this, blk, bi, si);
}

void AccessMap::InfillGaps(const AccessRange& range, const AccessState& access_state) {
    auto pos = LowerBound(range.begin);
    ResourceAddress begin = range.begin;
    while (begin < range.end) {
        if (!pos.Valid() || begin < pos.Begin()) {
            const ResourceAddress gap_end = !pos.Valid() ? range.end : std::min(range.end, pos.Begin());
            pos = InsertBefore(pos, {begin, gap_end}, access_state);
            ++pos;
            begin = gap_end;
        } else {
            const AccessRange part(begin, std::min(range.end, pos.End()));
            if (pos.Entry().HasAbsentOutsideSpans()) {
                pos = syncval::Split(pos, *this, part);
                AccessEntry& entry = pos.Entry();
                if (entry.strided_access) {
                    entry.access_state.Assign(access_state);
                    entry.strided_access->has_outside_state = true;
                    entry.TryCollapseStridedAccess(part);
                }
            }
            begin = part.end;
            ++pos;
        }
    }
}

void AccessMap::ConvertToRegularEntries(AccessRange range) {
    auto pos = LowerBound(range.begin);
    while (pos.Valid() && pos.Begin() < range.end) {
        if (!pos.Entry().strided_access) {
            ++pos;
            continue;
        }
        pos = syncval::Split(pos, *this, range);
        const AccessRange bounds = pos.Range();
        AccessEntry entry(std::move(pos.Entry()));
        pos = Erase(pos);
        entry.VisitSpans(bounds, [&](const AccessRange& span, const AccessState* state) {
            if (state) {
                pos = InsertBefore(pos, span, *state);
                ++pos;
            }
            return false;
        });
    }
}

AccessMap::iterator Split(AccessMap::iterator pos, AccessMap& map, const AccessRange& range) {
    assert(pos.Valid());
    const AccessRange map_range = pos.Range();
    const AccessRange split_range = map_range & range;
    if (split_range.empty()) {
        return {};
    }
    if (split_range.begin != map_range.begin) {
        pos = map.Split(pos, split_range.begin);
        ++pos;
    }
    if (split_range.end != map_range.end) {
        pos = map.Split(pos, split_range.end);
    }
    return pos;
}

void Consolidate(AccessMap& map) {
    auto cur = map.First();
    while (cur.Valid()) {
        const auto merge_first = cur;
        auto prev = cur;
        ++cur;
        size_t count = 1;
        while (cur.Valid() && cur.Begin() == prev.End() && cur.Entry().CanMerge(prev.Entry())) {
            prev = cur;
            ++cur;
            ++count;
        }
        if (count > 1) {
            cur = map.Merge(merge_first, count);
            ++cur;
        }
    }
}

}  // namespace syncval
