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

#include <atomic>

namespace syncval {

thread_local AccessMap::TlbEntry AccessMap::tl_tlb_[AccessMap::kTlbSize];

namespace {

uint64_t NextMapVersion() noexcept {
    // 40-bit global epoch (~1.1 trillion reservations) x 24-bit thread-local counter (16.7M bumps/atomic).
    thread_local uint64_t tl_ver = 0;
    if ((tl_ver & ((1ULL << 24) - 1)) == 0) {
        static std::atomic<uint64_t> g_epoch{1};
        tl_ver = g_epoch.fetch_add(1, std::memory_order_relaxed) << 24;
    }
    return ++tl_ver;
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

AccessMap::InternalNode* AccessMap::AllocInternal() {
    auto* in = new InternalNode();
    in->parent = nullptr;
    in->count = 0;
    in->is_leaf = 0;
    in->pad = 0;
    in->free_mask = 0;
    std::fill_n(in->max_end, kInternalCap, kMaxAddress);
    return in;
}

AccessMap::LeafNode* AccessMap::AllocLeaf() {
    auto* leaf = new LeafNode();
    leaf->parent = nullptr;
    leaf->count = 0;
    leaf->is_leaf = 1;
    leaf->pad = 0;
    leaf->free_mask = LeafNode::kFullMask;
    leaf->prev = nullptr;
    leaf->next = nullptr;
    std::fill_n(leaf->ends, kLeafCap, kMaxAddress);
    return leaf;
}

ResourceAddress AccessMap::NodeMaxEnd(const Node* node) noexcept {
    assert(node && node->count > 0);
    if (node->is_leaf) {
        return static_cast<const LeafNode*>(node)->ends[node->count - 1];
    }
    return static_cast<const InternalNode*>(node)->max_end[node->count - 1];
}

uint16_t AccessMap::FindChildIndex(const InternalNode* parent, const Node* child) noexcept {
    for (uint16_t i = 0; i < parent->count; ++i) {
        if (parent->children[i] == child) {
            return i;
        }
    }
    assert(false && "Child not found in parent");
    return 0;
}

void AccessMap::DestroyEntryRange(LeafNode* leaf, uint16_t from, uint16_t to) noexcept {
    for (uint16_t i = from; i < to; ++i) {
        const uint8_t s = leaf->slot[i];
        leaf->SlotPtr(s)->~AccessEntry();
        leaf->FreeSlot(s);
    }
}

void AccessMap::ShiftLeft(LeafNode* leaf, uint16_t dst, uint16_t src, uint16_t count) noexcept {
    if (count == 0) {
        return;
    }
    std::memmove(leaf->ends + dst, leaf->ends + src, count * sizeof(ResourceAddress));
    std::memmove(leaf->begins + dst, leaf->begins + src, count * sizeof(ResourceAddress));
    std::memmove(leaf->slot + dst, leaf->slot + src, count * sizeof(uint8_t));
}

void AccessMap::ShiftRightByOne(LeafNode* leaf, uint16_t from, uint16_t count) noexcept {
    if (count == 0) {
        return;
    }
    std::memmove(leaf->ends + from + 1, leaf->ends + from, count * sizeof(ResourceAddress));
    std::memmove(leaf->begins + from + 1, leaf->begins + from, count * sizeof(ResourceAddress));
    std::memmove(leaf->slot + from + 1, leaf->slot + from, count * sizeof(uint8_t));
}

void AccessMap::DestroySubtree(Node* node) noexcept {
    if (node->is_leaf) {
        auto* leaf = static_cast<LeafNode*>(node);
        for (uint16_t i = 0; i < leaf->count; ++i) {
            leaf->SlotPtr(leaf->slot[i])->~AccessEntry();
        }
        delete leaf;
    } else {
        auto* in = static_cast<InternalNode*>(node);
        for (uint16_t i = 0; i < in->count; ++i) {
            DestroySubtree(in->children[i]);
        }
        delete in;
    }
}

AccessMap::Node* AccessMap::CloneSubtree(const Node* src, InternalNode* parent, LeafNode*& head, LeafNode*& prev) {
    if (src->is_leaf) {
        const auto* src_leaf = static_cast<const LeafNode*>(src);
        auto* dst = new LeafNode();
        const uint16_t cnt = src_leaf->count;
        dst->parent = parent;
        dst->count = cnt;
        dst->is_leaf = 1;
        dst->pad = 0;
        dst->prev = prev;
        dst->next = nullptr;
        if (prev) {
            prev->next = dst;
        } else {
            head = dst;
        }
        prev = dst;

        std::memcpy(dst->ends, src_leaf->ends, kLeafCap * sizeof(ResourceAddress));
        std::memcpy(dst->begins, src_leaf->begins, cnt * sizeof(ResourceAddress));

        dst->free_mask = LeafNode::FreeMaskAfterDense(cnt);
        for (uint16_t i = 0; i < cnt; ++i) {
            dst->slot[i] = static_cast<uint8_t>(i);
            ::new (dst->RawSlot(static_cast<uint8_t>(i))) AccessEntry(src_leaf->EntryAt(i));
        }
        return dst;
    }

    const auto* src_in = static_cast<const InternalNode*>(src);
    auto* dst = new InternalNode();
    dst->parent = parent;
    dst->count = src_in->count;
    dst->is_leaf = 0;
    dst->pad = 0;
    dst->free_mask = 0;
    std::memcpy(dst->max_end, src_in->max_end, kInternalCap * sizeof(ResourceAddress));
    for (uint16_t i = 0; i < src_in->count; ++i) {
        dst->children[i] = CloneSubtree(src_in->children[i], dst, head, prev);
    }
    return dst;
}

void AccessMap::BumpVersion() noexcept { version_ = NextMapVersion(); }

void AccessMap::Clear() noexcept {
    if (!root_) {
        return;
    }
    DestroySubtree(root_);
    root_ = nullptr;
    head_ = nullptr;
    tail_ = nullptr;
    size_ = 0;
    BumpVersion();
}

void AccessMap::Assign(const AccessMap& other) {
    if (this == &other) {
        return;
    }
    Clear();
    if (!other.root_) {
        return;
    }
    LeafNode* prev = nullptr;
    root_ = CloneSubtree(other.root_, nullptr, head_, prev);
    tail_ = prev;
    size_ = other.size_;
    BumpVersion();
}

void AccessMap::UpdateMaxEnd(Node* node) noexcept {
    const ResourceAddress new_max = NodeMaxEnd(node);
    InternalNode* parent = node->parent;
    while (parent) {
        const uint16_t idx = FindChildIndex(parent, node);
        if (parent->max_end[idx] == new_max) {
            break;
        }
        parent->max_end[idx] = new_max;
        if (idx != parent->count - 1) {
            break;
        }
        node = parent;
        parent = parent->parent;
    }
}

void AccessMap::LinkLeafAfter(LeafNode* left, LeafNode* right) noexcept {
    right->prev = left;
    right->next = left->next;
    if (left->next) {
        left->next->prev = right;
    } else {
        tail_ = right;
    }
    left->next = right;
}

void AccessMap::UnlinkLeaf(LeafNode* leaf) noexcept {
    if (leaf->prev) {
        leaf->prev->next = leaf->next;
    } else {
        head_ = leaf->next;
    }
    if (leaf->next) {
        leaf->next->prev = leaf->prev;
    } else {
        tail_ = leaf->prev;
    }
}

void AccessMap::InsertChildAfter(Node* left, Node* right) {
    InternalNode* parent = left->parent;
    if (!parent) {
        InternalNode* new_root = AllocInternal();
        new_root->count = 2;
        new_root->max_end[0] = NodeMaxEnd(left);
        new_root->max_end[1] = NodeMaxEnd(right);
        new_root->children[0] = left;
        new_root->children[1] = right;
        left->parent = new_root;
        right->parent = new_root;
        root_ = new_root;
        return;
    }

    const uint16_t left_idx = FindChildIndex(parent, left);
    parent->max_end[left_idx] = NodeMaxEnd(left);
    uint16_t ins_idx = static_cast<uint16_t>(left_idx + 1);
    const ResourceAddress right_max = NodeMaxEnd(right);

    InternalNode* target = parent;
    InternalNode* new_parent = nullptr;
    if (parent->count == kInternalCap) {
        // Right-biased split on tail append keeps internal nodes dense during monotonic builds
        const uint16_t split_at = (ins_idx == kInternalCap) ? static_cast<uint16_t>(kInternalCap - 1) : (kInternalCap / 2);
        const uint16_t move_cnt = static_cast<uint16_t>(parent->count - split_at);
        new_parent = AllocInternal();
        std::memcpy(new_parent->max_end, parent->max_end + split_at, move_cnt * sizeof(ResourceAddress));
        std::memcpy(new_parent->children, parent->children + split_at, move_cnt * sizeof(Node*));
        for (uint16_t i = 0; i < move_cnt; ++i) {
            new_parent->children[i]->parent = new_parent;
        }
        std::fill_n(parent->max_end + split_at, move_cnt, kMaxAddress);
        parent->count = split_at;
        new_parent->count = move_cnt;
        if (ins_idx > split_at) {
            target = new_parent;
            ins_idx = static_cast<uint16_t>(ins_idx - split_at);
        }
    }

    const uint16_t tail = static_cast<uint16_t>(target->count - ins_idx);
    if (tail > 0) {
        std::memmove(target->max_end + ins_idx + 1, target->max_end + ins_idx, tail * sizeof(ResourceAddress));
        std::memmove(target->children + ins_idx + 1, target->children + ins_idx, tail * sizeof(Node*));
    }
    target->max_end[ins_idx] = right_max;
    target->children[ins_idx] = right;
    right->parent = target;
    ++target->count;

    if (new_parent) {
        InsertChildAfter(parent, new_parent);
    } else if (ins_idx == parent->count - 1) {
        UpdateMaxEnd(parent);
    }
}

void AccessMap::RemoveChild(Node* child) noexcept {
    InternalNode* parent = child->parent;
    const uint16_t idx = parent ? FindChildIndex(parent, child) : 0;
    if (child->is_leaf) {
        delete static_cast<LeafNode*>(child);
    } else {
        delete static_cast<InternalNode*>(child);
    }
    if (!parent) {
        root_ = nullptr;
        return;
    }

    const bool was_last = (idx == parent->count - 1);
    const uint16_t tail = static_cast<uint16_t>(parent->count - idx - 1);
    if (tail > 0) {
        std::memmove(parent->max_end + idx, parent->max_end + idx + 1, tail * sizeof(ResourceAddress));
        std::memmove(parent->children + idx, parent->children + idx + 1, tail * sizeof(Node*));
    }
    --parent->count;
    parent->max_end[parent->count] = kMaxAddress;

    if (parent->count == 0) {
        RemoveChild(parent);
    } else if (parent == root_ && parent->count == 1) {
        Node* sole = parent->children[0];
        sole->parent = nullptr;
        root_ = sole;
        delete parent;
    } else if (was_last) {
        UpdateMaxEnd(parent);
    }
}

AccessMap::LeafNode* AccessMap::SplitLeaf(LeafNode* leaf) {
    assert(leaf->count == kLeafCap);
    constexpr uint16_t kMid = kLeafCap / 2;
    constexpr uint16_t kMove = kLeafCap - kMid;

    LeafNode* right = AllocLeaf();
    std::memcpy(right->ends, leaf->ends + kMid, kMove * sizeof(ResourceAddress));
    std::memcpy(right->begins, leaf->begins + kMid, kMove * sizeof(ResourceAddress));
    std::fill_n(leaf->ends + kMid, kMove, kMaxAddress);

    for (uint16_t i = 0; i < kMove; ++i) {
        const uint8_t s = leaf->slot[kMid + i];
        AccessEntry* src = leaf->SlotPtr(s);
        ::new (right->RawSlot(static_cast<uint8_t>(i))) AccessEntry(std::move(*src));
        src->~AccessEntry();
        leaf->FreeSlot(s);
        right->slot[i] = static_cast<uint8_t>(i);
    }
    right->free_mask = LeafNode::FreeMaskAfterDense(kMove);
    leaf->count = kMid;
    right->count = kMove;

    LinkLeafAfter(leaf, right);
    InsertChildAfter(leaf, right);
    BumpVersion();
    return right;
}

void AccessMap::TryCoalesceWithNext(LeafNode* leaf) noexcept {
    LeafNode* right = leaf->next;
    if (!right || leaf->count + right->count > kLeafCoalesceLimit) {
        return;
    }
    const uint16_t off = leaf->count;
    const uint16_t rcnt = right->count;
    std::memcpy(leaf->ends + off, right->ends, rcnt * sizeof(ResourceAddress));
    std::memcpy(leaf->begins + off, right->begins, rcnt * sizeof(ResourceAddress));

    for (uint16_t i = 0; i < rcnt; ++i) {
        const uint8_t dst_s = leaf->AllocSlot();
        AccessEntry* src = right->SlotPtr(right->slot[i]);
        ::new (leaf->RawSlot(dst_s)) AccessEntry(std::move(*src));
        src->~AccessEntry();
        leaf->slot[off + i] = dst_s;
    }
    leaf->count = static_cast<uint16_t>(off + rcnt);
    UpdateMaxEnd(leaf);
    UnlinkLeaf(right);
    RemoveChild(right);
    BumpVersion();
}

template <typename ConstructFn>
AccessMap::iterator AccessMap::InsertAt(iterator pos, const AccessRange& range, ConstructFn&& construct_entry) {
    assert(range.non_empty());
    assert(!pos.Valid() || range.end <= pos.Begin());

    if (!root_) {
        LeafNode* leaf = AllocLeaf();
        const uint8_t s = leaf->AllocSlot();
        leaf->ends[0] = range.end;
        leaf->begins[0] = range.begin;
        leaf->slot[0] = s;
        construct_entry(leaf->RawSlot(s));
        leaf->count = 1;
        root_ = leaf;
        head_ = leaf;
        tail_ = leaf;
        size_ = 1;
        BumpVersion();
        return iterator(leaf, 0);
    }

    // Append at end
    if (!pos.Valid()) {
        if (tail_->count < kLeafCap) {
            const uint16_t idx = tail_->count;
            const uint8_t s = tail_->AllocSlot();
            tail_->ends[idx] = range.end;
            tail_->begins[idx] = range.begin;
            tail_->slot[idx] = s;
            construct_entry(tail_->RawSlot(s));
            tail_->count = static_cast<uint16_t>(idx + 1);
            ++size_;
            UpdateMaxEnd(tail_);
            BumpVersion();
            return iterator(tail_, idx);
        }
        // Leave tail 100% full on monotonic appends
        LeafNode* old_tail = tail_;
        LeafNode* leaf = AllocLeaf();
        const uint8_t s = leaf->AllocSlot();
        leaf->ends[0] = range.end;
        leaf->begins[0] = range.begin;
        leaf->slot[0] = s;
        construct_entry(leaf->RawSlot(s));
        leaf->count = 1;
        LinkLeafAfter(old_tail, leaf);
        ++size_;
        InsertChildAfter(old_tail, leaf);
        BumpVersion();
        return iterator(leaf, 0);
    }

    LeafNode* leaf = pos.leaf_;
    uint16_t idx = pos.idx_;

    // Spill into previous leaf when inserting before index 0 to avoid shifting this leaf
    if (idx == 0 && leaf->prev && leaf->prev->count < kLeafCap) {
        LeafNode* prev = leaf->prev;
        const uint16_t pi = prev->count;
        const uint8_t s = prev->AllocSlot();
        prev->ends[pi] = range.end;
        prev->begins[pi] = range.begin;
        prev->slot[pi] = s;
        construct_entry(prev->RawSlot(s));
        prev->count = static_cast<uint16_t>(pi + 1);
        ++size_;
        UpdateMaxEnd(prev);
        BumpVersion();
        return iterator(prev, pi);
    }

    if (leaf->count == kLeafCap) {
        LeafNode* right = SplitLeaf(leaf);
        constexpr uint16_t kMid = kLeafCap / 2;
        if (idx >= kMid) {
            leaf = right;
            idx = static_cast<uint16_t>(idx - kMid);
        }
    }

    ShiftRightByOne(leaf, idx, static_cast<uint16_t>(leaf->count - idx));
    const uint8_t s = leaf->AllocSlot();
    leaf->ends[idx] = range.end;
    leaf->begins[idx] = range.begin;
    leaf->slot[idx] = s;
    construct_entry(leaf->RawSlot(s));
    ++leaf->count;
    ++size_;
    return iterator(leaf, idx);
}

AccessMap::iterator AccessMap::InsertBefore(iterator pos, const AccessRange& range, const AccessEntry& entry) {
    return InsertAt(pos, range, [&](void* dst) { ::new (dst) AccessEntry(entry); });
}

AccessMap::iterator AccessMap::InsertBefore(iterator pos, const AccessRange& range, const AccessState& access_state) {
    return InsertAt(pos, range, [&](void* dst) { ::new (dst) AccessEntry(access_state); });
}

AccessMap::iterator AccessMap::Erase(iterator pos) {
    assert(pos.Valid());
    LeafNode* leaf = pos.leaf_;
    const uint16_t idx = pos.idx_;
    const bool was_last = (idx == leaf->count - 1);

    DestroyEntryRange(leaf, idx, static_cast<uint16_t>(idx + 1));
    ShiftLeft(leaf, idx, static_cast<uint16_t>(idx + 1), static_cast<uint16_t>(leaf->count - idx - 1));
    --leaf->count;
    leaf->ends[leaf->count] = kMaxAddress;
    --size_;

    if (leaf->count == 0) {
        LeafNode* next = leaf->next;
        UnlinkLeaf(leaf);
        RemoveChild(leaf);
        BumpVersion();
        return iterator(next, 0);
    }

    if (was_last) {
        UpdateMaxEnd(leaf);
        BumpVersion();
    }
    if (leaf->count <= kLeafMergeThreshold) {
        TryCoalesceWithNext(leaf);
    }
    return (idx < leaf->count) ? iterator(leaf, idx) : iterator(leaf->next, 0);
}

AccessMap::iterator AccessMap::Merge(iterator first, size_t count) {
    assert(first.Valid() && count >= 2);
    const ResourceAddress merged_begin = first.Begin();

    LeafNode* leaf = first.leaf_;
    const uint16_t f = first.idx_;
    if (f + count <= leaf->count) {
        const uint16_t drop = static_cast<uint16_t>(count - 1);
        const uint16_t last = static_cast<uint16_t>(f + drop);
        DestroyEntryRange(leaf, f, last);
        leaf->begins[last] = merged_begin;
        ShiftLeft(leaf, f, last, static_cast<uint16_t>(leaf->count - last));
        leaf->count = static_cast<uint16_t>(leaf->count - drop);
        std::fill_n(leaf->ends + leaf->count, drop, kMaxAddress);
        size_ -= drop;
        if (leaf->count <= kLeafMergeThreshold) {
            TryCoalesceWithNext(leaf);
        }
        return iterator(leaf, f);
    }

    iterator cur = first;
    for (size_t i = 0; i < count - 1; ++i) {
        cur = Erase(cur);
    }
    assert(cur.Valid());
    cur.leaf_->begins[cur.idx_] = merged_begin;
    return cur;
}

AccessMap::iterator AccessMap::Split(iterator pos, ResourceAddress split_point) {
    assert(pos.Valid());
    LeafNode* leaf = pos.leaf_;
    uint16_t idx = pos.idx_;
    const ResourceAddress old_begin = leaf->begins[idx];
    const ResourceAddress old_end = leaf->ends[idx];
    if (split_point <= old_begin || split_point >= old_end) {
        return pos;
    }

    if (leaf->count == kLeafCap) {
        LeafNode* right = SplitLeaf(leaf);
        constexpr uint16_t kMid = kLeafCap / 2;
        if (idx >= kMid) {
            leaf = right;
            idx = static_cast<uint16_t>(idx - kMid);
        }
    }

    ShiftRightByOne(leaf, static_cast<uint16_t>(idx + 1), static_cast<uint16_t>(leaf->count - idx - 1));
    leaf->ends[idx] = split_point;
    leaf->begins[idx + 1] = split_point;
    leaf->ends[idx + 1] = old_end;

    const uint8_t upper_s = leaf->AllocSlot();
    leaf->slot[idx + 1] = upper_s;
    AccessEntry* lower = leaf->SlotPtr(leaf->slot[idx]);
    AccessEntry* upper = ::new (leaf->RawSlot(upper_s)) AccessEntry(*lower);
    ++leaf->count;
    ++size_;

    if (lower->strided_access) {
        lower->TryCollapseStridedAccess({old_begin, split_point});
        upper->TryCollapseStridedAccess({split_point, old_end});
    }
    return iterator(leaf, idx);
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
