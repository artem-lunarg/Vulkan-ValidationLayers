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

AccessEntry::AccessEntry(const AccessEntry& other) : access_state(other.access_state) {
    if (other.strided_access) {
        strided_access = std::make_unique<StridedAccess>(*other.strided_access);
    }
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

    // Make the regular entry strided, using its state inside and outside
    if (!strided_access) {
        strided_access = std::make_unique<StridedAccess>(other.strided_access->range, access_state, true);
    }

    // Inside access
    if (replace) {
        strided_access->access_state.Assign(other.GetInsideAccessState());
    } else {
        apply_global_barriers(&strided_access->access_state);
        strided_access->access_state.Resolve(other.GetInsideAccessState());
    }

    // Outside access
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

void AccessMap::InfillGaps(const AccessRange& range, const AccessState& access_state) {
    auto pos = LowerBound(range.begin);
    ResourceAddress begin = range.begin;
    while (begin < range.end) {
        if (pos == end() || begin < pos->first.begin) {
            const ResourceAddress gap_end = (pos == end()) ? range.end : std::min(range.end, pos->first.begin);
            Insert(pos, {begin, gap_end}, access_state);
            begin = gap_end;
        } else {
            const AccessRange part(begin, std::min(range.end, pos->first.end));
            if (pos->second.HasAbsentOutsideSpans()) {
                pos = syncval::Split(pos, *this, part);
                AccessEntry& entry = pos->second;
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
    while (pos != end() && pos->first.begin < range.end) {
        if (!pos->second.strided_access) {
            ++pos;
            continue;
        }
        pos = syncval::Split(pos, *this, range);
        const AccessRange bounds = pos->first;
        AccessEntry entry(std::move(pos->second));
        pos = Erase(pos);
        entry.VisitSpans(bounds, [&](const AccessRange& span, const AccessState* state) {
            if (state) {
                Insert(pos, span, *state);
            }
            return false;
        });
    }
}

AccessMap::iterator Split(AccessMap::iterator pos, AccessMap& map, const AccessRange& range) {
    assert(pos != map.end());
    const AccessRange map_range = pos->first;
    const AccessRange split_range = map_range & range;

    if (split_range.empty()) {
        return map.end();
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
    using It = AccessMap::iterator;

    It current = map.begin();
    const It map_end = map.end();

    // To be included in a merge range there must be no gap in the AccessRange space, and the mapped_type values must match
    auto can_merge = [](const It& last, const It& cur) {
        return cur->first.begin == last->first.end && cur->second.CanMerge(last->second);
    };

    while (current != map_end) {
        // Establish a trival merge range at the current location, advancing current. Merge range is inclusive of merge_last
        const It merge_first = current;
        It merge_last = current;
        ++current;

        // Expand the merge range as much as possible
        while (current != map_end && can_merge(merge_last, current)) {
            merge_last = current;
            ++current;
        }

        // Current isn't in the active merge range. If there is a non-trivial merge range, we resolve it here.
        if (merge_first != merge_last) {
            map.Merge(merge_first, current);
        }
    }
}

}  // namespace syncval
