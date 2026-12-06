// Fast C++17 row-site placement legalizer for DualSize (ISPD 2026 ASAP7).
// Preserves exact legality guarantees: no cell overlaps, no fixed/hard-blockage overlaps,
// strict SOFT-blockage exclusion for logic / HB* / newly inserted buffers, exact site-grid
// alignment, Pass 1 in-place claim, Pass 2 minimum-Manhattan-distance placement with O(log K)
// outward segment search, and row-compaction fallback for wide cells.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

struct Seg {
    int64_t a;
    int64_t b;
};

struct PlacedCell {
    int32_t idx;
    int64_t x;
    int64_t w;
    int8_t is_rep;
};

static inline int64_t snap_x(int64_t x, int64_t ox, int64_t sw) {
    double q = static_cast<double>(x - ox) / static_cast<double>(sw);
    return ox + static_cast<int64_t>(std::llround(q)) * sw;
}

static inline int64_t align_up(int64_t a, int64_t ox, int64_t sw) {
    int64_t rem = (a - ox) % sw;
    if (rem < 0) rem += sw;
    return rem == 0 ? a : (a + (sw - rem));
}

static inline int64_t align_down(int64_t b_minus_w, int64_t ox, int64_t sw) {
    int64_t rem = (b_minus_w - ox) % sw;
    if (rem < 0) rem += sw;
    return b_minus_w - rem;
}

static bool is_soft_blocked(const std::vector<Seg>& soft, int64_t x, int64_t w) {
    const int64_t x2 = x + w;
    for (const auto& s : soft) {
        if (s.a >= x2) break;
        if (s.b > x) return true;
    }
    return false;
}

static bool try_claim_exact(std::vector<Seg>& segs, int64_t x, int64_t w) {
    if (segs.empty()) return false;
    // Find first segment with a > x; candidate is immediately before it.
    auto it = std::upper_bound(
        segs.begin(), segs.end(), x,
        [](int64_t val, const Seg& s) { return val < s.a; });
    if (it == segs.begin()) return false;
    --it;
    if (it->a <= x && x + w <= it->b) {
        const int64_t a = it->a;
        const int64_t b = it->b;
        const bool has_left = (x > a);
        const bool has_right = (x + w < b);
        if (has_left && has_right) {
            it->b = x;
            segs.insert(it + 1, Seg{x + w, b});
        } else if (has_left) {
            it->b = x;
        } else if (has_right) {
            it->a = x + w;
        } else {
            segs.erase(it);
        }
        return true;
    }
    return false;
}

static inline void eval_subinterval(
    int64_t a,
    int64_t b,
    int64_t ox,
    int64_t sw,
    int64_t w,
    int64_t tx,
    int64_t& best_c,
    int64_t& best_x) {
    if (b - a < w) return;
    int64_t cx = snap_x(tx, ox, sw);
    if (cx < a) {
        cx = align_up(a, ox, sw);
    } else if (cx + w > b) {
        cx = align_down(b - w, ox, sw);
    }
    if (cx < a || cx + w > b) return;
    int64_t cost = std::llabs(cx - tx);
    if (cost < best_c) {
        best_c = cost;
        best_x = cx;
    }
}

static inline void eval_seg_with_soft(
    const Seg& seg,
    const std::vector<Seg>& soft,
    int64_t ox,
    int64_t sw,
    int64_t w,
    bool is_rep,
    int64_t tx,
    int64_t& best_c,
    int64_t& best_x) {
    if (seg.b - seg.a < w) return;
    if (is_rep || soft.empty()) {
        eval_subinterval(seg.a, seg.b, ox, sw, w, tx, best_c, best_x);
        return;
    }
    // Subtract sorted soft intervals overlapping [seg.a, seg.b) without heap allocs
    int64_t cur = seg.a;
    for (const auto& sf : soft) {
        if (sf.b <= cur) continue;
        if (sf.a >= seg.b) break;
        if (sf.a > cur) {
            int64_t a_al = align_up(cur, ox, sw);
            int64_t b_al = align_down(sf.a, ox, sw);
            if (b_al - a_al >= w) {
                eval_subinterval(a_al, b_al, ox, sw, w, tx, best_c, best_x);
            }
        }
        if (sf.b > cur) cur = sf.b;
        if (cur >= seg.b) break;
    }
    if (cur < seg.b) {
        int64_t a_al = align_up(cur, ox, sw);
        int64_t b_al = align_down(seg.b, ox, sw);
        if (b_al - a_al >= w) {
            eval_subinterval(a_al, b_al, ox, sw, w, tx, best_c, best_x);
        }
    }
}

// Exact O(log K + visited) outward segment search for minimum |cx - tx| strictly < max_allowed_cost.
static bool best_x_in_row(
    const std::vector<Seg>& segs,
    const std::vector<Seg>& soft,
    int64_t ox,
    int64_t sw,
    int64_t w,
    bool is_rep,
    int64_t tx,
    int64_t max_allowed_cost,
    int64_t& out_cx,
    int64_t& out_cost) {
    const int n = static_cast<int>(segs.size());
    if (n == 0) return false;

    int64_t best_c = max_allowed_cost;
    int64_t best_x = 0;
    bool found = false;

    // First segment with seg.b > tx
    auto it = std::lower_bound(
        segs.begin(), segs.end(), tx,
        [](const Seg& s, int64_t val) { return s.b <= val; });
    int pos = static_cast<int>(it - segs.begin());

    int r = pos;
    int l = pos - 1;
    while (r < n || l >= 0) {
        int64_t dr = (r < n) ? (segs[r].a > tx ? (segs[r].a - tx) : 0)
                             : std::numeric_limits<int64_t>::max();
        int64_t dl = (l >= 0) ? (tx > (segs[l].b - w) ? (tx - (segs[l].b - w)) : 0)
                              : std::numeric_limits<int64_t>::max();
        if (dr >= best_c && dl >= best_c) break;

        if (dr <= dl) {
            int64_t prev_c = best_c;
            eval_seg_with_soft(segs[r], soft, ox, sw, w, is_rep, tx, best_c, best_x);
            if (best_c < prev_c) found = true;
            ++r;
        } else {
            int64_t prev_c = best_c;
            eval_seg_with_soft(segs[l], soft, ox, sw, w, is_rep, tx, best_c, best_x);
            if (best_c < prev_c) found = true;
            --l;
        }
    }

    if (found) {
        out_cx = best_x;
        out_cost = best_c;
        return true;
    }
    return false;
}

static bool leftmost_x_in_row(
    const std::vector<Seg>& segs,
    const std::vector<Seg>& soft,
    int64_t ox,
    int64_t sw,
    int64_t w,
    bool is_rep,
    int64_t& out_cx) {
    for (const auto& seg : segs) {
        if (seg.b - seg.a < w) continue;
        if (is_rep || soft.empty()) {
            int64_t cx = align_up(seg.a, ox, sw);
            if (cx + w <= seg.b) {
                out_cx = cx;
                return true;
            }
        } else {
            int64_t cur = seg.a;
            for (const auto& sf : soft) {
                if (sf.b <= cur) continue;
                if (sf.a >= seg.b) break;
                if (sf.a > cur) {
                    int64_t a_al = align_up(cur, ox, sw);
                    int64_t b_al = align_down(sf.a, ox, sw);
                    if (b_al - a_al >= w) {
                        out_cx = a_al;
                        return true;
                    }
                }
                if (sf.b > cur) cur = sf.b;
                if (cur >= seg.b) break;
            }
            if (cur < seg.b) {
                int64_t a_al = align_up(cur, ox, sw);
                int64_t b_al = align_down(seg.b, ox, sw);
                if (b_al - a_al >= w) {
                    out_cx = a_al;
                    return true;
                }
            }
        }
    }
    return false;
}

}  // namespace

extern "C" int legalize_c(
    int32_t num_rows,
    const int64_t* row_y,
    const int64_t* row_orig_x,
    int64_t site_w,
    const int32_t* free_offsets,
    const int64_t* free_a,
    const int64_t* free_b,
    const int32_t* soft_offsets,
    const int64_t* soft_a,
    const int64_t* soft_b,
    int32_t num_cells,
    const int64_t* cell_w,
    const int64_t* cell_tx,
    const int64_t* cell_ty,
    const int8_t* cell_is_rep,
    const int8_t* cell_is_new,
    int64_t* out_x,
    int32_t* out_row_idx) {
    if (num_rows <= 0 || site_w <= 0) return -1;

    std::vector<std::vector<Seg>> segs(num_rows);
    std::vector<std::vector<Seg>> base_segs(num_rows);
    std::vector<std::vector<Seg>> soft_segs(num_rows);
    std::vector<std::vector<PlacedCell>> row_placed(num_rows);

    for (int32_t r = 0; r < num_rows; ++r) {
        int32_t f0 = free_offsets[r], f1 = free_offsets[r + 1];
        segs[r].reserve(static_cast<size_t>(f1 - f0) + 16);
        for (int32_t j = f0; j < f1; ++j) {
            if (free_b[j] > free_a[j]) segs[r].push_back(Seg{free_a[j], free_b[j]});
        }
        base_segs[r] = segs[r];

        int32_t s0 = soft_offsets[r], s1 = soft_offsets[r + 1];
        soft_segs[r].reserve(static_cast<size_t>(s1 - s0));
        for (int32_t j = s0; j < s1; ++j) {
            if (soft_b[j] > soft_a[j]) soft_segs[r].push_back(Seg{soft_a[j], soft_b[j]});
        }
        std::sort(soft_segs[r].begin(), soft_segs[r].end(),
                  [](const Seg& u, const Seg& v) { return u.a < v.a; });
    }

    // Pass 1: claim exact positions for already-legal non-new cells
    std::vector<int32_t> to_place;
    to_place.reserve(static_cast<size_t>(num_cells) / 4 + 16);

    for (int32_t i = 0; i < num_cells; ++i) {
        if (cell_is_new[i]) {
            to_place.push_back(i);
            continue;
        }
        const int64_t ty = cell_ty[i];
        const int64_t* it = std::lower_bound(row_y, row_y + num_rows, ty);
        if (it == row_y + num_rows || *it != ty) {
            to_place.push_back(i);
            continue;
        }
        const int32_t r = static_cast<int32_t>(it - row_y);
        const int64_t w = cell_w[i];
        const int64_t sx = snap_x(cell_tx[i], row_orig_x[r], site_w);
        if (!cell_is_rep[i] && is_soft_blocked(soft_segs[r], sx, w)) {
            to_place.push_back(i);
            continue;
        }
        if (try_claim_exact(segs[r], sx, w)) {
            out_x[i] = sx;
            out_row_idx[i] = r;
            row_placed[r].push_back(PlacedCell{i, sx, w, cell_is_rep[i]});
        } else {
            to_place.push_back(i);
        }
    }

    // Pass 2: logic cells first (cannot enter soft blockages), widest first
    std::stable_sort(to_place.begin(), to_place.end(), [&](int32_t a, int32_t b) {
        int ra = cell_is_rep[a] ? 1 : 0;
        int rb = cell_is_rep[b] ? 1 : 0;
        if (ra != rb) return ra < rb;
        return cell_w[a] > cell_w[b];
    });

    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;

    for (int32_t i : to_place) {
        const int64_t w = cell_w[i];
        const int64_t tx = cell_tx[i];
        const int64_t ty = cell_ty[i];
        const bool is_rep = (cell_is_rep[i] != 0);

        int32_t yi0 = static_cast<int32_t>(std::lower_bound(row_y, row_y + num_rows, ty) - row_y);
        int64_t best_cost = INF;
        int32_t best_r = -1;
        int64_t best_cx = 0;

        for (int32_t delta = 0; delta < num_rows; ++delta) {
            int32_t cands[2];
            int nc = 0;
            if (yi0 + delta < num_rows) cands[nc++] = yi0 + delta;
            if (delta > 0 && yi0 - delta >= 0) cands[nc++] = yi0 - delta;
            if (nc == 0) break;

            int64_t min_dy = std::llabs(row_y[cands[0]] - ty);
            if (nc == 2) {
                int64_t dy2 = std::llabs(row_y[cands[1]] - ty);
                if (dy2 < min_dy) min_dy = dy2;
            }
            if (best_cost < INF && min_dy >= best_cost) break;

            for (int k = 0; k < nc; ++k) {
                int32_t r = cands[k];
                int64_t dy = std::llabs(row_y[r] - ty);
                if (best_cost < INF && dy >= best_cost) continue;

                int64_t cx = 0, dx_cost = 0;
                int64_t max_dx = (best_cost < INF) ? (best_cost - dy) : INF;
                if (best_x_in_row(segs[r], soft_segs[r], row_orig_x[r], site_w, w, is_rep, tx, max_dx, cx, dx_cost)) {
                    int64_t cost = dx_cost + dy;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_r = r;
                        best_cx = cx;
                    }
                }
            }
        }

        if (best_r >= 0) {
            if (!try_claim_exact(segs[best_r], best_cx, w)) return -2;
            out_x[i] = best_cx;
            out_row_idx[i] = best_r;
            row_placed[best_r].push_back(PlacedCell{i, best_cx, w, cell_is_rep[i]});
            continue;
        }

        // Fallback: compact a nearby row with enough total free space
        bool placed_compact = false;
        std::vector<Seg> t_segs;
        std::vector<std::pair<int32_t, int64_t>> new_coords;

        for (int32_t delta = 0; delta < num_rows && !placed_compact; ++delta) {
            int32_t cands[2];
            int nc = 0;
            if (yi0 + delta < num_rows) cands[nc++] = yi0 + delta;
            if (delta > 0 && yi0 - delta >= 0) cands[nc++] = yi0 - delta;
            if (nc == 0) break;

            for (int k = 0; k < nc && !placed_compact; ++k) {
                int32_t r = cands[k];
                int64_t avail_sum = 0;
                for (const auto& s : segs[r]) avail_sum += (s.b - s.a);
                if (avail_sum < w) continue;

                auto existing = row_placed[r];
                std::sort(existing.begin(), existing.end(), [](const PlacedCell& a, const PlacedCell& b) {
                    int ra = a.is_rep ? 1 : 0;
                    int rb = b.is_rep ? 1 : 0;
                    if (ra != rb) return ra < rb;
                    return a.x < b.x;
                });

                for (int tight_mode = 0; tight_mode <= 1 && !placed_compact; ++tight_mode) {
                    t_segs = base_segs[r];
                    int64_t cx_try = 0, dummy_c = 0;
                    bool ok_try = false;
                    if (tight_mode == 0) {
                        ok_try = best_x_in_row(t_segs, soft_segs[r], row_orig_x[r], site_w, w, is_rep, tx, INF, cx_try, dummy_c);
                    } else {
                        ok_try = leftmost_x_in_row(t_segs, soft_segs[r], row_orig_x[r], site_w, w, is_rep, cx_try);
                    }
                    if (!ok_try || !try_claim_exact(t_segs, cx_try, w)) continue;

                    new_coords.clear();
                    new_coords.reserve(existing.size());
                    bool ok_all = true;
                    for (const auto& ec : existing) {
                        int64_t ecx = 0;
                        bool ok_e = false;
                        if (tight_mode == 0) {
                            ok_e = best_x_in_row(t_segs, soft_segs[r], row_orig_x[r], site_w, ec.w, ec.is_rep != 0, ec.x, INF, ecx, dummy_c);
                        } else {
                            ok_e = leftmost_x_in_row(t_segs, soft_segs[r], row_orig_x[r], site_w, ec.w, ec.is_rep != 0, ecx);
                        }
                        if (!ok_e || !try_claim_exact(t_segs, ecx, ec.w)) {
                            ok_all = false;
                            break;
                        }
                        new_coords.emplace_back(ec.idx, ecx);
                    }
                    if (ok_all) {
                        segs[r] = std::move(t_segs);
                        out_x[i] = cx_try;
                        out_row_idx[i] = r;
                        row_placed[r].clear();
                        row_placed[r].reserve(existing.size() + 1);
                        for (size_t u = 0; u < existing.size(); ++u) {
                            int32_t eidx = new_coords[u].first;
                            int64_t ex = new_coords[u].second;
                            out_x[eidx] = ex;
                            row_placed[r].push_back(PlacedCell{eidx, ex, existing[u].w, existing[u].is_rep});
                        }
                        row_placed[r].push_back(PlacedCell{i, cx_try, w, cell_is_rep[i]});
                        placed_compact = true;
                    }
                }
            }
        }
        if (!placed_compact) return i + 1;
    }

    return 0;
}
