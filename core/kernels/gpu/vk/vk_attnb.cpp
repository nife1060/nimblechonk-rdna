// vk_attnb.cpp — Vulkan 1.4 RDNA 3/4 implementation of attnb.h (Batched Prefill Attention).
// Uses attn_append_rows for cache parity, tiled attnb_score (32 queries x 64 keys in LDS, 32x IK reuse),
// attn_select exact radix top-k, and attn_flash split-K softmax attention.
#include "attnb.h"
#include "vk_attn_internal.h"

#include "spv/attnb_score.spv.h"

#include <algorithm>
#include <chrono>
#include <mutex>

namespace nc::gpu {

namespace {

struct AttbState {
    vk::VkPipeline score_tiled = vk::VK_NULL_H;

    dptr scores_d = 0; size_t scores_cap = 0;
    dptr sel_d    = 0; size_t sel_cap    = 0;
    dptr part_d   = 0; size_t part_cap   = 0;

    AttbProfile* prof = nullptr;
    dptr dbg_sel = 0;
    dptr dbg_scores = 0;
    int  dbg_scores_stride = 0;

    void ensure_pipe() {
        if (!score_tiled) {
            score_tiled = vk::rt().create_pipeline(spv_attnb_score, sizeof(spv_attnb_score), 64);
        }
    }

    void ensure_scratch(size_t sc_bytes, size_t sl_bytes, size_t pt_bytes) {
        if (sc_bytes > scores_cap) {
            if (scores_d) release(scores_d);
            scores_cap = sc_bytes;
            scores_d = alloc(scores_cap);
        }
        if (sl_bytes > sel_cap) {
            if (sel_d) release(sel_d);
            sel_cap = sl_bytes;
            sel_d = alloc(sel_cap);
        }
        if (pt_bytes > part_cap) {
            if (part_d) release(part_d);
            part_cap = pt_bytes;
            part_d = alloc(part_cap);
        }
    }

    void release_all() {
        sync();
        if (scores_d) { release(scores_d); scores_d = 0; scores_cap = 0; }
        if (sel_d)    { release(sel_d);    sel_d = 0;    sel_cap = 0; }
        if (part_d)   { release(part_d);   part_d = 0;   part_cap = 0; }
    }
};

static AttbState g_ab;

struct PushAttbScore {
    u64 iq_addr;
    u64 ikw_addr;
    u64 ik_addr;
    u64 scores_addr;
    u32 nq;
    u32 id;
    u32 ih;
    u32 pos0;
    u32 scores_stride;
    u32 ik8_stride;
    u32 fp8;
    u32 pad;
};

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

} // namespace

size_t attnb_score_budget(const AttCore* a, const AttbOpts& opts) {
    if (opts.score_bytes > 0) return opts.score_bytes;
    const size_t min_b = 32ull * 1024 * 1024;
    const size_t ctx_b = a ? (128ull * (size_t)a->max_ctx) : min_b;
    return std::max(min_b, ctx_b);
}

size_t attnb_scratch_bytes(const AttCore* a, const AttbOpts& opts) {
    if (!a) return 0;
    const size_t sc = attnb_score_budget(a, opts);
    const int pr = std::max(1, opts.part_rows);
    const int mpr = std::max(1, opts.max_pass_rows);
    const size_t sl = (size_t)mpr * (size_t)a->dims.idx_topk * sizeof(u32);
    const size_t pt = (size_t)pr * (size_t)a->dims.heads * (size_t)kAttnMaxSplits *
                      (size_t)(2 + a->dims.head_dim) * sizeof(f32);
    return sc + sl + pt;
}

void attnb_load(AttCore*) { g_ab.ensure_pipe(); }
void attnb_release_scratch() { g_ab.release_all(); }
void attnb_set_profile(AttbProfile* p) { g_ab.prof = p; }
void attnb_dbg_capture_sel(dptr dst) { g_ab.dbg_sel = dst; }
void attnb_dbg_capture_scores(dptr dst, int stride) { g_ab.dbg_scores = dst; g_ab.dbg_scores_stride = stride; }

void attn_prefill(AttCore* a, dptr qkv, dptr ikw, dptr iq, dptr o, int M, int pos0, const AttbOpts& opts) {
    NC_CHECK(a && M >= 1 && pos0 >= 0 && pos0 <= a->len && pos0 + M <= a->max_ctx,
             "attn_prefill: bad args pos0=%d M=%d len=%d max_ctx=%d", pos0, M, a ? a->len : 0, a ? a->max_ctx : 0);
    g_ab.ensure_pipe();

    const AttCore* mem = a->lent ? a->lent : a;
    const auto& d = a->dims;
    const int pr  = std::max(1, opts.part_rows);
    const int mpr = std::max(1, opts.max_pass_rows);
    const size_t budget = attnb_score_budget(a, opts);

    const size_t qkv_row_bytes = (size_t)d.qkv_cols() * sizeof(f32);
    const size_t ikw_row_bytes = (size_t)d.ikw_cols() * sizeof(f32);
    const size_t iq_row_bytes  = (size_t)d.iq_cols()  * sizeof(f32);
    const size_t o_row_bytes   = (size_t)d.out_cols() * sizeof(f32);

    const size_t pt_bytes = (size_t)pr * (size_t)d.heads * (size_t)kAttnMaxSplits * (size_t)(2 + d.head_dim) * sizeof(f32);
    const size_t sl_bytes = (size_t)mpr * (size_t)d.idx_topk * sizeof(u32);

    const int dense_end = std::max(0, std::min(M, d.idx_topk - pos0));
    const bool any_sparse = (dense_end < M);
    g_ab.ensure_scratch(any_sparse ? budget : 0, any_sparse ? sl_bytes : 0, pt_bytes);

    auto prof_step = [&](int idx, double& t0) {
        if (g_ab.prof) {
            sync();
            double t1 = now_ms();
            g_ab.prof->ms[idx] += (t1 - t0);
            t0 = t1;
        }
    };
    double t0 = g_ab.prof ? (sync(), now_ms()) : 0.0;
    if (g_ab.prof) g_ab.prof->calls++;

    // 1. Append all M rows to K/V/IK caches
    attn_append_rows(a, qkv, ikw, M, pos0);
    if (g_ab.prof) g_ab.prof->launches++;
    prof_step(0, t0);

    // 2. Dense rows [0 .. dense_end)
    for (int r = 0; r < dense_end; r += pr) {
        const int nr = std::min(pr, dense_end - r);
        vk_attn_dispatch_flash(a,
                               qkv + (u64)r * qkv_row_bytes,
                               0,
                               g_ab.part_d,
                               o + (u64)r * o_row_bytes,
                               nr, pos0 + r, kAttnMaxSplits);
        if (g_ab.prof) g_ab.prof->launches += 2;
    }
    if (dense_end > 0) prof_step(3, t0);

    // 3. Sparse rows [dense_end .. M) in passes respecting score_budget
    if (any_sparse) {
        NC_CHECK(iq != 0, "attn_prefill: sparse rows require iq != 0");
        int r = dense_end;
        while (r < M) {
            const int L_here = pos0 + r + 1;
            const int max_by_budget = std::max(1, (int)(budget / ((size_t)(pos0 + M) * sizeof(f32))));
            int nq = std::min({M - r, mpr, max_by_budget});
            // Re-check exact budget with actual L_pass = pos0 + r + nq
            const int L_pass = pos0 + r + nq;
            if ((size_t)nq * (size_t)L_pass * sizeof(f32) > budget) {
                nq = std::max(1, (int)(budget / ((size_t)L_pass * sizeof(f32))));
            }
            const int stride = pos0 + r + nq;
            if (g_ab.prof) g_ab.prof->passes++;

            // 3a. Tiled indexer scores [nq][stride]
            PushAttbScore psc{};
            psc.iq_addr       = iq  + (u64)r * iq_row_bytes;
            psc.ikw_addr      = ikw + (u64)r * ikw_row_bytes;
            psc.ik_addr       = a->opts.fp8 ? mem->IK8 : mem->IK;
            psc.scores_addr   = g_ab.scores_d;
            psc.nq            = (u32)nq;
            psc.id            = (u32)d.idx_dim;
            psc.ih            = (u32)d.idx_heads;
            psc.pos0          = (u32)(pos0 + r);
            psc.scores_stride = (u32)stride;
            psc.ik8_stride    = (u32)mem->ik8_stride;
            psc.fp8           = a->opts.fp8 ? 1u : 0u;
            const u32 gx = ((u32)stride + 63u) / 64u;
            const u32 gy = ((u32)nq + 31u) / 32u;
            vk::dispatch(g_ab.score_tiled, gx, gy, 1, psc);
            if (g_ab.prof) g_ab.prof->launches++;
            prof_step(1, t0);

            if (g_ab.dbg_scores != 0) {
                for (int i = 0; i < nq; ++i) {
                    const int L_row = pos0 + r + i + 1;
                    copy(g_ab.dbg_scores + (u64)(r + i) * (u64)g_ab.dbg_scores_stride * sizeof(f32),
                         g_ab.scores_d + (u64)i * (u64)stride * sizeof(f32),
                         (size_t)L_row * sizeof(f32));
                }
            }

            // 3b. Exact radix top-k selection [nq][idx_topk]
            vk_attn_dispatch_select(g_ab.scores_d, g_ab.sel_d, nq, pos0 + r, stride, d.idx_topk);
            if (g_ab.prof) g_ab.prof->launches++;
            prof_step(2, t0);

            if (g_ab.dbg_sel != 0) {
                copy(g_ab.dbg_sel + (u64)r * (u64)d.idx_topk * sizeof(u32),
                     g_ab.sel_d,
                     (size_t)nq * (size_t)d.idx_topk * sizeof(u32));
            }

            // 3c. FlashAttention over selected keys in chunks of part_rows
            for (int c = 0; c < nq; c += pr) {
                const int nr = std::min(pr, nq - c);
                vk_attn_dispatch_flash(a,
                                       qkv + (u64)(r + c) * qkv_row_bytes,
                                       g_ab.sel_d + (u64)c * (u64)d.idx_topk * sizeof(u32),
                                       g_ab.part_d,
                                       o + (u64)(r + c) * o_row_bytes,
                                       nr, pos0 + r + c, kAttnMaxSplits);
                if (g_ab.prof) g_ab.prof->launches += 2;
            }
            prof_step(3, t0);

            (void)L_here;
            r += nq;
        }
    }
}

} // namespace nc::gpu
