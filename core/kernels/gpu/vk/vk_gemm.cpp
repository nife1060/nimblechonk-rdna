// vk_gemm.cpp — Vulkan 1.4 RDNA 3/4 implementation of gemm.h (Layer-major Prefill Dense GEMM & Batch Ops).
// Uses RDNA 3 VK_KHR_cooperative_matrix (16x16x16 FP16->FP32 WMMA, 64x64x32 tiles, 4 Wave32 subgroups)
// for compute-bound dense products, with exact FP32 SIMT tiled GEMM fallback for GEMM_MV / small-M,
// plus linear::rht for NVFP4 RHT-128 matrices and batched residual/rmsnorm/axpy/gather/scatter.
#include "gemm.h"
#include "vk_runtime.h"

#include "spv/gemm_wmma.spv.h"
#include "spv/gemm_f32_simt.spv.h"
#include "spv/batch_ops.spv.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace nc::gpu {

// Internal hooks from vk_small.cpp
void vk_internal_dispatch_resn(dptr S, dptr u, dptr u2, dptr e, int B, int H,
                               const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps, bool is_init);
void vk_internal_dispatch_addn(dptr a, dptr b, dptr gain, dptr z, dptr y, int B, int n, u32 mode, f32 eps_or_clamp);

GemmTune gemm_tune;

namespace {

struct GemmPipes {
    vk::VkPipeline wmma     = vk::VK_NULL_H;
    vk::VkPipeline f32_simt = vk::VK_NULL_H;
    vk::VkPipeline batch_op = vk::VK_NULL_H;

    // Temporary RHT-128 rotated input buffer for NVFP4 prefill GEMM
    dptr rht_buf = 0;
    size_t rht_cap = 0;

    std::atomic<long long> launches{0};

    void ensure() {
        auto& r = vk::rt();
        if (!f32_simt) f32_simt = r.create_pipeline(spv_gemm_f32_simt, sizeof(spv_gemm_f32_simt), 64);
        if (!batch_op) batch_op = r.create_pipeline(spv_batch_ops, sizeof(spv_batch_ops), 64);
        if (!wmma && r.has_coop_matrix()) {
            wmma = r.create_pipeline(spv_gemm_wmma, sizeof(spv_gemm_wmma), 32);
        }
    }

    dptr ensure_rht(size_t bytes) {
        if (bytes > rht_cap) {
            if (rht_buf) release(rht_buf);
            rht_cap = std::max<size_t>(bytes, 16ull * 1024 * 1024);
            rht_buf = alloc(rht_cap);
        }
        return rht_buf;
    }

    void release_rht() {
        if (rht_buf) {
            release(rht_buf);
            rht_buf = 0;
            rht_cap = 0;
        }
    }
};
static GemmPipes g_gp;

struct PushGemm {
    u64 w_addr;
    u64 s_addr;
    u64 x_addr;
    u64 y_addr;
    u32 M;
    u32 nr;
    u32 cols;
    u32 ldx;
    u32 ldy;
    u32 r0;
    u32 kind;
    u32 flags;
    f32 clamp_val;
    f32 w_scale;
    u32 pad0;
    u32 pad1;
};

struct PushBatch {
    u64 a_addr;
    u64 b_addr;
    u64 c_addr;
    u64 y_addr;
    u64 n_total;
    u32 ld_src;
    u32 ld_dst;
    u32 n;
    u32 mode;
};

static u32 mat_kind_code(MatKind k) {
    switch (k) {
        case MatKind::FP8:   return 0u;
        case MatKind::BF16:  return 1u;
        case MatKind::NVFP4: return 2u;
        default:
            die("vk_gemm: unsupported MatKind %d", (int)k);
            return 0u;
    }
}

static void dispatch_gemm_chunk(u32 kind_code, dptr w_addr, dptr s_addr, f32 w_scale,
                                int r0, int nr, int cols,
                                dptr X, int ldx, dptr Y, int ldy, int M,
                                unsigned flags, f32 clamp) {
    g_gp.ensure();

    // Chunk M so each launch stays under gemm_tune.max_launch_flop (keeps Windows display responsive, < 2s TDR)
    const double flop_per_row = 2.0 * (double)nr * (double)cols;
    int m_chunk = M;
    if (gemm_tune.max_launch_flop > 0.0 && flop_per_row > 0.0) {
        int lim = (int)(gemm_tune.max_launch_flop / flop_per_row);
        lim = std::max(128, (lim + 127) & ~127);
        m_chunk = std::min(M, lim);
    }

    const bool use_wmma = (g_gp.wmma != vk::VK_NULL_H) && ((flags & GEMM_MV) == 0u) && (M >= 8);

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        const int mc = std::min(m_chunk, M - m0);
        PushGemm pc{};
        pc.w_addr = w_addr;
        pc.s_addr = s_addr;
        pc.x_addr = X + (u64)m0 * (u64)ldx * sizeof(f32);
        pc.y_addr = Y + (u64)m0 * (u64)ldy * sizeof(f32);
        pc.M = (u32)mc;
        pc.nr = (u32)nr;
        pc.cols = (u32)cols;
        pc.ldx = (u32)ldx;
        pc.ldy = (u32)ldy;
        pc.r0 = (u32)r0;
        pc.kind = kind_code;
        pc.flags = flags & (GEMM_ACCUM | GEMM_ACT);
        pc.clamp_val = clamp;
        pc.w_scale = w_scale;

        if (use_wmma) {
            const u32 gx = ((u32)nr + 63u) / 64u;
            const u32 gy = ((u32)mc + 63u) / 64u;
            vk::dispatch(g_gp.wmma, gx, gy, 1, pc);
        } else {
            const u32 gx = ((u32)nr + 31u) / 32u;
            const u32 gy = ((u32)mc + 31u) / 32u;
            vk::dispatch(g_gp.f32_simt, gx, gy, 1, pc);
        }
        g_gp.launches.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace

void gemm_range(const Mat& W, int r0, int nr, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp) {
    NC_CHECK(M >= 1 && nr >= 0 && r0 >= 0 && r0 + nr <= W.rows && W.cols > 0 && (W.cols % 32) == 0,
             "gemm_range: invalid dims r0=%d nr=%d rows=%d cols=%d M=%d", r0, nr, W.rows, W.cols, M);
    if (nr == 0) return;
    NC_CHECK(ldx >= W.cols && ldy >= nr, "gemm_range: bad strides ldx=%d cols=%d ldy=%d nr=%d", ldx, W.cols, ldy, nr);
    NC_CHECK(!(flags & GEMM_ACT) || clamp > 0.0f, "gemm_range: GEMM_ACT requires clamp > 0");

    // Fast path for tiny decode batches (M <= 4, contiguous, full matrix, no accum): use Wave64 GEMV!
    if (M <= 4 && r0 == 0 && nr == W.rows && ldx == W.cols && ldy == W.rows &&
        !(flags & GEMM_ACCUM) && !mat_is_cols(W)) {
        mv(W, X, Y, M);
        if (flags & GEMM_ACT) act(Y, M * W.rows, clamp);
        g_gp.launches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    dptr x_use = X;
    int ldx_use = ldx;
    if (W.kind == MatKind::NVFP4) {
        const size_t need = (size_t)M * (size_t)W.cols * sizeof(f32);
        dptr rbuf = g_gp.ensure_rht(need);
        rht_rotate_batch(X, ldx, rbuf, M, W.cols, 128);
        x_use = rbuf;
        ldx_use = W.cols;
    }

    dispatch_gemm_chunk(mat_kind_code(W.kind), W.w, W.s, W.global_scale, r0, nr, W.cols,
                        x_use, ldx_use, Y, ldy, M, flags, clamp);
}

void gemm_ex(const Mat& W, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp) {
    gemm_range(W, 0, W.rows, X, ldx, Y, ldy, M, flags, clamp);
}

void gemm(const Mat& W, dptr X, dptr Y, int M) {
    gemm_range(W, 0, W.rows, X, W.cols, Y, W.rows, M, 0u, 0.0f);
}

void ffn_batch(const Mat& W1, const Mat& W2, dptr X, dptr tmp, dptr Y, int M, f32 clamp, unsigned order) {
    gemm_ex(W1, X, W1.cols, tmp, W1.rows, M, order | GEMM_ACT, clamp);
    gemm_ex(W2, tmp, W2.cols, Y, W2.rows, M, order, 0.0f);
}

size_t mat_f32_bytes(const Mat& W) {
    return (size_t)W.rows * (size_t)W.cols * sizeof(f32);
}

MatF32 mat_decode_f32(const Mat& W, dptr dst) {
    g_gp.ensure();
    PushGemm pc{};
    pc.w_addr = W.w;
    pc.s_addr = W.s;
    pc.y_addr = dst;
    pc.nr = (u32)W.rows;
    pc.cols = (u32)W.cols;
    pc.r0 = 0;
    pc.kind = mat_kind_code(W.kind);
    pc.flags = 256u; // DECODE_F32 mode
    pc.w_scale = W.global_scale;
    const u32 gx = ((u32)W.cols + 255u) / 256u;
    vk::dispatch(g_gp.f32_simt, gx, (u32)W.rows, 1, pc);
    return MatF32{W.rows, W.cols, dst};
}

void gemm_f32(const MatF32& W, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp) {
    NC_CHECK(M >= 1 && W.rows > 0 && W.cols > 0 && (W.cols % 32) == 0,
             "gemm_f32: invalid dims rows=%d cols=%d M=%d", W.rows, W.cols, M);
    dispatch_gemm_chunk(3u, W.w, 0, 1.0f, 0, W.rows, W.cols, X, ldx, Y, ldy, M, flags, clamp);
}

int gemm_mv_segment(const Mat& W, bool) { return W.cols / 32; }
void gemm_mv_scratch(dptr, size_t) {}
void gemm_mv_weights(dptr, size_t) {}
size_t gemm_mv_weights_bytes(const Mat&, bool) { return 0; }
void gemm_mv_forget() {}
void gemm_mv_forget_at(dptr) {}
void gemm_rht_release() { g_gp.release_rht(); }

MvParts gemm_mv_parts(dptr, int, int) { return MvParts::None; }
void gemm_mv_part(dptr, int, int, const Mat&, int) {}
void gemm_mv_parts_run(dptr, int, int, dptr, int, dptr, int, int) {
    die("gemm_mv_parts_run: not used when gemm_mv_parts returns None");
}

MvForm gemm_mv_form(const Mat& W) { return MvForm{(int)W.kind, W.cols}; }
void gemm_mv_load(MvForm, int, bool, bool) { g_gp.ensure(); }
void batch_load(int, int) { g_gp.ensure(); }
long long gemm_launch_count() { return g_gp.launches.load(std::memory_order_relaxed); }

GemmPlan gemm_plan(MatKind, bool, int rows, int, int M) {
    const int bm = 64, bn = 64, bk = 32;
    const int blocks = ((rows + bn - 1) / bn) * ((M + bm - 1) / bm);
    return GemmPlan{0, bk, bm, bn, 128, blocks, 4, 64};
}
GemmPlan gemm_plan(const Mat& W, int M) { return gemm_plan(W.kind, false, W.rows, W.cols, M); }
GemmPlan gemm_plan_mv(const Mat& W, int M) { return gemm_plan(W.kind, false, W.rows, W.cols, M); }

// ---- Element-wise batch operations (M tokens, no B<=8 limit) ----
void streams_init_batch(dptr S, dptr e, int M, int H) {
    NC_CHECK(M >= 1 && H >= 1, "streams_init_batch: M=%d H=%d", M, H);
    vk_internal_dispatch_resn(S, 0, 0, e, M, H, nullptr, nullptr, nullptr, 0, 0.0f, true);
}

void residual_batch(dptr S, int M, int H, dptr u, dptr u2, const f32* w, const f32* rho,
                    const Read* reads, int n_reads, f32 eps) {
    NC_CHECK(M >= 1 && H >= 1 && n_reads >= 0 && n_reads <= 4,
             "residual_batch: M=%d H=%d n_reads=%d", M, H, n_reads);
    vk_internal_dispatch_resn(S, u, u2, 0, M, H, w, rho, reads, n_reads, eps, false);
}

void rmsnorm_batch(dptr x, dptr gain, dptr y, int M, int n, f32 eps) {
    NC_CHECK(M >= 1 && n >= 1, "rmsnorm_batch: M=%d n=%d", M, n);
    vk_internal_dispatch_addn(x, 0, gain, 0, y, M, n, 0u, eps);
}

void axpy_batch(dptr a, dptr b, dptr y, size_t n) {
    if (n == 0) return;
    g_gp.ensure();
    PushBatch pc{};
    pc.a_addr = a;
    pc.b_addr = b;
    pc.y_addr = y;
    pc.n_total = (u64)n;
    pc.mode = 0u;
    const u64 blocks = (n + 255ull) / 256ull;
    NC_CHECK(blocks <= 0xFFFFFFFFull, "axpy_batch: n=%zu too large", n);
    vk::dispatch(g_gp.batch_op, (u32)blocks, 1, 1, pc);
}

void gather_rows(dptr src, int ld_src, dptr idx, int k, dptr dst, int ld_dst, int n) {
    if (k <= 0) return;
    g_gp.ensure();
    PushBatch pc{};
    pc.a_addr = src;
    pc.b_addr = idx;
    pc.y_addr = dst;
    pc.ld_src = (u32)ld_src;
    pc.ld_dst = (u32)ld_dst;
    pc.n = (u32)n;
    pc.mode = 1u;
    vk::dispatch(g_gp.batch_op, (u32)k, 1, 1, pc);
}

void scatter_rows(dptr src, int ld_src, dptr idx, dptr wts, int k, dptr dst, int ld_dst, int n, bool accumulate) {
    if (k <= 0) return;
    g_gp.ensure();
    PushBatch pc{};
    pc.a_addr = src;
    pc.b_addr = idx;
    pc.c_addr = wts;
    pc.y_addr = dst;
    pc.ld_src = (u32)ld_src;
    pc.ld_dst = (u32)ld_dst;
    pc.n = (u32)n;
    pc.mode = accumulate ? 3u : 2u;
    vk::dispatch(g_gp.batch_op, (u32)k, 1, 1, pc);
}

} // namespace nc::gpu
