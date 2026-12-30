// vk_linear.cpp — Vulkan 1.4 RDNA 3/4 implementation of linear.h.
// Supports BF16, MXFP8 (Wave64 LDS-LUT256 E4M3 + exact 2-factor E8M0), RHT-128 NVFP4 (Wave64 LDS-LUT256 E2M1),
// column-sparse FP8 W2 (mat_upload_cols + ffn/ffn_s skipping +0.0 squared_relu hidden units),
// and RHT-64/128 Fast Walsh-Hadamard Transform.
#include "linear.h"
#include "vk_runtime.h"

#include "spv/linear_mv_fp8.spv.h"
#include "spv/linear_mv_bf16.spv.h"
#include "spv/linear_mv_nvfp4.spv.h"
#include "spv/linear_ffn_cols.spv.h"
#include "spv/linear_rht.spv.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace nc::gpu {

// Internal hooks from vk_small.cpp
void vk_internal_dispatch_resn(dptr S, dptr u, dptr u2, dptr e, int B, int H,
                               const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps, bool is_init);
void vk_internal_dispatch_addn(dptr a, dptr b, dptr gain, dptr z, dptr y, int B, int n, u32 mode, f32 eps_or_clamp);

LinearTune linear_tune;

namespace {

static constexpr int kMaxB = 8;

struct LinearPipes {
    vk::VkPipeline mv_fp8[kMaxB + 1] = {};
    vk::VkPipeline mv_bf16[kMaxB + 1] = {};
    vk::VkPipeline mv_nvfp4[kMaxB + 1] = {};
    vk::VkPipeline ffn_cols = vk::VK_NULL_H;
    vk::VkPipeline rht = vk::VK_NULL_H;

    // Temporary buffer for RHT-128 rotated input x during mv(NVFP4)
    dptr rht_buf = 0;
    size_t rht_cap = 0;

    // Column-sparse FFN stats buffer [128][4] u32 (active_lo, active_hi, total_lo, total_hi)
    dptr stat_d = 0;
    u64 ffn_cols_launches = 0;

    vk::VkPipeline get_specialized(vk::VkPipeline* arr, const u32* spv, size_t spv_bytes, int B) {
        NC_CHECK(B >= 1 && B <= kMaxB, "linear: B=%d out of range 1..%d", B, kMaxB);
        if (!arr[B]) {
            u32 spec_b = (u32)B;
            vk::VkSpecializationMapEntry me{0u, 0u, sizeof(u32)};
            vk::VkSpecializationInfo si{1u, &me, sizeof(u32), &spec_b};
            arr[B] = vk::rt().create_pipeline(spv, spv_bytes, 64, &si);
        }
        return arr[B];
    }

    vk::VkPipeline get_fp8(int B)   { return get_specialized(mv_fp8, spv_linear_mv_fp8, sizeof(spv_linear_mv_fp8), B); }
    vk::VkPipeline get_bf16(int B)  { return get_specialized(mv_bf16, spv_linear_mv_bf16, sizeof(spv_linear_mv_bf16), B); }
    vk::VkPipeline get_nvfp4(int B) { return get_specialized(mv_nvfp4, spv_linear_mv_nvfp4, sizeof(spv_linear_mv_nvfp4), B); }

    vk::VkPipeline get_ffn_cols() {
        if (!ffn_cols) ffn_cols = vk::rt().create_pipeline(spv_linear_ffn_cols, sizeof(spv_linear_ffn_cols), 64);
        return ffn_cols;
    }

    vk::VkPipeline get_rht() {
        if (!rht) rht = vk::rt().create_pipeline(spv_linear_rht, sizeof(spv_linear_rht), 64);
        return rht;
    }

    dptr ensure_rht_buf(size_t bytes) {
        if (bytes > rht_cap) {
            if (rht_buf) release(rht_buf);
            rht_cap = std::max<size_t>(bytes, 256 * 1024);
            rht_buf = alloc(rht_cap);
        }
        return rht_buf;
    }

    dptr ensure_stats() {
        if (!stat_d) {
            stat_d = alloc(128 * 16);
            fill8(stat_d, 0, 128 * 16);
        }
        return stat_d;
    }
};

static LinearPipes g_lp;

struct MatMeta {
    size_t vram_bytes = 0;
    bool is_cols = false;
    bool is_p12 = false;
};

static std::mutex g_mat_mu;
static std::unordered_map<dptr, MatMeta> g_mats;
static bool g_pack12 = false;
static P12Stats g_p12_stats{};

struct PushMvFp8 {
    u64 w_addr;
    u64 s_addr;
    u64 x_addr;
    u64 y_addr;
    u32 rows;
    u32 cols;
    u32 fused_act;
    f32 clamp_val;
};

struct PushMvBf16 {
    u64 w_addr;
    u64 x_addr;
    u64 y_addr;
    u32 rows;
    u32 cols;
    u32 fused_act;
    f32 clamp_val;
};

struct PushMvNvfp4 {
    u64 w_addr;
    u64 s_addr;
    u64 x_addr;
    u64 y_addr;
    u32 rows;
    u32 cols;
    f32 global_scale;
    u32 pad;
};

struct PushFfnCols {
    u64 wt_addr;
    u64 st_addr;
    u64 h_addr;
    u64 y_addr;
    u64 stat_addr;
    u32 rows;
    u32 cols;
    u32 pad0;
    u32 pad1;
};

struct PushRht {
    u64 src_addr;
    u64 src2_addr;
    u64 dst_addr;
    u64 dst2_addr;
    u32 p0;
    u32 p1;
    u32 p2;
    u32 p3;
    u32 mode;
    u32 pad;
};

size_t round64(size_t n) { return (n + 63u) & ~size_t(63u); }

void dispatch_mv_impl(const Mat& W, dptr x, dptr y, int B, bool fused_act, f32 clamp_val) {
    NC_CHECK(B >= 1 && B <= kMaxB, "mv: B=%d out of 1..%d", B, kMaxB);
    NC_CHECK(W.cols % 32 == 0 && W.rows >= 1 && W.cols >= 32, "mv: invalid shape %dx%d", W.rows, W.cols);
    NC_CHECK(!mat_is_cols(W), "mv: cannot call mv() on a column-stored matrix");

    if (W.kind == MatKind::FP8) {
        PushMvFp8 pc{W.w, W.s, x, y, (u32)W.rows, (u32)W.cols, fused_act ? 1u : 0u, clamp_val};
        vk::dispatch(g_lp.get_fp8(B), ((u32)W.rows + 7u) / 8u, 1, 1, pc);
        return;
    }
    if (W.kind == MatKind::BF16) {
        PushMvBf16 pc{W.w, x, y, (u32)W.rows, (u32)W.cols, fused_act ? 1u : 0u, clamp_val};
        vk::dispatch(g_lp.get_bf16(B), ((u32)W.rows + 7u) / 8u, 1, 1, pc);
        return;
    }
    if (W.kind == MatKind::NVFP4) {
        NC_CHECK(!fused_act, "mv: NVFP4 fused_act not used");
        dptr x_rot = g_lp.ensure_rht_buf((size_t)B * (size_t)W.cols * sizeof(f32));
        rht_rotate_batch(x, W.cols, x_rot, B, W.cols, 128);
        PushMvNvfp4 pc{W.w, W.s, x_rot, y, (u32)W.rows, (u32)W.cols, W.global_scale, 0u};
        vk::dispatch(g_lp.get_nvfp4(B), ((u32)W.rows + 15u) / 16u, 1, 1, pc);
        return;
    }
    die("mv: unsupported MatKind %d", (int)W.kind);
}

} // namespace

// ================================================================================================ Upload / Release
Mat mat_upload(const HostMat& h) {
    NC_CHECK(h.rows >= 1 && h.cols >= 32 && h.cols % 32 == 0, "mat_upload: invalid shape %dx%d", h.rows, h.cols);
    Mat m{};
    m.kind = h.kind;
    m.rows = h.rows;
    m.cols = h.cols;
    m.global_scale = h.global_scale;

    size_t wbytes = h.w.size();
    size_t sbytes = h.s.size();
    if (h.kind == MatKind::FP8) {
        NC_CHECK(wbytes == (size_t)h.rows * (size_t)h.cols, "mat_upload FP8 w size mismatch");
        NC_CHECK(sbytes == (size_t)h.rows * (size_t)(h.cols / 32), "mat_upload FP8 s size mismatch");
    } else if (h.kind == MatKind::BF16) {
        NC_CHECK(wbytes == (size_t)h.rows * (size_t)h.cols * 2, "mat_upload BF16 w size mismatch");
        sbytes = 0;
    } else if (h.kind == MatKind::NVFP4) {
        NC_CHECK(wbytes == (size_t)h.rows * (size_t)(h.cols / 2), "mat_upload NVFP4 w size mismatch");
        NC_CHECK(sbytes == (size_t)h.rows * (size_t)(h.cols / 16), "mat_upload NVFP4 s size mismatch");
    } else if (h.kind == MatKind::Q6_RHT64) {
        NC_CHECK(wbytes == (size_t)h.rows * (size_t)(h.cols * 3 / 4), "mat_upload Q6 w size mismatch");
    }

    const size_t wpad = round64(wbytes);
    const size_t total = wpad + round64(sbytes);
    m.w = alloc(total);
    upload(m.w, h.w.data(), wbytes);
    if (sbytes > 0) {
        m.s = m.w + wpad;
        upload(m.s, h.s.data(), sbytes);
    } else {
        m.s = 0;
    }

    std::lock_guard<std::mutex> lk(g_mat_mu);
    g_mats[m.w] = MatMeta{total, false, false};
    return m;
}

Mat mat_upload_cols(const HostMat& h) {
    NC_CHECK(h.kind == MatKind::FP8, "mat_upload_cols: FP8 only");
    NC_CHECK(h.rows >= 4 && h.rows % 4 == 0 && h.cols >= 32 && h.cols % 32 == 0,
             "mat_upload_cols: invalid shape %dx%d", h.rows, h.cols);

    const size_t R = (size_t)h.rows;
    const size_t C = (size_t)h.cols;
    const size_t NB = C / 32;

    std::vector<u8> wt(C * R);
    std::vector<u8> st(NB * R);
    for (size_t r = 0; r < R; ++r) {
        const u8* wrow = h.w.data() + r * C;
        for (size_t c = 0; c < C; ++c) wt[c * R + r] = wrow[c];
        const u8* srow = h.s.data() + r * NB;
        for (size_t b = 0; b < NB; ++b) st[b * R + r] = srow[b];
    }

    const size_t wpad = round64(wt.size());
    const size_t total = wpad + round64(st.size());
    Mat m{};
    m.kind = MatKind::FP8;
    m.rows = h.rows;
    m.cols = h.cols;
    m.w = alloc(total);
    m.s = m.w + wpad;
    upload(m.w, wt.data(), wt.size());
    upload(m.s, st.data(), st.size());

    std::lock_guard<std::mutex> lk(g_mat_mu);
    g_mats[m.w] = MatMeta{total, true, false};
    return m;
}

void mat_release(Mat& m) {
    if (!m.w) return;
    {
        std::lock_guard<std::mutex> lk(g_mat_mu);
        g_mats.erase(m.w);
    }
    release(m.w);
    m = Mat{};
}

bool mat_is_cols(const Mat& W) {
    std::lock_guard<std::mutex> lk(g_mat_mu);
    auto it = g_mats.find(W.w);
    return it != g_mats.end() && it->second.is_cols;
}

size_t mat_cols_rows_bytes(const Mat& W, int nr) {
    if (nr < 0) nr = W.rows;
    return round64((size_t)nr * (size_t)W.cols) + round64((size_t)nr * (size_t)(W.cols / 32));
}

Mat mat_cols_to_rows(const Mat& W, dptr dst, int r0, int nr) {
    NC_CHECK(mat_is_cols(W), "mat_cols_to_rows: matrix is not column-stored");
    if (nr < 0) nr = W.rows - r0;
    NC_CHECK(r0 >= 0 && nr >= 1 && r0 + nr <= W.rows, "mat_cols_to_rows: range [%d,+%d) out of %d", r0, nr, W.rows);
    const size_t wpad = round64((size_t)nr * (size_t)W.cols);
    dptr dst_s = dst + wpad;
    PushRht pc{W.w, W.s, dst, dst_s, (u32)W.rows, (u32)W.cols, (u32)r0, (u32)nr, 1u, 0u};
    vk::dispatch(g_lp.get_rht(), ((u32)W.cols + 15u) / 16u, ((u32)nr + 7u) / 8u, 1, pc);
    return Mat{MatKind::FP8, nr, W.cols, dst, dst_s, 1.0f};
}

// ================================================================================================ Core ops
void rht_rotate_batch(dptr X, int ldx, dptr X_rot, int M, int cols, int block_len) {
    NC_CHECK((block_len == 64 || block_len == 128) && (cols % block_len == 0),
             "rht_rotate_batch: invalid block_len=%d cols=%d", block_len, cols);
    PushRht pc{X, 0, X_rot, 0, (u32)ldx, (u32)cols, (u32)block_len, 0u, 0u, 0u};
    vk::dispatch(g_lp.get_rht(), (u32)(cols / block_len), (u32)M, 1, pc);
}

void mat_decode_bf16_rows(const Mat&, int, int, dptr) { die("mat_decode_bf16_rows: Phase 3 prefill"); }
void mat_decode_fp8_rows(const Mat&, int, int, dptr, dptr) { die("mat_decode_fp8_rows: Phase 3 prefill"); }

void mv(const Mat& W, dptr x, dptr y, int B) {
    dispatch_mv_impl(W, x, y, B, false, 0.0f);
}

void act(dptr v, int n, f32 clamp) {
    NC_CHECK(clamp > 0.0f && n >= 0, "act: n=%d clamp=%g", n, clamp);
    if (n == 0) return;
    vk_internal_dispatch_addn(v, 0, 0, 0, v, 1, n, 2u, clamp);
}

void ffn_s(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp, int stat_slot) {
    NC_CHECK(clamp > 0.0f && W2.cols == W1.rows, "ffn: shape mismatch");
    // Phase 1: tmp = act(W1 * x)
    dispatch_mv_impl(W1, x, tmp, B, true, clamp);
    // Phase 2: y = W2 * tmp (column-sparse skips ~80-90% of zero hidden units!)
    if (mat_is_cols(W2)) {
        dptr stat_ptr = (stat_slot >= 0 && stat_slot < 128) ? (g_lp.ensure_stats() + (dptr)stat_slot * 16u) : 0;
        PushFfnCols pc{W2.w, W2.s, tmp, y, stat_ptr, (u32)W2.rows, (u32)W2.cols, 0u, 0u};
        vk::dispatch(g_lp.get_ffn_cols(), ((u32)W2.rows + 63u) / 64u, (u32)B, 1, pc);
        g_lp.ffn_cols_launches++;
    } else {
        dispatch_mv_impl(W2, tmp, y, B, false, 0.0f);
    }
}

void ffn(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp) {
    ffn_s(W1, W2, x, tmp, y, B, clamp, -1);
}

FfnColsStats ffn_cols_stats() {
    FfnColsStats s{};
    s.launches = g_lp.ffn_cols_launches;
    s.split = g_lp.ffn_cols_launches;
    if (g_lp.stat_d) {
        std::vector<u32> raw(128 * 4);
        download(raw.data(), g_lp.stat_d, raw.size() * 4);
        s.slots.resize(256, 0);
        for (int i = 0; i < 128; ++i) {
            s.slots[2 * i]     = raw[4 * i + 0];
            s.slots[2 * i + 1] = raw[4 * i + 2];
        }
    }
    return s;
}

FfnColsKernel ffn_cols_kernel(int, int) { return FfnColsKernel{32, 256, 1, 1, 1}; }
void ffn_cols_stats_reset() {
    g_lp.ffn_cols_launches = 0;
    if (g_lp.stat_d) fill8(g_lp.stat_d, 0, 128 * 16);
}

void residual(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps) {
    vk_internal_dispatch_resn(S, u, u2, 0, B, H, w, rho, reads, n_reads, eps, false);
}

void streams_init(dptr S, dptr e, int B, int H) {
    vk_internal_dispatch_resn(S, 0, 0, e, B, H, nullptr, nullptr, nullptr, 0, 0.0f, true);
}

void rmsnorm(dptr x, dptr gain, dptr y, int B, int n, f32 eps) {
    vk_internal_dispatch_addn(x, 0, gain, 0, y, B, n, 0u, eps);
}

void axpy2(dptr a, dptr b, dptr y, int n) {
    if (n <= 0) return;
    vk_internal_dispatch_addn(a, b, 0, 0, y, 1, n, 1u, 0.0f);
}

MvGeom mv_geom(MatKind, int, int, int) { return MvGeom{8, 1}; }
void mv_g(const Mat& W, dptr x, dptr y, int B, MvGeom) { mv(W, x, y, B); }
MvInfo mv_info(MatKind, int, int, bool) { return MvInfo{48, 256}; }
void run_ahead_mat(const Mat&, size_t) {}

size_t mat_row_bytes(const Mat& W) {
    if (W.kind == MatKind::FP8) return (size_t)W.cols;
    if (W.kind == MatKind::BF16) return (size_t)W.cols * 2;
    if (W.kind == MatKind::NVFP4) return (size_t)W.cols / 2;
    return (size_t)W.cols * 3 / 4;
}

// ---- Pack12 interface (RDNA 3 uses direct BF16 / NVFP4; p12 disabled cleanly by default) ----
void linear_set_pack12(bool on) { g_pack12 = on; }
bool linear_pack12() { return false; }
bool mat_is_p12(const Mat&) { return false; }
size_t mat_vram_bytes(const Mat& W) {
    std::lock_guard<std::mutex> lk(g_mat_mu);
    auto it = g_mats.find(W.w);
    if (it != g_mats.end()) return it->second.vram_bytes;
    return mat_row_bytes(W) * (size_t)W.rows;
}
size_t p12_row_bytes(int cols) { return (((size_t)cols + (size_t)(cols / 2) + (size_t)(cols / 32)) + 15u) & ~size_t(15u); }
P12Stats p12_stats() { return g_p12_stats; }
P12Host p12_pack(const HostMat&) { return P12Host{}; }
void p12_verify(const HostMat&, const P12Host&) {}
void p12_pack_chunk(const HostMat&, int, int, std::vector<u8>&, std::vector<u32>&, std::vector<u32>&) {}
MvGeom mv_geom_p12(int, int, int) { return MvGeom{8, 1}; }
MvInfo mv_info_p12(int, int, bool) { return MvInfo{48, 256}; }

} // namespace nc::gpu
