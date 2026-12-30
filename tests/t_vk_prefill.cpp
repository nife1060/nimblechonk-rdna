// t_vk_prefill.cpp — Phase 3A GPU verification & TFLOPS benchmark for Vulkan 1.4 RDNA 3/4 prefill kernels:
//   - gemm.h: WMMA FP8/BF16/F32/NVFP4 GEMM, GEMM_MV exact SIMT, GEMM_ACCUM, GEMM_ACT, ffn_batch, batch ops
//   - pexp.h: Grouped MXFP4 WMMA routed experts, async DMA staging, deterministic rank reduction, pexp_margins
//   - attnb.h: Batched prefill attention (dense + sparse straddling idx_topk, FP32 & FP8) vs sequential attn_step
#include "common/base.h"
#include "kernels/gpu/cuda.h"
#include "kernels/gpu/linear.h"
#include "kernels/gpu/gemm.h"
#include "kernels/gpu/pexp.h"
#include "kernels/gpu/attn.h"
#include "kernels/gpu/attnb.h"
#include "kernels/gpu/expert.h"
#include "load/dense.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;
using namespace nc::gpu;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* name, const char* detail = "") {
    if (ok) {
        g_pass++;
        printf("[PASS] %s%s%s\n", name, detail[0] ? " -- " : "", detail);
    } else {
        g_fail++;
        printf("[FAIL] %s%s%s\n", name, detail[0] ? " -- " : "", detail);
    }
}

static double cosine_sim(const f32* a, const f32* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

static double max_rel_err(const f32* got, const f32* ref, size_t n) {
    double mr = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs((double)got[i] - ref[i]);
        double denom = std::max(1e-3, std::fabs((double)ref[i]));
        mr = std::max(mr, d / denom);
    }
    return mr;
}

static f32 e4m3_decode_cpu(u8 b) {
    u32 s = (b & 0x80u) << 24u;
    u32 e = (b >> 3u) & 0xFu;
    u32 m = b & 7u;
    if (e == 0) {
        if (m == 0) return 0.0f;
        f32 v = (f32)m / 512.0f;
        return s ? -v : v;
    }
    if (e == 15 && m == 7) return 0.0f;
    u32 u = s | ((e + 120u) << 23u) | (m << 20u);
    f32 f; memcpy(&f, &u, 4); return f;
}

static f32 e8m0_cpu(u8 s) {
    u32 u1 = ((u32)(s >> 1u) + 64u) << 23u;
    u32 u2 = ((u32)(s - (s >> 1u)) + 63u) << 23u;
    f32 f1, f2; memcpy(&f1, &u1, 4); memcpy(&f2, &u2, 4);
    return f1 * f2;
}

static f32 clamped_relu2_cpu(f32 a, f32 c) {
    if (!(a > 0.0f)) return 0.0f;
    f32 t = c * std::tanh(a / c);
    return t * t;
}

static void test_gemm_and_batch_ops() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<f32> ud(-0.5f, 0.5f);

    // 1. WMMA FP8 GEMM parity (M=96, N=192, K=128, non-multiple of 64 check) + GEMM_ACCUM + GEMM_ACT
    const int M = 96, N = 192, K = 128;
    HostMat hm;
    hm.kind = MatKind::FP8;
    hm.rows = N; hm.cols = K;
    hm.w.resize((size_t)N * K);
    hm.s.resize((size_t)N * (K / 32));
    std::uniform_int_distribution<int> e4d(0, 120);
    std::uniform_int_distribution<int> sd(122, 128);
    for (auto& b : hm.w) b = (u8)((e4d(rng) & 0x77) | ((rng() & 1) ? 0x80 : 0));
    for (auto& s : hm.s) s = (u8)sd(rng);

    std::vector<f32> X((size_t)M * K), Y0((size_t)M * N);
    for (auto& v : X) v = ud(rng);
    for (auto& v : Y0) v = ud(rng);

    std::vector<f32> Wf((size_t)N * K);
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < K; ++c)
            Wf[(size_t)r * K + c] = e4m3_decode_cpu(hm.w[(size_t)r * K + c]) * e8m0_cpu(hm.s[(size_t)r * (K / 32) + c / 32]);

    std::vector<f32> ref((size_t)M * N), ref_acc_act((size_t)M * N);
    const f32 clamp = 7.0f;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            f32 acc = 0.0f;
            for (int k = 0; k < K; ++k) acc = std::fma(Wf[(size_t)n * K + k], X[(size_t)m * K + k], acc);
            ref[(size_t)m * N + n] = acc;
            ref_acc_act[(size_t)m * N + n] = clamped_relu2_cpu(acc + Y0[(size_t)m * N + n], clamp);
        }
    }

    Mat W = mat_upload(hm);
    dptr xd = upload_new(X);
    dptr yd = alloc((size_t)M * N * sizeof(f32));
    std::vector<f32> got((size_t)M * N);

    // WMMA plain
    gemm(W, xd, yd, M);
    sync();
    download(got.data(), yd, got.size() * sizeof(f32));
    double cos_wmma = cosine_sim(got.data(), ref.data(), got.size());
    double rms_ref = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        rms_ref += (double)ref[i] * ref[i];
        max_abs = std::max(max_abs, std::fabs((double)got[i] - ref[i]));
    }
    rms_ref = std::sqrt(rms_ref / got.size());
    char buf[128];
    snprintf(buf, sizeof(buf), "cos=%.8f max_abs/rms=%.2e", cos_wmma, max_abs / std::max(1e-6, rms_ref));
    check(cos_wmma > 0.99999 && (max_abs / std::max(1e-6, rms_ref)) < 5e-3, "gemm WMMA FP8 (M=96 N=192 K=128)", buf);

    // GEMM_MV exact FP32 SIMT
    gemm_ex(W, xd, K, yd, N, M, GEMM_MV, 0.0f);
    sync();
    download(got.data(), yd, got.size() * sizeof(f32));
    double rel_mv = max_rel_err(got.data(), ref.data(), got.size());
    snprintf(buf, sizeof(buf), "max_rel=%.2e", rel_mv);
    check(rel_mv < 1e-5, "gemm GEMM_MV exact FP32 SIMT", buf);

    // WMMA with GEMM_ACCUM | GEMM_ACT
    upload(yd, Y0.data(), Y0.size() * sizeof(f32));
    gemm_ex(W, xd, K, yd, N, M, GEMM_ACCUM | GEMM_ACT, clamp);
    sync();
    download(got.data(), yd, got.size() * sizeof(f32));
    double cos_aa = cosine_sim(got.data(), ref_acc_act.data(), got.size());
    snprintf(buf, sizeof(buf), "cos=%.8f", cos_aa);
    check(cos_aa > 0.99999, "gemm WMMA GEMM_ACCUM|GEMM_ACT", buf);

    // mat_decode_f32 + gemm_f32
    dptr f32_d = alloc(mat_f32_bytes(W));
    MatF32 mf = mat_decode_f32(W, f32_d);
    gemm_f32(mf, xd, K, yd, N, M, 0u, 0.0f);
    sync();
    download(got.data(), yd, got.size() * sizeof(f32));
    double cos_f32 = cosine_sim(got.data(), ref.data(), got.size());
    snprintf(buf, sizeof(buf), "cos=%.8f", cos_f32);
    check(cos_f32 > 0.99999, "mat_decode_f32 + gemm_f32", buf);
    release(f32_d);

    // Batch ops: axpy_batch, gather_rows, scatter_rows
    std::vector<u32> idx = {5, 1, 7, 3};
    std::vector<f32> wts = {0.5f, 1.5f, -0.25f, 2.0f};
    dptr idx_d = upload_new(idx);
    dptr wts_d = upload_new(wts);
    dptr gat_d = alloc(4 * (size_t)K * sizeof(f32));
    dptr sca_d = alloc(10 * (size_t)K * sizeof(f32));
    fill8(sca_d, 0, 10 * (size_t)K * sizeof(f32));
    gather_rows(xd, K, idx_d, 4, gat_d, K, K);
    scatter_rows(gat_d, K, idx_d, wts_d, 4, sca_d, K, K, true);
    sync();
    std::vector<f32> sca_h(10 * (size_t)K);
    download(sca_h.data(), sca_d, sca_h.size() * sizeof(f32));
    bool gs_ok = true;
    for (int i = 0; i < 4; ++i) {
        int r = (int)idx[i];
        for (int c = 0; c < K; ++c) {
            if (std::fabs(sca_h[(size_t)r * K + c] - wts[i] * X[(size_t)r * K + c]) > 1e-6f) gs_ok = false;
        }
    }
    check(gs_ok, "gather_rows + scatter_rows(accumulate)");

    release(idx_d); release(wts_d); release(gat_d); release(sca_d);
    release(xd); release(yd); mat_release(W);

    // Benchmark WMMA TFLOPS on Nano dense shape [18432 x 3072], M = 2048
    {
        const int bM = 2048, bN = 18432, bK = 3072;
        HostMat bhm;
        bhm.kind = MatKind::FP8; bhm.rows = bN; bhm.cols = bK;
        bhm.w.assign((size_t)bN * bK, 0x38);
        bhm.s.assign((size_t)bN * (bK / 32), 125);
        Mat bW = mat_upload(bhm);
        dptr bX = alloc((size_t)bM * bK * sizeof(f32));
        dptr bY = alloc((size_t)bM * bN * sizeof(f32));
        fill8(bX, 0, (size_t)bM * bK * sizeof(f32));
        gemm(bW, bX, bY, bM); sync(); // warmup
        const int iters = 5;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) gemm(bW, bX, bY, bM);
        sync();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        double tflops = (2.0 * bM * bN * bK) / (ms * 1e9);
        printf("[BENCH] gemm WMMA FP8 [18432x3072] M=2048: %.2f ms (%.2f TFLOP/s)\n", ms, tflops);
        release(bX); release(bY); mat_release(bW);
    }
}

static void make_mxfp4_record(std::mt19937& rng, int L, int H, std::vector<u8>& rec) {
    rec.resize(pexp_record_bytes(L, H));
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(123, 127);
    const size_t w1c = (size_t)H * (L / 2), w1s = (size_t)H * (L / 32);
    const size_t w2c = (size_t)L * (H / 2), w2s = (size_t)L * (H / 32);
    u8* p = rec.data();
    for (size_t i = 0; i < w1c; ++i) p[i] = (u8)byte_d(rng);
    for (size_t i = 0; i < w1s; ++i) p[w1c + i] = (u8)sc_d(rng);
    for (size_t i = 0; i < w2c; ++i) p[w1c + w1s + i] = (u8)byte_d(rng);
    for (size_t i = 0; i < w2s; ++i) p[w1c + w1s + w2c + i] = (u8)sc_d(rng);
}

static void eval_mxfp4_cpu(const u8* rec, int L, int H, const f32* r, f32 clamp, f32* y_out) {
    static const f32 kLut[16] = {0,.5f,1,1.5f,2,3,4,6, -0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
    const u8* w1c = rec;
    const u8* w1s = w1c + (size_t)H * (L / 2);
    const u8* w2c = w1s + (size_t)H * (L / 32);
    const u8* w2s = w2c + (size_t)L * (H / 2);
    std::vector<f32> h(H);
    for (int i = 0; i < H; ++i) {
        f32 acc = 0.0f;
        for (int b = 0; b < L / 32; ++b) {
            f32 sc = e8m0_cpu(w1s[(size_t)i * (L / 32) + b]);
            const u8* row = w1c + (size_t)i * (L / 2) + b * 16;
            for (int k = 0; k < 16; ++k) {
                f32 w0 = kLut[row[k] & 0xFu] * sc;
                f32 w1 = kLut[row[k] >> 4u] * sc;
                acc = std::fma(w0, r[b * 32 + 2 * k], acc);
                acc = std::fma(w1, r[b * 32 + 2 * k + 1], acc);
            }
        }
        h[i] = clamped_relu2_cpu(acc, clamp);
    }
    for (int l = 0; l < L; ++l) {
        f32 acc = 0.0f;
        for (int b = 0; b < H / 32; ++b) {
            f32 sc = e8m0_cpu(w2s[(size_t)l * (H / 32) + b]);
            const u8* row = w2c + (size_t)l * (H / 2) + b * 16;
            for (int k = 0; k < 16; ++k) {
                f32 w0 = kLut[row[k] & 0xFu] * sc;
                f32 w1 = kLut[row[k] >> 4u] * sc;
                acc = std::fma(w0, h[b * 32 + 2 * k], acc);
                acc = std::fma(w1, h[b * 32 + 2 * k + 1], acc);
            }
        }
        y_out[l] = acc;
    }
}

static void test_pexp() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<f32> ud(-0.25f, 0.25f);
    const int L = 128, H = 256, E = 6, T = 40, K = 3;
    const f32 clamp = 7.0f;

    std::vector<std::vector<u8>> recs(E);
    for (int e = 0; e < E; ++e) make_mxfp4_record(rng, L, H, recs[e]);

    std::vector<f32> R((size_t)T * L);
    for (auto& v : R) v = ud(rng);

    std::vector<int> n_arr(T, K), ids((size_t)T * K);
    std::vector<f32> wts((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            ids[(size_t)t * K + j] = (t + j * 2) % E;
            wts[(size_t)t * K + j] = 0.2f + 0.15f * j;
        }
    }

    // Exact CPU reference
    std::vector<f32> Z_ref((size_t)T * L, 0.0f);
    std::vector<f32> ytmp(L);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            int e = ids[(size_t)t * K + j];
            f32 w = wts[(size_t)t * K + j];
            eval_mxfp4_cpu(recs[e].data(), L, H, R.data() + (size_t)t * L, clamp, ytmp.data());
            for (int l = 0; l < L; ++l) Z_ref[(size_t)t * L + l] += w * ytmp[l];
        }
    }

    PexpBank* bank = pexp_create_dims(L, H, E, T * K);
    for (int e = 0; e < E; ++e) pexp_stage(bank, e, recs[e].data());

    PexpRouting rt = pexp_route(E, K, T, n_arr.data(), ids.data(), wts.data());
    std::vector<PexpGroup> groups;
    for (int e = 0; e < E; ++e) groups.push_back(rt.group(e, e));

    dptr Rd = upload_new(R);
    dptr Zd = alloc((size_t)T * L * sizeof(f32));
    pexp_run(bank, Rd, Zd, T, groups.data(), (int)groups.size(), clamp, false);
    sync();

    std::vector<f32> Z_got((size_t)T * L);
    download(Z_got.data(), Zd, Z_got.size() * sizeof(f32));
    double cos_p = cosine_sim(Z_got.data(), Z_ref.data(), Z_got.size());
    char buf[128];
    snprintf(buf, sizeof(buf), "cos=%.8f", cos_p);
    check(cos_p > 0.9999, "pexp_run grouped WMMA MXFP4 + async stage + ordered reduce", buf);

    // Test pexp_margins
    const int mM = 8, mE = 32, mK = 4;
    std::vector<f32> lg((size_t)mM * mE);
    for (auto& v : lg) v = ud(rng) * 4.0f;
    dptr lg_d = upload_new(lg);
    dptr out_d = alloc((size_t)mE * sizeof(i32));
    pexp_margins(bank, lg_d, 0, mM, mE, mK, false, out_d, true);
    sync();
    std::vector<i32> m_got(mE);
    download(m_got.data(), out_d, (size_t)mE * sizeof(i32));
    int pos_cnt = 0;
    for (i32 v : m_got) if (v >= 0) pos_cnt++;
    snprintf(buf, sizeof(buf), "routed_experts=%d (expected >= %d)", pos_cnt, mK);
    check(pos_cnt >= mK && pos_cnt <= mE, "pexp_margins", buf);

    release(lg_d); release(out_d);
    release(Rd); release(Zd);
    pexp_free(bank);

    // Benchmark Nano grouped WMMA routed experts: L=768, H=4096, 16 experts x 512 tokens = 8192 pairs
    {
        const int bL = 768, bH = 4096, bE = 16, bT = 1024, bK = 8;
        PexpBank* bb = pexp_create_dims(bL, bH, bE, bT * bK);
        std::vector<u8> brec(pexp_record_bytes(bL, bH), 0x22);
        for (int e = 0; e < bE; ++e) pexp_stage(bb, e, brec.data());
        for (int e = 0; e < bE; ++e) pexp_stage_wait(bb, e);
        std::vector<int> bn(bT, bK), bids((size_t)bT * bK);
        std::vector<f32> bw((size_t)bT * bK, 0.125f);
        for (int t = 0; t < bT; ++t) for (int j = 0; j < bK; ++j) bids[(size_t)t * bK + j] = (t + j) % bE;
        PexpRouting br = pexp_route(bE, bK, bT, bn.data(), bids.data(), bw.data());
        std::vector<PexpGroup> bg;
        for (int e = 0; e < bE; ++e) bg.push_back(br.group(e, e));
        dptr bR = alloc((size_t)bT * bL * sizeof(f32));
        dptr bZ = alloc((size_t)bT * bL * sizeof(f32));
        fill8(bR, 0, (size_t)bT * bL * sizeof(f32));
        pexp_run(bb, bR, bZ, bT, bg.data(), (int)bg.size(), 7.0f, false); sync();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 3; ++it) pexp_run(bb, bR, bZ, bT, bg.data(), (int)bg.size(), 7.0f, false);
        sync();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3.0;
        double flops = (double)(bT * bK) * 4.0 * bL * bH;
        printf("[BENCH] pexp_run Nano WMMA (L=768 H=4096, 8192 pairs = 1024 tok): %.2f ms (%.2f TFLOP/s, %.0f tok/s/layer)\n",
               ms, flops / (ms * 1e9), bT * 1000.0 / ms);
        release(bR); release(bZ); pexp_free(bb);
    }
}

static void test_attnb() {
    std::mt19937 rng(77);
    std::uniform_real_distribution<f32> ud(-0.5f, 0.5f);

    AttDims d;
    d.heads = 8; d.head_dim = 128; d.idx_heads = 4; d.idx_dim = 64; d.idx_topk = 32; d.idx_eps = 1e-5f;
    const int max_ctx = 128, M = 64; // straddles dense (0..31) and sparse (32..63)!

    std::vector<f32> qnw(d.idx_dim, 1.0f), qnb(d.idx_dim, 0.0f);
    std::vector<f32> knw(d.idx_dim, 1.0f), knb(d.idx_dim, 0.0f);
    std::vector<f32> qkv((size_t)M * d.qkv_cols()), ikw((size_t)M * d.ikw_cols()), iq((size_t)M * d.iq_cols());
    for (auto& v : qkv) v = ud(rng);
    for (auto& v : ikw) v = ud(rng);
    for (auto& v : iq)  v = ud(rng);

    dptr qkv_d = upload_new(qkv);
    dptr ikw_d = upload_new(ikw);
    dptr iq_d  = upload_new(iq);
    dptr o_seq_d = alloc((size_t)M * d.out_cols() * sizeof(f32));
    dptr o_bat_d = alloc((size_t)M * d.out_cols() * sizeof(f32));

    for (bool fp8 : {false, true}) {
        AttOpts opts; opts.fp8 = fp8;
        AttCore* c_seq = attn_create(d, qnw, qnb, knw, knb, max_ctx, opts);
        AttCore* c_bat = attn_create(d, qnw, qnb, knw, knb, max_ctx, opts);

        // Sequential B=1 reference
        for (int t = 0; t < M; ++t) {
            attn_step(c_seq,
                      qkv_d + (u64)t * d.qkv_cols() * sizeof(f32),
                      ikw_d + (u64)t * d.ikw_cols() * sizeof(f32),
                      iq_d  + (u64)t * d.iq_cols()  * sizeof(f32),
                      o_seq_d + (u64)t * d.out_cols() * sizeof(f32),
                      1, t);
        }
        // Batched prefill
        attn_prefill(c_bat, qkv_d, ikw_d, iq_d, o_bat_d, M, 0);
        sync();

        std::vector<f32> o_seq((size_t)M * d.out_cols()), o_bat((size_t)M * d.out_cols());
        download(o_seq.data(), o_seq_d, o_seq.size() * sizeof(f32));
        download(o_bat.data(), o_bat_d, o_bat.size() * sizeof(f32));

        double rel = max_rel_err(o_bat.data(), o_seq.data(), o_seq.size());
        double cos = cosine_sim(o_bat.data(), o_seq.data(), o_seq.size());
        char buf[128];
        snprintf(buf, sizeof(buf), "cos=%.8f max_rel=%.2e", cos, rel);
        check(cos > 0.999999 && rel < 1e-5,
              fp8 ? "attn_prefill FP8 (dense+sparse) vs sequential attn_step"
                  : "attn_prefill FP32 (dense+sparse) vs sequential attn_step", buf);

        attn_destroy(c_seq);
        attn_destroy(c_bat);
    }

    attnb_release_scratch();
    release(qkv_d); release(ikw_d); release(iq_d); release(o_seq_d); release(o_bat_d);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    gpu::init();
    test_gemm_and_batch_ops();
    test_pexp();
    test_attnb();
    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
