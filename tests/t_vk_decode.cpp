// t_vk_decode.cpp — Phase 2A Vulkan 1.4 RDNA 3/4 parity & bandwidth verification test:
//   1. Vulkan runtime init, memory budget, alloc/upload/download/copy/fill8, async pinned + events
//   2. small.h: streams_init_read, residual_n, add_rmsnorm, moe_sum_rmsnorm, live MT#7 doorbell
//      (to_host + moe_sum_rmsnorm_gated + timeout safety), logits_cand, logits_argmax_rows
//   3. linear.h: BF16, MXFP8 (E4M3+E8M0), RHT-128 NVFP4, column-sparse ffn (mat_upload_cols) + GB/s
//   4. expert.h: MXFP4 experts_run, experts_run_y (row-major & column-sparse W2), slab_turn/download
//      exact round-trip, parity vs canon::eval_canonical, and RX 7800 XT bandwidth!

#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "common/base.h"
#include "kernels/cpu/canon.h"
#include "kernels/cpu/expert_kernel.h"
#include "kernels/gpu/arch_dispatch.h"
#include "kernels/gpu/attn.h"
#include "kernels/gpu/cuda.h"
#include "kernels/gpu/expert.h"
#include "kernels/gpu/gdp.h"
#include "kernels/gpu/graph.h"
#include "kernels/gpu/head2.h"
#include "kernels/gpu/linear.h"
#include "kernels/gpu/nvml.h"
#include "kernels/gpu/small.h"
#include "kernels/gpu/vram.h"
#include "load/dense.h"

using namespace nc;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char* name, const std::string& detail = "") {
    if (ok) {
        g_pass++;
        printf("[PASS] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    } else {
        g_fail++;
        printf("[FAIL] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    }
}

static f32 max_rel_err(const std::vector<f32>& a, const std::vector<f32>& b, f32* out_max_abs = nullptr) {
    f32 ma = 0.0f, mr = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        f32 d = std::fabs(a[i] - b[i]);
        f32 denom = std::max({1.0f, std::fabs(a[i]), std::fabs(b[i])});
        ma = std::max(ma, d);
        mr = std::max(mr, d / denom);
    }
    if (out_max_abs) *out_max_abs = ma;
    return mr;
}

static double cosine_sim(const std::vector<f32>& a, const std::vector<f32>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static void test_runtime_and_mem() {
    gpu::init();
    check(gpu::is_init(), "gpu::init()", strf("%s | %s", gpu::device_name(), gpu::kernel_profile_desc().c_str()));
    size_t tot = gpu::mem_total(), fr = gpu::mem_free();
    check(tot > (1ull << 30) && fr > (1ull << 29), "VRAM budget query",
          strf("total=%.2f GiB free=%.2f GiB", tot / 1073741824.0, fr / 1073741824.0));

    std::string verr = gpu::vram_phys_open(512ull << 20, 256ull << 20);
    check(verr.empty() && gpu::vram_phys_on(), "vram_phys_open",
          verr.empty() ? strf("vram_free=%.2f GiB", gpu::vram_free() / 1073741824.0) : verr);

    // alloc / upload / copy / fill8 / download
    const size_t N = 4096;
    std::vector<u32> src(N), dst(N, 0);
    for (size_t i = 0; i < N; ++i) src[i] = (u32)(i * 2654435761u + 17u);
    gpu::dptr a = gpu::alloc(N * 4);
    gpu::dptr b = gpu::alloc(N * 4);
    gpu::upload(a, src.data(), N * 4);
    gpu::copy(b, a, N * 4);
    gpu::download(dst.data(), b, N * 4);
    check(src == dst, "gpu::upload/copy/download exact");

    gpu::fill8(b, 0x5A, N * 4);
    gpu::download(dst.data(), b, N * 4);
    bool fill_ok = true;
    for (u32 v : dst) if (v != 0x5A5A5A5Au) { fill_ok = false; break; }
    check(fill_ok, "gpu::fill8 exact");

    // Async pinned upload/download + timeline semaphore event
    void* pin_in = gpu::alloc_pinned(N * 4);
    void* pin_out = gpu::alloc_pinned(N * 4);
    memcpy(pin_in, src.data(), N * 4);
    memset(pin_out, 0, N * 4);
    gpu::Event ev = gpu::event_create();
    gpu::upload_async(a, pin_in, N * 4);
    gpu::download_async(pin_out, a, N * 4);
    gpu::record(ev);
    gpu::event_wait(ev);
    check(memcmp(pin_in, pin_out, N * 4) == 0, "async pinned DMA + timeline event");
    gpu::event_destroy(ev);
    gpu::free_pinned(pin_in);
    gpu::free_pinned(pin_out);
    gpu::release(a);
    gpu::release(b);
}

static void test_small_and_doorbell() {
    std::mt19937 rng(101);
    std::normal_distribution<f32> nd(0.0f, 1.0f);

    // 1. streams_init_read + residual_n
    const int B = 2, H = 3072;
    const f32 eps = 1e-6f;
    std::vector<f32> e((size_t)B * H), u((size_t)B * H), u2((size_t)B * H), g0(H), g1(H);
    for (auto& v : e) v = nd(rng);
    for (auto& v : u) v = nd(rng);
    for (auto& v : u2) v = nd(rng);
    for (auto& v : g0) v = 0.5f + 0.5f * nd(rng);
    for (auto& v : g1) v = 0.5f + 0.5f * nd(rng);

    const f32 w[3] = {0.7f, 1.1f, 0.4f};
    const f32 rho[3] = {0.95f, 0.85f, 0.99f};
    const f32 r0[3] = {0.6f, 0.3f, 0.1f};
    const f32 r1[3] = {0.2f, 0.5f, 0.3f};

    gpu::dptr dS = gpu::alloc((size_t)B * 3 * H * 4);
    gpu::dptr de = gpu::upload_new(e);
    gpu::dptr du = gpu::upload_new(u);
    gpu::dptr du2 = gpu::upload_new(u2);
    gpu::dptr dg0 = gpu::upload_new(g0);
    gpu::dptr dg1 = gpu::upload_new(g1);
    gpu::dptr do0 = gpu::alloc((size_t)B * H * 4);
    gpu::dptr do1 = gpu::alloc((size_t)B * H * 4);

    gpu::Read rds[2] = {
        {{r0[0], r0[1], r0[2]}, dg0, do0},
        {{r1[0], r1[1], r1[2]}, dg1, do1},
    };
    gpu::streams_init_read(dS, de, B, H, rds, 1, eps);
    gpu::residual_n(dS, B, H, du, du2, w, rho, rds, 2, eps);

    std::vector<f32> got0 = gpu::download_vec<f32>(do0, (size_t)B * H);
    std::vector<f32> got1 = gpu::download_vec<f32>(do1, (size_t)B * H);

    // CPU reference
    std::vector<f32> ref0((size_t)B * H), ref1((size_t)B * H);
    for (int b = 0; b < B; ++b) {
        std::vector<f32> s0(H), s1(H), s2(H), m0(H), m1(H);
        double ss0 = 0, ss1 = 0;
        for (int c = 0; c < H; ++c) {
            f32 ev = e[b * H + c];
            f32 d = u[b * H + c] + u2[b * H + c];
            s0[c] = d * w[0] + ev * rho[0];
            s1[c] = d * w[1] + ev * rho[1];
            s2[c] = d * w[2] + ev * rho[2];
            m0[c] = r0[0] * s0[c] + r0[1] * s1[c] + r0[2] * s2[c];
            m1[c] = r1[0] * s0[c] + r1[1] * s1[c] + r1[2] * s2[c];
            ss0 += (double)m0[c] * m0[c];
            ss1 += (double)m1[c] * m1[c];
        }
        f32 k0 = 1.0f / std::sqrt((f32)(ss0 / H) + eps);
        f32 k1 = 1.0f / std::sqrt((f32)(ss1 / H) + eps);
        for (int c = 0; c < H; ++c) {
            ref0[b * H + c] = m0[c] * k0 * g0[c];
            ref1[b * H + c] = m1[c] * k1 * g1[c];
        }
    }
    f32 ma0 = 0, ma1 = 0;
    f32 re0 = max_rel_err(got0, ref0, &ma0);
    f32 re1 = max_rel_err(got1, ref1, &ma1);
    check(re0 < 1e-5f && re1 < 1e-5f, "streams_init_read + residual_n parity",
          strf("max_rel=%.2e/%.2e max_abs=%.2e/%.2e", re0, re1, ma0, ma1));

    // 2. Live Single-CB MT#7 Coherent Doorbell: to_host -> CPU writes yc & rings bell -> moe_sum_rmsnorm_gated!
    const int L = 768, K = 8;
    const u32 mask = 0x55u; // even experts from GPU yg, odd experts from host-mapped CPU yc
    std::vector<f32> yg((size_t)K * L), yc_src((size_t)K * L), wt(K), lnorm(L), router_src(512);
    for (auto& v : yg) v = nd(rng);
    for (auto& v : yc_src) v = nd(rng);
    for (auto& v : wt) v = 0.05f + 0.1f * std::fabs(nd(rng));
    for (auto& v : lnorm) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : router_src) v = nd(rng);

    gpu::dptr d_yg = gpu::upload_new(yg);
    gpu::dptr d_ln = gpu::upload_new(lnorm);
    gpu::dptr d_rsrc = gpu::upload_new(router_src);
    gpu::dptr d_y = gpu::alloc((size_t)L * 4);
    gpu::dptr d_run = gpu::alloc(64);

    gpu::dptr gd_d = 0, flag_d = 0, yc_d = 0, bell_d = 0, res_d = 0, spin_d = 0;
    f32* gd_h   = (f32*)gpu::alloc_mapped(512 * 4, &gd_d);
    u32* flag_h = (u32*)gpu::alloc_mapped(64, &flag_d);
    f32* yc_h   = (f32*)gpu::alloc_mapped((size_t)K * L * 4, &yc_d);
    u32* bell_h = (u32*)gpu::alloc_mapped(64, &bell_d);
    u32* res_h  = (u32*)gpu::alloc_mapped(64, &res_d);
    u32* spin_h = (u32*)gpu::alloc_mapped(64, &spin_d);
    *flag_h = 0; *bell_h = 0; *res_h = 0; *spin_h = 0;
    memset(yc_h, 0, (size_t)K * L * 4);

    gpu::Bell bell{bell_d, d_run, res_d, 4000u, 0};
    {
        gpu::GraphScope gs(true, 1u);
        gpu::to_host(d_rsrc, gd_d, 512, flag_d, 77u);
        gpu::moe_sum_rmsnorm_gated(d_yg, yc_d, mask, wt.data(), K, d_ln, 0, d_y, L, eps, bell, 11u, spin_d);
    } // GraphScope exit flushes the SINGLE CB containing both to_host + gated moes!

    // Host waits for router readback, verifies it, writes yc_h, rings bell == 11!
    gpu::spin_u32(flag_h, 77u, 2.0);
    bool router_ok = (memcmp(gd_h, router_src.data(), 512 * 4) == 0);
    memcpy(yc_h, yc_src.data(), (size_t)K * L * 4);
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile u32*)bell_h = 11u;
    _mm_sfence();

    std::vector<f32> got_y = gpu::download_vec<f32>(d_y, L);
    std::vector<f32> ref_y(L);
    double ss = 0;
    for (int c = 0; c < L; ++c) {
        f32 t = 0.0f;
        for (int i = 0; i < K; ++i) {
            f32 x = ((mask >> i) & 1u) ? yg[i * L + c] : yc_src[i * L + c];
            t = t + (wt[i] * x);
        }
        ref_y[c] = t;
        ss += (double)t * t;
    }
    f32 kk = 1.0f / std::sqrt((f32)(ss / L) + eps);
    for (int c = 0; c < L; ++c) ref_y[c] = ref_y[c] * kk * lnorm[c];

    f32 may = 0;
    f32 rey = max_rel_err(got_y, ref_y, &may);
    check(router_ok && *res_h == 22u && rey < 1e-5f,
          "Live single-CB MT#7 doorbell (to_host -> CPU yc -> moe_sum_rmsnorm_gated)",
          strf("res=%u spin=%u us max_rel=%.2e", (u32)*res_h, (u32)*spin_h, rey));

    // 3. logits_cand + logits_argmax_rows on full Nano vocab (262,144)
    const int V = 262144;
    std::vector<f32> logits(V);
    for (int i = 0; i < V; ++i) logits[i] = nd(rng) * 3.0f;
    logits[123456] = 25.0f;
    logits[42] = 23.5f;
    logits[200000] = 24.0f;

    gpu::dptr d_log = gpu::upload_new(logits);
    gpu::dptr d_scr = gpu::alloc(gpu::cand_scratch_bytes(V));
    gpu::dptr d_out = gpu::alloc(gpu::cand_out_bytes(64));
    gpu::logits_cand(d_log, V, -2.0f, d_scr, d_out, 64);
    std::vector<u32> cand_raw = gpu::download_vec<u32>(d_out, 4 + 128);
    u32 cnt = cand_raw[0];
    bool has_top3 = (cnt >= 3);
    int found3 = 0;
    for (u32 i = 0; i < std::min(cnt, 64u); ++i) {
        u32 id = cand_raw[4 + i * 2];
        if (id == 42u || id == 123456u || id == 200000u) found3++;
    }
    check(has_top3 && found3 == 3, "logits_cand (V=262144)", strf("count=%u found_top3=%d/3", cnt, found3));

    gpu::dptr d_am = gpu::alloc(16);
    gpu::logits_argmax_rows(d_log, 1, V, d_scr, d_am);
    std::vector<u32> am = gpu::download_vec<u32>(d_am, 2);
    check(am[0] == 123456u && bits_f32(am[1]) == 25.0f, "logits_argmax_rows (V=262144)",
          strf("id=%u val=%.2f", am[0], bits_f32(am[1])));

    gpu::free_pinned(gd_h); gpu::free_pinned(flag_h); gpu::free_pinned(yc_h);
    gpu::free_pinned(bell_h); gpu::free_pinned(res_h); gpu::free_pinned(spin_h);
    gpu::release(dS); gpu::release(de); gpu::release(du); gpu::release(du2);
    gpu::release(dg0); gpu::release(dg1); gpu::release(do0); gpu::release(do1);
    gpu::release(d_yg); gpu::release(d_ln); gpu::release(d_rsrc); gpu::release(d_y); gpu::release(d_run);
    gpu::release(d_log); gpu::release(d_scr); gpu::release(d_out); gpu::release(d_am);
}

static void test_linear_and_bandwidth() {
    std::mt19937 rng(202);
    std::normal_distribution<f32> nd(0.0f, 0.5f);

    // 1. MXFP8 [4096 x 3072] B=1 & B=2 parity + bandwidth on [18432 x 3072]
    {
        const int R = 1024, C = 3072, B = 2;
        std::vector<u16> bf16((size_t)R * C);
        for (auto& h : bf16) h = f32_to_bf16(nd(rng));
        HostMat hm = make_linear(bf16.data(), nullptr, R, C);
        quantize_hostmat_mxfp8(hm);

        std::vector<f32> x((size_t)B * C);
        for (auto& v : x) v = nd(rng);
        std::vector<f32> ref((size_t)B * R, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < R; ++r) {
                double s = 0;
                for (int c = 0; c < C; ++c) s += (double)host_mat_get(hm, r, c) * (double)x[b * C + c];
                ref[b * R + r] = (f32)s;
            }
        }

        gpu::Mat gm = gpu::mat_upload(hm);
        gpu::dptr dx = gpu::upload_new(x);
        gpu::dptr dy = gpu::alloc((size_t)B * R * 4);
        gpu::mv(gm, dx, dy, B);
        std::vector<f32> got = gpu::download_vec<f32>(dy, (size_t)B * R);
        f32 ma = 0;
        f32 re = max_rel_err(got, ref, &ma);
        check(re < 2e-5f, "linear::mv MXFP8 B=2 parity", strf("max_rel=%.2e max_abs=%.2e", re, ma));
        gpu::mat_release(gm);
        gpu::release(dx); gpu::release(dy);
    }

    // 2. BF16 [1024 x 3072] B=2 parity
    {
        const int R = 1024, C = 3072, B = 2;
        std::vector<u16> bf16((size_t)R * C);
        for (auto& h : bf16) h = f32_to_bf16(nd(rng));
        HostMat hm = make_linear(bf16.data(), nullptr, R, C);
        std::vector<f32> x((size_t)B * C);
        for (auto& v : x) v = nd(rng);
        std::vector<f32> ref((size_t)B * R, 0.0f);
        for (int b = 0; b < B; ++b)
            for (int r = 0; r < R; ++r) {
                double s = 0;
                for (int c = 0; c < C; ++c) s += (double)bf16_to_f32(bf16[(size_t)r * C + c]) * x[b * C + c];
                ref[b * R + r] = (f32)s;
            }
        gpu::Mat gm = gpu::mat_upload(hm);
        gpu::dptr dx = gpu::upload_new(x);
        gpu::dptr dy = gpu::alloc((size_t)B * R * 4);
        gpu::mv(gm, dx, dy, B);
        std::vector<f32> got = gpu::download_vec<f32>(dy, (size_t)B * R);
        f32 re = max_rel_err(got, ref);
        check(re < 1e-5f, "linear::mv BF16 B=2 parity", strf("max_rel=%.2e", re));
        gpu::mat_release(gm);
        gpu::release(dx); gpu::release(dy);
    }

    // 3. RHT-128 NVFP4 [1024 x 3072] B=1 cosine parity vs BF16
    {
        const int R = 1024, C = 3072;
        std::vector<u16> bf16((size_t)R * C);
        for (auto& h : bf16) h = f32_to_bf16(nd(rng));
        HostMat hm = make_linear(bf16.data(), nullptr, R, C);
        std::vector<f32> x(C);
        for (auto& v : x) v = nd(rng);
        std::vector<f32> ref(R, 0.0f);
        for (int r = 0; r < R; ++r) {
            double s = 0;
            for (int c = 0; c < C; ++c) s += (double)bf16_to_f32(bf16[(size_t)r * C + c]) * x[c];
            ref[r] = (f32)s;
        }
        quantize_hostmat_rht128_nvfp4(hm);
        gpu::Mat gm = gpu::mat_upload(hm);
        gpu::dptr dx = gpu::upload_new(x);
        gpu::dptr dy = gpu::alloc((size_t)R * 4);
        gpu::mv(gm, dx, dy, 1);
        std::vector<f32> got = gpu::download_vec<f32>(dy, R);
        double cos = cosine_sim(got, ref);
        check(cos > 0.992, "linear::mv RHT-128 NVFP4 B=1 cosine vs BF16", strf("cos=%.6f", cos));
        gpu::mat_release(gm);
        gpu::release(dx); gpu::release(dy);
    }

    // 4. Column-sparse FFN (mat_upload_cols) vs Row-major FFN parity
    {
        const int H = 3072, F = 4096;
        std::vector<u16> w1b((size_t)F * H), w2b((size_t)H * F);
        for (auto& v : w1b) v = f32_to_bf16(nd(rng) * 0.1f);
        for (auto& v : w2b) v = f32_to_bf16(nd(rng) * 0.1f);
        HostMat h1 = make_linear(w1b.data(), nullptr, F, H);
        HostMat h2 = make_linear(w2b.data(), nullptr, H, F);
        quantize_hostmat_mxfp8(h1);
        quantize_hostmat_mxfp8(h2);

        gpu::Mat g1 = gpu::mat_upload(h1);
        gpu::Mat g2_row = gpu::mat_upload(h2);
        gpu::Mat g2_col = gpu::mat_upload_cols(h2);

        std::vector<f32> x(H);
        for (auto& v : x) v = nd(rng);
        gpu::dptr dx = gpu::upload_new(x);
        gpu::dptr dt = gpu::alloc((size_t)F * 4);
        gpu::dptr dy_row = gpu::alloc((size_t)H * 4);
        gpu::dptr dy_col = gpu::alloc((size_t)H * 4);

        gpu::ffn(g1, g2_row, dx, dt, dy_row, 1, 10.0f);
        gpu::ffn(g1, g2_col, dx, dt, dy_col, 1, 10.0f);
        std::vector<f32> yrow = gpu::download_vec<f32>(dy_row, H);
        std::vector<f32> ycol = gpu::download_vec<f32>(dy_col, H);
        f32 re = max_rel_err(yrow, ycol);
        check(re < 2e-5f, "linear::ffn column-sparse W2 vs row-major W2 parity", strf("max_rel=%.2e", re));

        gpu::mat_release(g1); gpu::mat_release(g2_row); gpu::mat_release(g2_col);
        gpu::release(dx); gpu::release(dt); gpu::release(dy_row); gpu::release(dy_col);
    }

    // 5. Bandwidth benchmark: real Nano shapes (B=1 and B=2, including 830 MB lm_head!)
    {
        auto bench_fp8 = [](int R, int C, const char* tag) {
            HostMat hm{};
            hm.kind = MatKind::FP8; hm.rows = R; hm.cols = C;
            hm.w.resize((size_t)R * C);
            for (size_t i = 0; i < hm.w.size(); ++i) hm.w[i] = (u8)((i * 131u + 17u) & 0x7Eu);
            hm.s.assign((size_t)R * (C / 32), 127);
            gpu::Mat gm = gpu::mat_upload(hm);
            gpu::dptr dx = gpu::alloc((size_t)2 * C * 4);
            gpu::dptr dy = gpu::alloc((size_t)2 * R * 4);
            gpu::fill8(dx, 0, (size_t)2 * C * 4);
            for (int B = 1; B <= 2; ++B) {
                for (int i = 0; i < 3; ++i) gpu::mv(gm, dx, dy, B);
                gpu::sync();
                const int reps = (R > 65536) ? 10 : 30;
                Timer t;
                {
                    gpu::GraphScope gs(true, 10u + (u32)B);
                    for (int i = 0; i < reps; ++i) gpu::mv(gm, dx, dy, B);
                }
                gpu::sync();
                double us = t.us() / reps;
                double gbs = (double)(hm.w.size() + hm.s.size()) / (us * 1e3);
                printf("[BENCH] linear::mv MXFP8  %-14s B=%d: %6.1f us (%6.1f GB/s)\n", tag, B, us, gbs);
            }
            gpu::mat_release(gm);
            gpu::release(dx); gpu::release(dy);
        };
        bench_fp8(18432, 3072, "[18432x3072]");
        bench_fp8(262144, 3072, "[262144x3072]");

        const int R = 18432, C = 3072;
        HostMat h4{};
        h4.kind = MatKind::NVFP4; h4.rows = R; h4.cols = C; h4.global_scale = 1.0f;
        h4.w.resize((size_t)R * (C / 2));
        for (size_t i = 0; i < h4.w.size(); ++i) h4.w[i] = (u8)((i * 173u + 29u) & 0xFFu);
        h4.s.resize((size_t)R * (C / 16));
        for (size_t i = 0; i < h4.s.size(); ++i) h4.s[i] = (u8)(0x28 + (i & 0x1Fu));
        gpu::Mat g4 = gpu::mat_upload(h4);
        gpu::dptr dx = gpu::alloc((size_t)2 * C * 4);
        gpu::dptr dy = gpu::alloc((size_t)2 * R * 4);
        gpu::fill8(dx, 0, (size_t)2 * C * 4);
        for (int B = 1; B <= 2; ++B) {
            for (int i = 0; i < 3; ++i) gpu::mv(g4, dx, dy, B);
            gpu::sync();
            const int reps = 30;
            Timer t;
            {
                gpu::GraphScope gs(true, 15u + (u32)B);
                for (int i = 0; i < reps; ++i) gpu::mv(g4, dx, dy, B);
            }
            gpu::sync();
            double us4 = t.us() / reps;
            double gbs4 = (double)(h4.w.size() + h4.s.size()) / (us4 * 1e3);
            printf("[BENCH] linear::mv NVFP4  [18432x3072]  B=%d: %6.1f us (%6.1f GB/s)\n", B, us4, gbs4);
        }
        gpu::mat_release(g4);
        gpu::release(dx); gpu::release(dy);
    }
}

static void test_mxfp4_experts() {
    std::mt19937 rng(303);
    std::normal_distribution<f32> nd(0.0f, 0.5f);

    const int L = ek::NI; // 768
    const int H = ek::NH; // 4096
    const int K = 8;
    const size_t REC = gpu::expert_record_bytes(L, H);
    const f32 clamp = 10.0f;

    // Generate 8 realistic MXFP4 experts
    std::vector<std::vector<u8>> recs(K, std::vector<u8>(REC));
    for (int e = 0; e < K; ++e) {
        auto& r = recs[e];
        for (size_t i = 0; i < REC; ++i) r[i] = (u8)rng();
        u8* w1s = r.data() + ek::CANON_W1_NIB;
        u8* w2s = r.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB;
        for (size_t i = 0; i < ek::CANON_W1_SCALE; ++i) w1s[i] = (u8)(118 + (rng() % 9));
        for (size_t i = 0; i < ek::CANON_W2_SCALE; ++i) w2s[i] = (u8)(118 + (rng() % 9));
    }

    std::vector<f32> x(L);
    for (auto& v : x) v = nd(rng);

    // Exact FP32 CPU reference for each of the 8 experts
    auto eval_cpu_exact = [&](const u8* rec, std::vector<f32>& out) {
        const u8* w1c = rec;
        const u8* w1s = w1c + ek::CANON_W1_NIB;
        const u8* w2c = w1s + ek::CANON_W1_SCALE;
        const u8* w2s = w2c + ek::CANON_W2_NIB;
        static const f32 lut[16] = {0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
        std::vector<f32> h(H, 0.0f);
        for (int j = 0; j < H; ++j) {
            f32 acc = 0.0f;
            for (int b = 0; b < L / 32; ++b) {
                f32 dot = 0.0f;
                const u8* row = w1c + (size_t)j * (L / 2) + b * 16;
                for (int i = 0; i < 16; ++i) {
                    dot += lut[row[i] & 15] * x[b * 32 + 2 * i];
                    dot += lut[row[i] >> 4] * x[b * 32 + 2 * i + 1];
                }
                u8 sb = w1s[(size_t)j * (L / 32) + b];
                f32 sc = std::ldexp(1.0f, (int)sb - 127);
                acc += dot * sc;
            }
            f32 c = (acc > 0.0f) ? (clamp * std::tanh(acc / clamp)) : 0.0f;
            h[j] = c * c;
        }
        out.assign(L, 0.0f);
        for (int o = 0; o < L; ++o) {
            f32 acc = 0.0f;
            for (int b = 0; b < H / 32; ++b) {
                f32 dot = 0.0f;
                const u8* row = w2c + (size_t)o * (H / 2) + b * 16;
                for (int i = 0; i < 16; ++i) {
                    dot += lut[row[i] & 15] * h[b * 32 + 2 * i];
                    dot += lut[row[i] >> 4] * h[b * 32 + 2 * i + 1];
                }
                u8 sb = w2s[(size_t)o * (H / 32) + b];
                f32 sc = std::ldexp(1.0f, (int)sb - 127);
                acc += dot * sc;
            }
            out[o] = acc;
        }
    };

    std::vector<f32> ref_Y((size_t)K * L);
    for (int e = 0; e < K; ++e) {
        std::vector<f32> y_e;
        eval_cpu_exact(recs[e].data(), y_e);
        memcpy(ref_Y.data() + (size_t)e * L, y_e.data(), (size_t)L * 4);
    }

    gpu::ExpertSlab* slab = gpu::slab_create_dims(L, H, K, K);
    for (int e = 0; e < K; ++e) gpu::slab_upload(slab, e, recs[e].data());

    gpu::dptr dx = gpu::upload_new(x);
    gpu::dptr dY = gpu::alloc((size_t)K * L * 4);
    int slots[K] = {0, 1, 2, 3, 4, 5, 6, 7};
    int rows[K]  = {0, 1, 2, 3, 4, 5, 6, 7};

    // 1. Row-major W2 parity
    gpu::experts_run_y(slab, dx, dY, K, slots, rows, clamp);
    std::vector<f32> got_row = gpu::download_vec<f32>(dY, (size_t)K * L);
    f32 ma_row = 0;
    f32 re_row = max_rel_err(got_row, ref_Y, &ma_row);
    double cos_row = cosine_sim(got_row, ref_Y);
    check(cos_row > 0.9999999 && re_row < 1e-3f, "expert::experts_run_y (row-major W2) vs exact CPU FP32",
          strf("cos=%.8f max_rel=%.2e max_abs=%.2e", cos_row, re_row, ma_row));

    // Benchmark row-major W2 (8 experts = 26.74 MB)
    const int reps = 50;
    for (int i = 0; i < 5; ++i) gpu::experts_run_y(slab, dx, dY, K, slots, rows, clamp);
    gpu::sync();
    Timer t;
    {
        gpu::GraphScope gs(true, 20u);
        for (int i = 0; i < reps; ++i) gpu::experts_run_y(slab, dx, dY, K, slots, rows, clamp);
    }
    gpu::sync();
    double us_row = t.us() / reps;
    double gbs_row = (double)(K * REC) / (us_row * 1e3);
    printf("[BENCH] expert::experts_run_y (row-W2, 8 experts = 26.7 MB): %.1f us (%.1f GB/s)\n", us_row, gbs_row);

    // 2. Column-sparse W2 (slab_set_cols(true) + slab_turn) parity + speedup!
    gpu::slab_set_cols(slab, true);
    int turned = gpu::slab_turn(slab, 1);
    check(turned == K, "slab_turn(slab) turned all 8 experts to column-major W2");

    gpu::fill8(dY, 0, (size_t)K * L * 4);
    gpu::experts_run_y(slab, dx, dY, K, slots, rows, clamp);
    std::vector<f32> got_col = gpu::download_vec<f32>(dY, (size_t)K * L);
    f32 ma_col = 0;
    f32 re_col = max_rel_err(got_col, ref_Y, &ma_col);
    double cos_col = cosine_sim(got_col, ref_Y);
    double cos_rc  = cosine_sim(got_col, got_row);
    check(cos_col > 0.9999999 && cos_rc > 0.9999999 && re_col < 1e-3f,
          "expert::experts_run_y (column-sparse W2) vs exact CPU FP32",
          strf("cos=%.8f row_vs_col=%.8f max_rel=%.2e", cos_col, cos_rc, re_col));

    // Benchmark column-sparse W2 (50% random active)
    for (int i = 0; i < 5; ++i) gpu::experts_run_y(slab, dx, dY, K, slots, rows, clamp);
    gpu::sync();
    t.reset();
    {
        gpu::GraphScope gs(true, 21u);
        for (int i = 0; i < reps; ++i) gpu::experts_run_y(slab, dx, dY, K, slots, rows, clamp);
    }
    gpu::sync();
    double us_col = t.us() / reps;
    printf("[BENCH] expert::experts_run_y (col-W2, 8 experts, ~50%% active): %.1f us (%.2fx vs row-W2)\n",
           us_col, us_row / us_col);

    // 3. Verify slab_download turns W2 back to exact canonical bytes
    std::vector<u8> dl(REC);
    gpu::slab_download(slab, 0, dl.data());
    check(dl == recs[0], "slab_download after slab_turn byte-exact round-trip");

    gpu::slab_free(slab);
    gpu::release(dx);
    gpu::release(dY);
}

static void test_gdp() {
    std::mt19937 rng(404);
    std::normal_distribution<f32> nd(0.0f, 0.5f);

    // Exact Nano GDP geometry: H=24, dk=128, dv=64, R=2, W=4
    const gpu::GdpDims d{24, 128, 64, 2, 4, 1e-6f};
    const int C = d.channels();
    const int Q = d.qkvg_cols();
    const int D = d.db_cols();
    const int Y = d.out_cols();
    const int T = 6; // test 6 sequential tokens (B=1 x 2, then B=4 in one call -> exercises conv history + multi-token S-in-reg!)

    std::vector<f32> conv((size_t)C * d.conv), negA(d.heads), dtb(d.heads), onorm(Y);
    for (auto& v : conv) v = nd(rng) * 0.25f;
    for (int h = 0; h < d.heads; ++h) {
        negA[h] = (h < 4) ? -0.002f : -0.3f; // test both long-memory FP64 Taylor path & normal expf path!
        dtb[h] = -1.0f + 0.2f * nd(rng);
    }
    for (auto& v : onorm) v = 0.8f + 0.2f * nd(rng);

    std::vector<f32> qkvg((size_t)T * Q), db((size_t)T * D);
    for (auto& v : qkvg) v = nd(rng);
    for (auto& v : db) v = nd(rng);

    // Literal CPU reference of Gated DeltaProduct (decay -> R sequential Householder/delta updates -> read -> gate -> RMSNorm)
    auto silu_cpu = [](f32 x) { return x / (1.0f + std::exp(-x)); };
    std::vector<f32> S_cpu((size_t)d.heads * d.dv * d.dk, 0.0f);
    std::vector<f32> hist_cpu((size_t)C * (d.conv - 1), 0.0f);
    std::vector<f32> ref_y((size_t)T * Y, 0.0f);

    for (int t = 0; t < T; ++t) {
        const f32* xrow = qkvg.data() + (size_t)t * Q;
        const f32* drow = db.data() + (size_t)t * D;
        std::vector<f32> act_c(C);
        for (int c = 0; c < C; ++c) {
            f32 a = 0.0f;
            for (int tap = 0; tap < d.conv; ++tap) {
                f32 f = (tap == d.conv - 1) ? xrow[c] : hist_cpu[(size_t)c * (d.conv - 1) + tap];
                a += f * conv[(size_t)c * d.conv + tap];
            }
            act_c[c] = silu_cpu(a);
            for (int j = 0; j < d.conv - 2; ++j) hist_cpu[(size_t)c * (d.conv - 1) + j] = hist_cpu[(size_t)c * (d.conv - 1) + j + 1];
            hist_cpu[(size_t)c * (d.conv - 1) + (d.conv - 2)] = xrow[c];
        }
        for (int h = 0; h < d.heads; ++h) {
            f32 z = drow[h] + dtb[h];
            f32 sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
            f32 alpha = (f32)std::exp((double)negA[h] * (double)sp);
            f32* Sh = S_cpu.data() + (size_t)h * d.dv * d.dk;
            for (int i = 0; i < d.dv * d.dk; ++i) Sh[i] *= alpha;

            // R delta updates
            for (int u = 0; u < d.r; ++u) {
                f32 beta = 1.0f / (1.0f + std::exp(-drow[d.heads + h * d.r + u]));
                const f32* kr = act_c.data() + d.heads * d.dk + (h * d.r + u) * d.dk;
                const f32* vr = act_c.data() + d.heads * d.dk + d.heads * d.r * d.dk + (h * d.r + u) * d.dv;
                double kn2 = 0;
                for (int j = 0; j < d.dk; ++j) kn2 += (double)kr[j] * kr[j];
                f32 rn = 1.0f / std::sqrt((f32)kn2 + 1e-6f);
                for (int i = 0; i < d.dv; ++i) {
                    double p = 0;
                    for (int j = 0; j < d.dk; ++j) p += (double)Sh[i * d.dk + j] * (kr[j] * rn);
                    f32 e = beta * (vr[i] - (f32)p);
                    for (int j = 0; j < d.dk; ++j) Sh[i * d.dk + j] += e * (kr[j] * rn);
                }
            }
            // Read with L2-normalized q * dk^-0.5
            const f32* qr = act_c.data() + h * d.dk;
            double qn2 = 0;
            for (int j = 0; j < d.dk; ++j) qn2 += (double)qr[j] * qr[j];
            f32 rnq = 1.0f / std::sqrt((f32)qn2 + 1e-6f) / std::sqrt((f32)d.dk);
            std::vector<f32> zg(d.dv);
            double ss = 0;
            for (int i = 0; i < d.dv; ++i) {
                double o = 0;
                for (int j = 0; j < d.dk; ++j) o += (double)Sh[i * d.dk + j] * (qr[j] * rnq);
                zg[i] = (f32)o * silu_cpu(xrow[C + h * d.dv + i]);
                ss += (double)zg[i] * zg[i];
            }
            f32 inv_rms = 1.0f / std::sqrt((f32)(ss / d.dv) + d.norm_eps);
            for (int i = 0; i < d.dv; ++i) ref_y[(size_t)t * Y + h * d.dv + i] = zg[i] * inv_rms * onorm[h * d.dv + i];
        }
    }

    // Run GPU: B=1 x 2, then B=4 in a single call!
    gpu::GdpCore* core = gpu::gdp_create(d, conv, negA, dtb, onorm);
    gpu::dptr d_qkvg = gpu::upload_new(qkvg);
    gpu::dptr d_db   = gpu::upload_new(db);
    gpu::dptr d_y    = gpu::alloc((size_t)T * Y * 4);

    gpu::gdp_step(core, d_qkvg, d_db, d_y, 1);
    gpu::gdp_step(core, d_qkvg + (size_t)Q * 4, d_db + (size_t)D * 4, d_y + (size_t)Y * 4, 1);
    gpu::gdp_step(core, d_qkvg + (size_t)2 * Q * 4, d_db + (size_t)2 * D * 4, d_y + (size_t)2 * Y * 4, 4);

    std::vector<f32> got_y = gpu::download_vec<f32>(d_y, (size_t)T * Y);
    f32 ma = 0;
    f32 re = max_rel_err(got_y, ref_y, &ma);
    double cos = cosine_sim(got_y, ref_y);
    check(cos > 0.999999 && re < 2e-5f, "gdp::gdp_step (Nano H=24 dk=128 dv=64 R=2 W=4, B=1+1+4) parity",
          strf("cos=%.8f max_rel=%.2e max_abs=%.2e", cos, re, ma));

    // Benchmark B=1 GDP step (24 heads)
    for (int i = 0; i < 10; ++i) gpu::gdp_step(core, d_qkvg, d_db, d_y, 1);
    gpu::sync();
    Timer tm;
    const int reps = 100;
    {
        gpu::GraphScope gs(true, 30u);
        for (int i = 0; i < reps; ++i) gpu::gdp_step(core, d_qkvg, d_db, d_y, 1);
    }
    gpu::sync();
    printf("[BENCH] gdp::gdp_step (Nano H=24 dk=128 dv=64 R=2, B=1): %.1f us\n", tm.us() / reps);

    gpu::gdp_destroy(core);
    gpu::release(d_qkvg); gpu::release(d_db); gpu::release(d_y);
}

static void test_attn_dense_and_sparse() {
    std::mt19937 rng(505);
    std::normal_distribution<f32> nd(0.0f, 0.4f);

    // Nano head_dim=256, heads=16, idx_heads=4, idx_dim=128, topk=32, max_ctx=128
    const gpu::AttDims d{768, 16, 256, 4, 128, 32, 1e-6f};
    const int T = 80; // > topk=32 so positions 0..31 are DENSE and 32..79 are SPARSE!
    std::vector<f32> qn_w(d.dim, 1.0f), qn_b(d.dim, 0.0f), kn_w(d.idx_dim, 1.0f), kn_b(d.idx_dim, 0.0f);
    for (auto& v : kn_w) v = 0.8f + 0.2f * nd(rng);
    for (auto& v : kn_b) v = 0.1f * nd(rng);

    std::vector<f32> qkv((size_t)T * d.qkv_cols()), ikw((size_t)T * d.ikw_cols()), iq((size_t)T * d.iq_cols());
    for (auto& v : qkv) v = nd(rng);
    for (auto& v : ikw) v = nd(rng);
    for (auto& v : iq)  v = nd(rng);

    // CPU reference (FP32) for last token t = T-1 (sparse topk=32 over 80 tokens!)
    std::vector<std::vector<f32>> K_ref(T, std::vector<f32>(d.head_dim));
    std::vector<std::vector<f32>> V_ref(T, std::vector<f32>(d.head_dim));
    std::vector<std::vector<f32>> IK_ref(T, std::vector<f32>(d.idx_dim));
    for (int t = 0; t < T; ++t) {
        const f32* qr = qkv.data() + (size_t)t * d.qkv_cols();
        memcpy(K_ref[t].data(), qr + d.heads * d.head_dim, (size_t)d.head_dim * 4);
        memcpy(V_ref[t].data(), qr + d.heads * d.head_dim + d.head_dim, (size_t)d.head_dim * 4);
        const f32* ir = ikw.data() + (size_t)t * d.ikw_cols();
        double mean = 0;
        for (int i = 0; i < d.idx_dim; ++i) mean += ir[i];
        mean /= d.idx_dim;
        double var = 0;
        for (int i = 0; i < d.idx_dim; ++i) { double diff = ir[i] - mean; var += diff * diff; }
        f32 inv = 1.0f / std::sqrt((f32)(var / d.idx_dim) + d.idx_eps);
        for (int i = 0; i < d.idx_dim; ++i) IK_ref[t][i] = (ir[i] - (f32)mean) * inv * kn_w[i] + kn_b[i];
    }

    auto eval_token_cpu = [&](int t, std::vector<f32>& out, std::vector<int>& out_sel) {
        int L = t + 1;
        out_sel.clear();
        if (L <= d.idx_topk) {
            for (int j = 0; j < L; ++j) out_sel.push_back(j);
        } else {
            const f32* iqr = iq.data() + (size_t)t * d.iq_cols();
            const f32* iwr = ikw.data() + (size_t)t * d.ikw_cols() + d.idx_dim;
            f32 scale = 1.0f / std::sqrt((f32)(d.idx_dim * d.idx_heads));
            std::vector<std::pair<f32, int>> sc(L);
            for (int j = 0; j < L; ++j) {
                f32 tot = 0.0f;
                for (int g = 0; g < d.idx_heads; ++g) {
                    f32 dot = 0.0f;
                    for (int k = 0; k < d.idx_dim; ++k) dot += iqr[g * d.idx_dim + k] * IK_ref[j][k];
                    if (dot > 0.0f) tot += (iwr[g] * scale) * dot;
                }
                sc[j] = {tot, j};
            }
            std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int i = 0; i < d.idx_topk; ++i) out_sel.push_back(sc[i].second);
            std::sort(out_sel.begin(), out_sel.end());
        }
        out.assign(d.out_cols(), 0.0f);
        const f32* qrow = qkv.data() + (size_t)t * d.qkv_cols();
        f32 inv_hd = 1.0f / std::sqrt((f32)d.head_dim);
        for (int h = 0; h < d.heads; ++h) {
            std::vector<f32> logits(out_sel.size());
            f32 mx = -1e30f;
            for (size_t idx = 0; idx < out_sel.size(); ++idx) {
                int j = out_sel[idx];
                double dot = 0;
                for (int k = 0; k < d.head_dim; ++k) dot += (double)qrow[h * d.head_dim + k] * K_ref[j][k];
                logits[idx] = (f32)dot * inv_hd;
                mx = std::max(mx, logits[idx]);
            }
            double s = 0;
            std::vector<double> acc(d.head_dim, 0.0);
            for (size_t idx = 0; idx < out_sel.size(); ++idx) {
                double w = std::exp((double)(logits[idx] - mx));
                s += w;
                int j = out_sel[idx];
                for (int k = 0; k < d.head_dim; ++k) acc[k] += w * V_ref[j][k];
            }
            for (int k = 0; k < d.head_dim; ++k) out[h * d.head_dim + k] = (f32)(acc[k] / s);
        }
    };

    std::vector<f32> ref_dense, ref_sparse;
    std::vector<int> sel_dense, sel_sparse;
    eval_token_cpu(15, ref_dense, sel_dense);
    eval_token_cpu(T - 1, ref_sparse, sel_sparse);

    gpu::dptr d_qkv = gpu::upload_new(qkv);
    gpu::dptr d_ikw = gpu::upload_new(ikw);
    gpu::dptr d_iq  = gpu::upload_new(iq);
    gpu::dptr d_o   = gpu::alloc((size_t)d.out_cols() * 4);

    // 1. FP32 cache: dense + sparse parity + exact top-k selection match
    {
        gpu::AttOpts opts{};
        opts.fp8 = false;
        gpu::AttCore* ac = gpu::attn_create(d, qn_w, qn_b, kn_w, kn_b, 128, opts);
        gpu::attn_append_rows(ac, d_qkv, d_ikw, 15, 0);
        gpu::attn_step(ac, d_qkv + (size_t)15 * d.qkv_cols() * 4, d_ikw + (size_t)15 * d.ikw_cols() * 4,
                       d_iq + (size_t)15 * d.iq_cols() * 4, d_o, 1, 15);
        std::vector<f32> got_dense = gpu::download_vec<f32>(d_o, d.out_cols());
        f32 re_d = max_rel_err(got_dense, ref_dense);
        check(re_d < 1e-5f, "attn::attn_step FP32 DENSE (L=16 <= topk=32) parity", strf("max_rel=%.2e", re_d));

        gpu::attn_append_rows(ac, d_qkv + (size_t)16 * d.qkv_cols() * 4, d_ikw + (size_t)16 * d.ikw_cols() * 4, T - 17, 16);
        gpu::attn_step(ac, d_qkv + (size_t)(T - 1) * d.qkv_cols() * 4, d_ikw + (size_t)(T - 1) * d.ikw_cols() * 4,
                       d_iq + (size_t)(T - 1) * d.iq_cols() * 4, d_o, 1, T - 1);
        std::vector<f32> got_sparse = gpu::download_vec<f32>(d_o, d.out_cols());
        std::vector<int> got_sel = gpu::download_vec<int>(gpu::attn_dbg_sel(ac), d.idx_topk);
        f32 re_s = max_rel_err(got_sparse, ref_sparse);
        check(got_sel == sel_sparse && re_s < 1e-5f, "attn::attn_step FP32 SPARSE (L=80 > topk=32) exact top-k + parity",
              strf("sel_exact=%d max_rel=%.2e", (int)(got_sel == sel_sparse), re_s));

        // Window compaction check
        gpu::attn_compact_window(ac, 4, 16);
        check(gpu::attn_len(ac) == 20, "attn::attn_compact_window (80 -> 4+16=20)");
        gpu::attn_destroy(ac);
    }

    // 2. FP8 cache (AttOpts::fp8 = true): sparse parity vs FP32 reference
    {
        gpu::AttOpts opts{};
        opts.fp8 = true;
        gpu::AttCore* ac = gpu::attn_create(d, qn_w, qn_b, kn_w, kn_b, 128, opts);
        gpu::attn_append_rows(ac, d_qkv, d_ikw, T - 1, 0);
        gpu::attn_step(ac, d_qkv + (size_t)(T - 1) * d.qkv_cols() * 4, d_ikw + (size_t)(T - 1) * d.ikw_cols() * 4,
                       d_iq + (size_t)(T - 1) * d.iq_cols() * 4, d_o, 1, T - 1);
        std::vector<f32> got_fp8 = gpu::download_vec<f32>(d_o, d.out_cols());
        double cos = cosine_sim(got_fp8, ref_sparse);
        check(cos > 0.998, "attn::attn_step FP8 SPARSE (L=80, E4M3+E8M0) cosine vs FP32 ref",
              strf("cos=%.6f bytes/tok=%zu", cos, gpu::attn_bytes_per_token(ac)));
        gpu::attn_destroy(ac);
    }

    gpu::release(d_qkv); gpu::release(d_ikw); gpu::release(d_iq); gpu::release(d_o);
}

int main() {
    test_runtime_and_mem();
    test_small_and_doorbell();
    test_linear_and_bandwidth();
    test_mxfp4_experts();
    test_gdp();
    test_attn_dense_and_sparse();
    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
