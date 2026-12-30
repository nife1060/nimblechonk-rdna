// vk_mtp.cpp — Vulkan 1.4 RDNA 3/4 implementation of mtpg.h (MTP draft-head ops + AMD-coherent doorbell gate)
// and mtpx.h (2.25-bit draft routed experts).
#include "mtpg.h"
#include "mtpx.h"
#include "vk_runtime.h"

#include "spv/mtp_ops.spv.h"
#include "spv/mtp_q2.spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace nc::gpu {

namespace {

static constexpr u32 kScaleBase = (127u - 23u) << 3u;

struct MtpPipes {
    vk::VkPipeline ops = vk::VK_NULL_H;
    vk::VkPipeline q2  = vk::VK_NULL_H;

    void ensure() {
        auto& r = vk::rt();
        if (!ops) ops = r.create_pipeline(spv_mtp_ops, sizeof(spv_mtp_ops), 64);
        if (!q2)  q2  = r.create_pipeline(spv_mtp_q2, sizeof(spv_mtp_q2), 64);
    }
};
static MtpPipes g_mp;

struct MtpRouteCfg {
    bool score_space = false;
    f32 routed_scale = 1.0f;
};
static std::mutex g_rc_mu;
static std::vector<MtpRouteCfg> g_rc_tbl;

struct PushMtpOps {
    u64 a_addr;
    u64 b_addr;
    u64 c_addr;
    u64 d_addr;
    u64 e_addr;
    u32 p0;
    u32 p1;
    u32 p2;
    u32 p3;
    u32 mode;
    f32 f0;
    u32 pad;
};

struct PushMtpQ2 {
    u64 list_addr;
    u64 r_addr;
    u64 g_addr;
    u64 z_addr;
    u32 L;
    u32 H;
    u32 maxp;
    u32 maxb;
    u32 phase;
    f32 clamp_val;
};

} // namespace

// ================================================================================================ mtpg.h
MtpKernels mtp_kernels(int H, int E, int K, int L, int maxp, int max_b,
                       bool score_space, f32 routed_scale, f32 eps) {
    NC_CHECK(H >= 1 && E >= K && E <= 1024 && K >= 1 && K <= 64 && maxp >= K,
             "mtp_kernels: dim=%d E=%d K=%d maxp=%d", H, E, K, maxp);
    g_mp.ensure();
    size_t idx = 0;
    {
        std::lock_guard<std::mutex> lk(g_rc_mu);
        idx = g_rc_tbl.size();
        g_rc_tbl.push_back(MtpRouteCfg{score_space, routed_scale});
    }
    MtpKernels k;
    k.H = H; k.E = E; k.K = K; k.L = L; k.maxp = maxp; k.max_b = max_b; k.eps = eps;
    k.route = (Fn)(uintptr_t)(idx + 1);
    return k;
}

void mtp_in(const MtpKernels& k, dptr e, dptr h, dptr ge, dptr gh, dptr zn, int B) {
    g_mp.ensure();
    PushMtpOps pc{};
    pc.a_addr = e; pc.b_addr = h; pc.c_addr = ge; pc.d_addr = gh; pc.e_addr = zn;
    pc.p0 = (u32)k.H; pc.mode = 0u; pc.f0 = k.eps;
    vk::dispatch(g_mp.ops, (u32)(2 * B), 1, 1, pc);
}

void mtp_in2(const MtpKernels& k, dptr e0, dptr h0, dptr e1, dptr h1, dptr ge, dptr gh, dptr zn) {
    mtp_in(k, e0, h0, ge, gh, zn, 1);
    mtp_in(k, e1, h1, ge, gh, zn + (u64)(2 * k.H) * sizeof(f32), 1);
}

void mtp_split(const MtpKernels& k, dptr x, dptr ga, dptr gs, dptr a, dptr s, int B) {
    g_mp.ensure();
    PushMtpOps pc{};
    pc.a_addr = x; pc.b_addr = ga; pc.c_addr = gs; pc.d_addr = a; pc.e_addr = s;
    pc.p0 = (u32)k.H; pc.p1 = (u32)B; pc.mode = 1u; pc.f0 = k.eps;
    vk::dispatch(g_mp.ops, (u32)B, 1, 1, pc);
}

void mtp_add_norm(const MtpKernels& k, dptr x, dptr a, dptr g, dptr r, dptr f) {
    g_mp.ensure();
    PushMtpOps pc{};
    pc.a_addr = x; pc.b_addr = a; pc.c_addr = g; pc.d_addr = r; pc.e_addr = f;
    pc.p0 = (u32)k.H; pc.mode = 2u; pc.f0 = k.eps;
    vk::dispatch(g_mp.ops, 1, 1, 1, pc);
}

void mtp_out(const MtpKernels& k, dptr routed, dptr shared, dptr r, dptr g, dptr m) {
    g_mp.ensure();
    PushMtpOps pc{};
    pc.a_addr = routed; pc.b_addr = shared; pc.c_addr = r; pc.d_addr = g; pc.e_addr = m;
    pc.p0 = (u32)k.H; pc.mode = 3u; pc.f0 = k.eps;
    vk::dispatch(g_mp.ops, 1, 1, 1, pc);
}

void mtp_route(const MtpKernels& k, dptr logits, dptr rbias, dptr rec, dptr list) {
    g_mp.ensure();
    MtpRouteCfg rc{};
    const size_t idx = (size_t)(uintptr_t)k.route;
    if (idx > 0) {
        std::lock_guard<std::mutex> lk(g_rc_mu);
        if (idx - 1 < g_rc_tbl.size()) rc = g_rc_tbl[idx - 1];
    }
    PushMtpOps pc{};
    pc.a_addr = logits; pc.b_addr = rbias; pc.c_addr = rec; pc.d_addr = list;
    pc.p0 = (u32)k.E; pc.p1 = (u32)k.K; pc.p2 = (u32)k.maxp; pc.p3 = (u32)k.max_b;
    pc.mode = 4u | (rc.score_space ? 256u : 0u);
    pc.f0 = rc.routed_scale;
    vk::dispatch(g_mp.ops, 1, 1, 1, pc);
}

void mtp_gate(const MtpKernels& k, dptr src, dptr dst, const MtpGate& g) {
    g_mp.ensure();
    PushMtpOps pc{};
    pc.a_addr = src;
    pc.b_addr = dst;
    pc.c_addr = g.bell_d;
    pc.d_addr = g.res_d;
    pc.p0 = (u32)k.H;
    pc.p1 = g.seq;
    pc.p2 = vk::rt().us_to_ticks((u32)std::max(1, g.limit_us));
    pc.mode = 5u;
    vk::dispatch(g_mp.ops, 1, 1, 1, pc);
}

// ================================================================================================ mtpx.h
void q2_encode(const f32* w, int rows, int cols, u8* out) {
    NC_CHECK(cols >= 32 && (cols % 32) == 0, "q2_encode: %d columns", cols);
    const size_t nb = (size_t)rows * (size_t)(cols / 32);
    u8* sc = out + 8 * nb;
    for (size_t b = 0; b < nb; ++b, w += 32) {
        f32 a[32], ss = 0.0f;
        for (int i = 0; i < 32; ++i) { a[i] = std::fabs(w[i]); ss += a[i] * a[i]; }
        u32 code[2] = {0u, 0u};
        u8 q = 0;
        if (ss > 0.0f) {
            const f32 lo = 0.27f * std::sqrt(ss / 32.0f);
            u32 v;
            memcpy(&v, &lo, 4);
            const int q0 = (int)(v >> 20) - (int)kScaleBase;
            f32 best = INFINITY, unit = 0.0f;
            for (int k = 0; k < 12; ++k) {
                const int c = std::max(0, std::min(255, q0 + k));
                const u32 bits = ((u32)c + kScaleBase) << 20;
                f32 d, e = 0.0f;
                memcpy(&d, &bits, 4);
                for (int i = 0; i < 32; ++i) {
                    const f32 x = a[i] - d, y = a[i] - 3.0f * d;
                    e += std::min(x * x, y * y);
                }
                if (e < best) { best = e; unit = d; q = (u8)c; }
            }
            for (int i = 0; i < 32; ++i) {
                code[0] |= (u32)std::signbit(w[i]) << i;
                code[1] |= (u32)(a[i] > 2.0f * unit) << i;
            }
        }
        memcpy(out + 8 * b, code, 8);
        sc[b] = q;
    }
}

DraftExperts dx_create(int L, int H, int n, int K, int maxp, int max_b) {
    NC_CHECK(L >= 32 && H >= 32 && (L % 32) == 0 && (H % 32) == 0 && L <= 32768 && H <= 32768 && n >= 1 && K >= 1 && maxp >= K,
             "dx_create: L=%d H=%d n=%d K=%d maxp=%d", L, H, n, K, maxp);
    g_mp.ensure();
    DraftExperts d;
    d.L = L; d.H = H; d.n = n; d.K = K;
    d.rec = (q2_bytes(H, L) + q2_bytes(L, H) + 255ull) & ~255ull;
    d.mem = alloc(d.rec * (size_t)n);
    d.g   = alloc_n<f32>((size_t)K * (size_t)H);
    d.p1  = (Fn)(uintptr_t)maxp;
    d.p2  = (Fn)(uintptr_t)max_b;
    return d;
}

void dx_free(DraftExperts& d) {
    if (d.mem) release(d.mem);
    if (d.g)   release(d.g);
    d = DraftExperts();
}

void dx_run(const DraftExperts& d, dptr list, dptr r, dptr z, f32 clamp) {
    g_mp.ensure();
    PushMtpQ2 pc{};
    pc.list_addr = list;
    pc.r_addr    = r;
    pc.g_addr    = d.g;
    pc.z_addr    = z;
    pc.L         = (u32)d.L;
    pc.H         = (u32)d.H;
    pc.maxp      = (u32)(uintptr_t)d.p1;
    pc.maxb      = (u32)(uintptr_t)d.p2;
    pc.phase     = 0u;
    pc.clamp_val = clamp;
    vk::dispatch(g_mp.q2, ((u32)d.H + 7u) / 8u, (u32)d.K, 1, pc);

    pc.phase = 1u;
    vk::dispatch(g_mp.q2, ((u32)d.L + 3u) / 4u, 1, 1, pc);
}

} // namespace nc::gpu
