// vk_small.cpp — Vulkan 1.4 RDNA 3/4 implementation of small.h (doorbell moeg/moec,
// zero-copy to_host/signal_host, fused residual_n/streams_init_read, logits_cand/argmax).
#include "small.h"
#include "vk_runtime.h"

#include "spv/small_resn.spv.h"
#include "spv/small_add_rmsnorm.spv.h"
#include "spv/small_moes.spv.h"
#include "spv/small_host.spv.h"
#include "spv/small_cand.spv.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nc::gpu {
namespace {

struct SmallPipes {
    vk::VkPipeline resn = vk::VK_NULL_H;
    vk::VkPipeline addn = vk::VK_NULL_H;
    vk::VkPipeline moes = vk::VK_NULL_H;
    vk::VkPipeline host = vk::VK_NULL_H;
    vk::VkPipeline cand = vk::VK_NULL_H;

    // Reusable small ring buffer in host-mapped coherent memory for moe_sum args {mask, w[32]}
    // (64 slots x 8 rows x 144 bytes = ~73 KB, eliminates any upload sync inside moe_sum_rmsnorm!)
    static constexpr int kArgSlots = 64;
    static constexpr size_t kSlotBytes = 8 * 36 * sizeof(u32);
    u32* arg_ring_h = nullptr;
    dptr arg_ring_d = 0;
    int arg_slot = 0;

    void ensure() {
        if (resn) return;
        auto& r = vk::rt();
        resn = r.create_pipeline(spv_small_resn, sizeof(spv_small_resn), 64);
        addn = r.create_pipeline(spv_small_add_rmsnorm, sizeof(spv_small_add_rmsnorm), 64);
        moes = r.create_pipeline(spv_small_moes, sizeof(spv_small_moes), 64);
        host = r.create_pipeline(spv_small_host, sizeof(spv_small_host), 64);
        cand = r.create_pipeline(spv_small_cand, sizeof(spv_small_cand), 64);
        arg_ring_h = (u32*)alloc_mapped((size_t)kArgSlots * kSlotBytes, &arg_ring_d, false);
    }

    dptr push_moe_args(int B, const u32* masks, const f32* w_flat, int w_stride, int k) {
        ensure();
        const int s = arg_slot;
        arg_slot = (arg_slot + 1) % kArgSlots;
        u8* dst_h = (u8*)arg_ring_h + (size_t)s * kSlotBytes;
        for (int b = 0; b < B; ++b) {
            u32* row = (u32*)(dst_h + (size_t)b * 36 * sizeof(u32));
            row[0] = masks[b];
            for (int i = 0; i < k; ++i) {
                u32 bits = 0;
                memcpy(&bits, &w_flat[b * w_stride + i], 4);
                row[1 + i] = bits;
            }
        }
        return arg_ring_d + (dptr)s * (dptr)kSlotBytes;
    }
};

static SmallPipes g_sp;

struct PushResn {
    u64 S_addr;
    u64 u_addr;
    u64 u2_addr;
    u64 e_addr;
    u64 run_if_addr;
    u64 out_addr[4];
    u64 gain_addr[4];
    u64 pad_align16; // std430 aligns vec4 r0 to 16-byte boundary (offset 112)
    f32 r0[4];
    f32 r1[4];
    f32 r2[4];
    f32 r3[4];
    f32 rh[4];
    u32 H;
    u32 flags;
    u32 pad0;
    u32 pad1;
};

struct PushAddn {
    u64 a_addr;
    u64 b_addr;
    u64 gain_addr;
    u64 z_addr;
    u64 y_addr;
    u32 n;
    u32 mode;
    f32 eps_or_clamp;
    u32 pad;
};

struct PushMoes {
    u64 yg_addr;
    u64 yc_addr;
    u64 args_addr;
    u64 gain_addr;
    u64 z_addr;
    u64 y_addr;
    u64 bell_addr;
    u64 run_addr;
    u64 res_addr;
    u64 spin_addr;
    u32 n;
    u32 k;
    u32 B;
    u32 want;
    u32 limit_ticks;
    u32 flags;
    f32 eps;
    f32 inv_mhz;
};

struct PushHost {
    u64 src_addr;
    u64 dst_addr;
    u64 flag_addr;
    u64 run_if_addr;
    u32 n;
    u32 seq;
    u32 mode;
    u32 pad;
};

struct PushCand {
    u64 x_addr;
    u64 buf1_addr;
    u64 buf2_addr;
    u64 stage_addr;
    u64 out_addr;
    u32 n;
    u32 G;
    u32 cap;
    u32 mode;
    f32 delta;
    u32 pad0;
    u32 pad1;
};

void dispatch_resn(dptr S, dptr u, dptr u2, dptr e, int B, int H,
                   const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps, bool is_init) {
    NC_CHECK(B >= 1 && H >= 1 && H <= 65536, "resn: invalid B=%d H=%d", B, H);
    NC_CHECK(n_reads >= 0 && n_reads <= 4, "resn: invalid n_reads=%d", n_reads);
    g_sp.ensure();

    u32 nu = 0;
    if (!is_init) {
        if (u != 0 && u2 != 0) nu = 2;
        else if (u != 0 || u2 != 0) {
            nu = 1;
            if (u == 0) { u = u2; u2 = 0; }
        }
    }

    PushResn pc{};
    pc.S_addr = S;
    pc.u_addr = u;
    pc.u2_addr = u2;
    pc.e_addr = e;
    pc.run_if_addr = (is_init || nu > 0) ? run_if() : 0;
    for (int r = 0; r < n_reads; ++r) {
        pc.out_addr[r] = reads[r].out;
        pc.gain_addr[r] = reads[r].gain;
    }
    if (n_reads >= 1) { pc.r0[0] = reads[0].r[0]; pc.r0[1] = reads[0].r[1]; pc.r0[2] = reads[0].r[2]; }
    if (n_reads >= 2) { pc.r1[0] = reads[1].r[0]; pc.r1[1] = reads[1].r[1]; pc.r1[2] = reads[1].r[2]; }
    if (n_reads >= 3) { pc.r2[0] = reads[2].r[0]; pc.r2[1] = reads[2].r[1]; pc.r2[2] = reads[2].r[2]; }
    if (n_reads >= 4) { pc.r3[0] = reads[3].r[0]; pc.r3[1] = reads[3].r[1]; pc.r3[2] = reads[3].r[2]; }
    if (nu > 0 && w && rho) {
        pc.r0[3] = w[0]; pc.r1[3] = w[1]; pc.r2[3] = w[2];
        pc.r3[3] = rho[0]; pc.rh[0] = rho[1]; pc.rh[1] = rho[2];
    }
    pc.rh[2] = eps;
    pc.H = (u32)H;
    pc.flags = (is_init ? 1u : 0u) | (nu << 1u) | ((u32)n_reads << 3u);

    vk::dispatch(g_sp.resn, (u32)B, 1, 1, pc);
}

} // namespace

// Shared helpers exposed internally for vk_linear.cpp & vk_attn.cpp
void vk_internal_dispatch_resn(dptr S, dptr u, dptr u2, dptr e, int B, int H,
                               const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps, bool is_init) {
    dispatch_resn(S, u, u2, e, B, H, w, rho, reads, n_reads, eps, is_init);
}

void vk_internal_dispatch_addn(dptr a, dptr b, dptr gain, dptr z, dptr y, int B, int n, u32 mode, f32 eps_or_clamp) {
    g_sp.ensure();
    PushAddn pc{a, b, gain, z, y, (u32)n, mode, eps_or_clamp, 0};
    u32 gx = (mode == 1u || mode == 2u) ? (((u32)n + 255u) / 256u) : (u32)B;
    vk::dispatch(g_sp.addn, gx, 1, 1, pc);
}

void add_rmsnorm(dptr a, dptr b, dptr gain, dptr z_out, dptr y, int B, int n, f32 eps) {
    NC_CHECK(B >= 1 && B <= 8 && n >= 1 && n <= 65536, "add_rmsnorm: B=%d n=%d", B, n);
    vk_internal_dispatch_addn(a, b, gain, z_out, y, B, n, 0u, eps);
}

void moe_sum_rmsnorm(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps) {
    NC_CHECK(k >= 0 && k <= 32 && n >= 1 && n <= 65536, "moe_sum_rmsnorm: k=%d n=%d", k, n);
    g_sp.ensure();
    dptr args_d = g_sp.push_moe_args(1, &gpu_mask, w, k, k);
    PushMoes pc{};
    pc.yg_addr = yg;
    pc.yc_addr = yc;
    pc.args_addr = args_d;
    pc.gain_addr = gain;
    pc.z_addr = z_out;
    pc.y_addr = y;
    pc.n = (u32)n;
    pc.k = (u32)k;
    pc.B = 1u;
    pc.flags = 0u;
    pc.eps = eps;
    vk::dispatch(g_sp.moes, 1, 1, 1, pc);
}

void moe_sum_rmsnorm_gated(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps,
                           const Bell& bell, u32 want, dptr spin) {
    NC_CHECK(k >= 0 && k <= 32 && n >= 1 && n <= 65536, "moe_sum_rmsnorm_gated: k=%d n=%d", k, n);
    g_sp.ensure();
    dptr args_d = g_sp.push_moe_args(1, &gpu_mask, w, k, k);
    PushMoes pc{};
    pc.yg_addr = yg;
    pc.yc_addr = yc;
    pc.args_addr = args_d;
    pc.gain_addr = gain;
    pc.z_addr = z_out;
    pc.y_addr = y;
    pc.bell_addr = bell.bell_d;
    pc.run_addr = bell.run_d;
    pc.res_addr = bell.res_d;
    pc.spin_addr = spin;
    pc.n = (u32)n;
    pc.k = (u32)k;
    pc.B = 1u;
    pc.want = want;
    pc.limit_ticks = vk::rt().us_to_ticks(bell.limit_us);
    pc.flags = 1u;
    pc.eps = eps;
    pc.inv_mhz = (f32)(1.0 / vk::rt().gpu_clock_mhz());
    vk::dispatch(g_sp.moes, 1, 1, 1, pc);
}

void moe_sum_rmsnorm_chained(dptr yg, dptr yc, dptr args_d, int k, dptr gain, dptr y, int n, f32 eps,
                             const Bell& bell, u32 want, dptr spin) {
    NC_CHECK(k >= 1 && k <= 16 && n >= 1 && n <= 65536, "moe_sum_rmsnorm_chained: k=%d n=%d", k, n);
    g_sp.ensure();
    PushMoes pc{};
    pc.yg_addr = yg;
    pc.yc_addr = yc;
    pc.args_addr = args_d;
    pc.gain_addr = gain;
    pc.y_addr = y;
    pc.bell_addr = bell.bell_d;
    pc.run_addr = bell.run_d;
    pc.res_addr = bell.res_d;
    pc.spin_addr = spin;
    pc.n = (u32)n;
    pc.k = (u32)k;
    pc.B = 1u;
    pc.want = want;
    pc.limit_ticks = vk::rt().us_to_ticks(bell.limit_us);
    pc.flags = 2u;
    pc.eps = eps;
    pc.inv_mhz = (f32)(1.0 / vk::rt().gpu_clock_mhz());
    vk::dispatch(g_sp.moes, 1, 1, 1, pc);
}

void moe_sum_rmsnorm_chained_prepare(int, int) { g_sp.ensure(); }

void moe_sum_rmsnorm_pair(dptr yg, dptr yc, const u32* gpu_mask, const f32* w, int k, dptr gain, dptr y, int n, f32 eps,
                          const Bell* bell, u32 want, dptr spin) {
    NC_CHECK(k >= 1 && k <= 32 && n >= 1 && n <= 65536, "moe_sum_rmsnorm_pair: k=%d n=%d", k, n);
    g_sp.ensure();
    dptr args_d = g_sp.push_moe_args(2, gpu_mask, w, k, k);
    PushMoes pc{};
    pc.yg_addr = yg;
    pc.yc_addr = yc;
    pc.args_addr = args_d;
    pc.gain_addr = gain;
    pc.y_addr = y;
    if (bell) {
        pc.bell_addr = bell->bell_d;
        pc.run_addr = bell->run_d;
        pc.res_addr = bell->res_d;
        pc.limit_ticks = vk::rt().us_to_ticks(bell->limit_us);
        pc.flags = 1u;
    }
    pc.spin_addr = spin;
    pc.n = (u32)n;
    pc.k = (u32)k;
    pc.B = 2u;
    pc.want = want;
    pc.eps = eps;
    pc.inv_mhz = (f32)(1.0 / vk::rt().gpu_clock_mhz());
    vk::dispatch(g_sp.moes, 1, 1, 1, pc);
}

void moe_sum_rmsnorm_rows(dptr yg, dptr yc, int B, const u32* gpu_mask, const f32 (*w)[32], int k, dptr gain, dptr y, int n, f32 eps,
                          const Bell* bell, u32 want, dptr spin) {
    NC_CHECK(B >= 1 && B <= 8 && k >= 1 && k <= 32 && n >= 1 && n <= 65536, "moe_sum_rmsnorm_rows: B=%d k=%d n=%d", B, k, n);
    g_sp.ensure();
    dptr args_d = g_sp.push_moe_args(B, gpu_mask, &w[0][0], 32, k);
    PushMoes pc{};
    pc.yg_addr = yg;
    pc.yc_addr = yc;
    pc.args_addr = args_d;
    pc.gain_addr = gain;
    pc.y_addr = y;
    if (bell) {
        pc.bell_addr = bell->bell_d;
        pc.run_addr = bell->run_d;
        pc.res_addr = bell->res_d;
        pc.limit_ticks = vk::rt().us_to_ticks(bell->limit_us);
        pc.flags = 1u;
    }
    pc.spin_addr = spin;
    pc.n = (u32)n;
    pc.k = (u32)k;
    pc.B = (u32)B;
    pc.want = want;
    pc.eps = eps;
    pc.inv_mhz = (f32)(1.0 / vk::rt().gpu_clock_mhz());
    vk::dispatch(g_sp.moes, 1, 1, 1, pc);
}

void streams_init_read(dptr S, dptr e, int B, int H, const Read* reads, int n_reads, f32 eps) {
    dispatch_resn(S, 0, 0, e, B, H, nullptr, nullptr, reads, n_reads, eps, true);
}

void residual_n(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps) {
    dispatch_resn(S, u, u2, 0, B, H, w, rho, reads, n_reads, eps, false);
}

void to_host(dptr src, dptr dst_dev, int n, dptr flag_dev, u32 seq) {
    NC_CHECK(n >= 1 && n <= (1 << 20), "to_host: invalid n=%d", n);
    g_sp.ensure();
    PushHost pc{src, dst_dev, flag_dev, run_if(), (u32)n, seq, 0u, 0u};
    vk::dispatch(g_sp.host, 1, 1, 1, pc);
}

void signal_host(dptr flag_dev, u32 seq) {
    g_sp.ensure();
    PushHost pc{0, 0, flag_dev, 0, 0, seq, 1u, 0u};
    vk::dispatch(g_sp.host, 1, 1, 1, pc);
}

void copy_floats(dptr src, dptr dst, int n) {
    if (n <= 0) return;
    g_sp.ensure();
    PushHost pc{src, dst, 0, 0, (u32)n, 0, 2u, 0u};
    vk::dispatch(g_sp.host, ((u32)n + 255u) / 256u, 1, 1, pc);
}

void nop_kernels(int n) {
    if (n <= 0) return;
    g_sp.ensure();
    PushHost pc{0, 0, 0, 0, 0, 0, 3u, 0u};
    for (int i = 0; i < n; ++i) vk::dispatch(g_sp.host, 1, 1, 1, pc);
}

void read_aside(const L2Range*, int, bool, int, int) {}

// Hint 4-bit routing helper (optional lookahead acceleration; false disables cleanly until needed)
size_t hint_bytes(int, int) { return 0; }
bool hint_pack(const HostMat&, int, std::vector<u8>&) { return false; }
void hint_mv(dptr, int, int, dptr, dptr, int) { die("hint_mv not enabled"); }
void hint_prepare(int) {}

// ---- Candidate selection & argmax ----
static u32 cand_G(int n) { return (u32)((n + 2047) / 2048); }

size_t cand_scratch_bytes(int n) {
    const size_t G = cand_G(n);
    const size_t pmax_sz = (G * 4 + 255) & ~size_t(255);
    const size_t cnt_sz  = (G * 4 + 255) & ~size_t(255);
    const size_t stg_sz  = (G * 2048 * 8 + 255) & ~size_t(255);
    return pmax_sz + cnt_sz + stg_sz;
}

size_t cand_out_bytes(int cap) {
    return 16 + (size_t)std::max(0, cap) * 8;
}

void logits_cand(dptr x, int n, f32 delta, dptr scratch, dptr out, int cap) {
    NC_CHECK(n >= 1 && n <= (1 << 24), "logits_cand: n=%d", n);
    g_sp.ensure();
    const u32 G = cand_G(n);
    const size_t pmax_sz = ((size_t)G * 4 + 255) & ~size_t(255);
    const size_t cnt_sz  = ((size_t)G * 4 + 255) & ~size_t(255);
    const dptr pmax_d = scratch;
    const dptr cnt_d  = scratch + pmax_sz;
    const dptr stg_d  = cnt_d + cnt_sz;

    PushCand pc{x, pmax_d, cnt_d, stg_d, out, (u32)n, G, (u32)cap, 0u, delta, 0, 0};
    vk::dispatch(g_sp.cand, G, 1, 1, pc); // mode 0: cmax
    pc.mode = 1u;
    vk::dispatch(g_sp.cand, G, 1, 1, pc); // mode 1: ccomp
    pc.mode = 2u;
    vk::dispatch(g_sp.cand, G, 1, 1, pc); // mode 2: cgather
}

void logits_argmax_rows(dptr x, int B, int n, dptr scratch, dptr out_pairs) {
    NC_CHECK(B >= 1 && n >= 1, "logits_argmax_rows: B=%d n=%d", B, n);
    g_sp.ensure();
    const u32 G = cand_G(n);
    const size_t pv_sz = ((size_t)B * G * 4 + 255) & ~size_t(255);
    const dptr pv_d = scratch;
    const dptr pi_d = scratch + pv_sz;

    PushCand pc{x, pv_d, pi_d, 0, out_pairs, (u32)n, G, 0, 3u, 0.0f, 0, 0};
    vk::dispatch(g_sp.cand, G, (u32)B, 1, pc); // mode 3: argmax_s1
    pc.mode = 4u;
    vk::dispatch(g_sp.cand, (u32)B, 1, 1, pc); // mode 4: argmax_s2
}

} // namespace nc::gpu
