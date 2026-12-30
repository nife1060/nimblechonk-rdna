// vk_gdp.cpp — Vulkan 1.4 RDNA 3/4 implementation of gdp.h (Gated DeltaProduct linear attention).
#include "gdp.h"
#include "vk_runtime.h"

#include "spv/gdp_step.spv.h"

#include <algorithm>
#include <cstring>

namespace nc::gpu {
namespace {

struct GdpPipes {
    vk::VkPipeline step_gen = vk::VK_NULL_H;
    vk::VkPipeline step_r2  = vk::VK_NULL_H;
    vk::VkPipeline step_r3  = vk::VK_NULL_H;
    vk::VkPipeline get(u32 dv, u32 dk, u32 R) {
        auto make = [&](vk::VkPipeline& p, u32 spec_r) {
            if (!p) {
                vk::VkSpecializationMapEntry me{0u, 0u, sizeof(u32)};
                vk::VkSpecializationInfo si{1u, &me, sizeof(u32), &spec_r};
                p = vk::rt().create_pipeline(spv_gdp_step, sizeof(spv_gdp_step), 64, &si);
            }
            return p;
        };
        if (dv == 64u && dk == 128u && R == 3u) return make(step_r3, 3u);
        if (dv == 64u && dk == 128u && R == 2u) return make(step_r2, 2u);
        return make(step_gen, 0u);
    }
    void ensure() { get(64u, 128u, 3u); }
};
static GdpPipes g_gp;

struct PushGdp {
    u64 qkvg_addr;
    u64 db_addr;
    u64 y_addr;
    u64 S_addr;
    u64 hist_addr;
    u64 conv_addr;
    u64 negA_addr;
    u64 dtb_addr;
    u64 onorm_addr;
    u64 run_if_addr;
    u64 snap_S_addr;
    u64 snap_H_addr;
    u64 snap_stride;
    u32 H;
    u32 dk;
    u32 dv;
    u32 R;
    u32 W;
    u32 B;
    u32 qstr;
    u32 dstr;
    u32 mode;
    f32 eps;
};

static GdpPrefillProfile g_pf_prof{};
static bool g_pf_prof_on = false;

} // namespace

struct GdpCore {
    GdpDims dims{};
    dptr S = 0;       // [H][dv][dk] fp32
    dptr hist = 0;    // [C][W-1] fp32
    dptr conv = 0;    // [C][W] fp32
    dptr negA = 0;    // [H] fp32
    dptr dtb = 0;     // [H] fp32
    dptr onorm = 0;   // [H*dv] fp32
    size_t S_floats = 0;
    size_t hist_floats = 0;
};

GdpCore* gdp_create_geo(const GdpDims& d, const std::vector<f32>& conv, const std::vector<f32>& negA,
                        const std::vector<f32>& dt_bias, const std::vector<f32>& onorm, int, int) {
    NC_CHECK(d.heads >= 1 && d.dk >= 1 && d.dk <= 256 && d.dv >= 1 && d.dv <= 256 && d.r >= 1 && d.r <= 4 && d.conv >= 1 && d.conv <= 4,
             "gdp_create: unsupported dims H=%d dk=%d dv=%d R=%d W=%d", d.heads, d.dk, d.dv, d.r, d.conv);
    g_gp.ensure();

    auto* c = new GdpCore();
    c->dims = d;
    c->S_floats = (size_t)d.heads * (size_t)d.dv * (size_t)d.dk;
    c->hist_floats = (size_t)d.channels() * (size_t)(d.conv - 1);

    c->S = alloc(c->S_floats * sizeof(f32));
    c->hist = alloc(std::max<size_t>(c->hist_floats, 1) * sizeof(f32));
    c->conv = upload_new(conv);
    c->negA = upload_new(negA);
    c->dtb = upload_new(dt_bias);
    c->onorm = upload_new(onorm);
    gdp_reset(c);
    return c;
}

GdpCore* gdp_create(const GdpDims& d, const std::vector<f32>& conv, const std::vector<f32>& negA,
                    const std::vector<f32>& dt_bias, const std::vector<f32>& onorm) {
    return gdp_create_geo(d, conv, negA, dt_bias, onorm, 0, 0);
}

void gdp_destroy(GdpCore* c) {
    if (!c) return;
    release(c->S);
    release(c->hist);
    release(c->conv);
    release(c->negA);
    release(c->dtb);
    release(c->onorm);
    delete c;
}

void gdp_reset(GdpCore* c) {
    if (!c) return;
    fill8(c->S, 0, c->S_floats * sizeof(f32));
    if (c->hist_floats > 0) fill8(c->hist, 0, c->hist_floats * sizeof(f32));
}

static void dispatch_gdp(GdpCore* c, dptr qkvg, dptr db, dptr y, int B, int qstr, int dstr,
                         u32 mode, dptr snap_S, dptr snap_H, u64 snap_stride) {
    NC_CHECK(c && B >= 1, "gdp_step: invalid B=%d", B);
    g_gp.ensure();
    const auto& d = c->dims;
    PushGdp pc{};
    pc.qkvg_addr = qkvg;
    pc.db_addr = db;
    pc.y_addr = y;
    pc.S_addr = c->S;
    pc.hist_addr = c->hist;
    pc.conv_addr = c->conv;
    pc.negA_addr = c->negA;
    pc.dtb_addr = c->dtb;
    pc.onorm_addr = c->onorm;
    pc.run_if_addr = run_if();
    pc.snap_S_addr = snap_S;
    pc.snap_H_addr = snap_H;
    pc.snap_stride = snap_stride;
    pc.H = (u32)d.heads;
    pc.dk = (u32)d.dk;
    pc.dv = (u32)d.dv;
    pc.R = (u32)d.r;
    pc.W = (u32)d.conv;
    pc.B = (u32)B;
    pc.qstr = (u32)qstr;
    pc.dstr = (u32)dstr;
    pc.mode = mode;
    pc.eps = d.norm_eps;
    vk::dispatch(g_gp.get(pc.dv, pc.dk, pc.R), (u32)d.heads, 1, 1, pc);
}

void gdp_step(GdpCore* c, dptr qkvg, dptr db, dptr y, int B) {
    dispatch_gdp(c, qkvg, db, y, B, c->dims.qkvg_cols(), c->dims.db_cols(), 0u, 0, 0, 0);
}

void gdp_step_pair(GdpCore* c, dptr qkvg, dptr db, dptr y, int qkvg_stride, int db_stride, dptr S0, dptr hist0) {
    dispatch_gdp(c, qkvg, db, y, 2, qkvg_stride, db_stride, 1u, S0, hist0, 0);
}

void gdp_step_rows(GdpCore* c, dptr qkvg, dptr db, dptr y, int B, int qkvg_stride, int db_stride,
                   dptr snap_base, size_t snap_stride_floats) {
    dispatch_gdp(c, qkvg, db, y, B, qkvg_stride, db_stride, 2u, snap_base, 0, (u64)snap_stride_floats);
}

const GdpDims& gdp_dims(const GdpCore* c) { return c->dims; }
dptr gdp_S(GdpCore* c) { return c->S; }
dptr gdp_hist(GdpCore* c) { return c->hist; }
size_t gdp_state_floats(const GdpCore* c) { return c->S_floats + c->hist_floats; }

void gdp_save(GdpCore* c, dptr dst) {
    copy(dst, c->S, c->S_floats * sizeof(f32));
    if (c->hist_floats > 0) copy(dst + c->S_floats * sizeof(f32), c->hist, c->hist_floats * sizeof(f32));
}

void gdp_load(GdpCore* c, dptr src) {
    copy(c->S, src, c->S_floats * sizeof(f32));
    if (c->hist_floats > 0) copy(c->hist, src + c->S_floats * sizeof(f32), c->hist_floats * sizeof(f32));
}

// Prefill: chunks of up to 256 tokens per dispatch (exact same arithmetic as gdp_step; Phase 3 adds fused prep/scan)
size_t gdp_prefill_bytes_per_token(const GdpCore* c) {
    return (size_t)c->dims.heads * 1024u * sizeof(f32);
}

void gdp_prefill(GdpCore* c, dptr qkvg, dptr db, dptr y, int M, dptr, size_t) {
    const int chunk = 1024;
    const size_t qstr = (size_t)c->dims.qkvg_cols();
    const size_t dstr = (size_t)c->dims.db_cols();
    const size_t ystr = (size_t)c->dims.out_cols();
    for (int pos = 0; pos < M; pos += chunk) {
        int take = std::min(chunk, M - pos);
        dispatch_gdp(c,
                     qkvg + (dptr)((size_t)pos * qstr * sizeof(f32)),
                     db   + (dptr)((size_t)pos * dstr * sizeof(f32)),
                     y    + (dptr)((size_t)pos * ystr * sizeof(f32)),
                     take, (int)qstr, (int)dstr, 0u, 0, 0, 0);
        if (g_pf_prof_on) g_pf_prof.chunks++;
    }
}

void gdp_prefill(GdpCore* c, dptr qkvg, dptr db, dptr y, int M) {
    gdp_prefill(c, qkvg, db, y, M, 0, 0);
}

void gdp_prefill_release_scratch() {}
void gdp_prefill_tune(int, int, int) {}
int  gdp_prefill_variant(GdpCore*) { return 1; }
void gdp_prefill_profile(bool on) { g_pf_prof_on = on; if (on) g_pf_prof = {}; }
GdpPrefillProfile gdp_prefill_profile_read() { return g_pf_prof; }

} // namespace nc::gpu
