// vk_attn.cpp — Vulkan 1.4 RDNA 3/4 implementation of attn.h (MQA Softmax Attention + DSA Indexer).
// Supports FP32 caches, FP8 E4M3+E8M0 caches (AttOpts::fp8), zero-copy pinned DDR5 K/V (AttOpts::host_kv),
// progressive on-demand KV growth (AttOpts::grow, saving ~2.5 GiB VRAM at 512K max_ctx for +750 expert slots),
// DuoAttention Sink+Window compaction (attn_compact_window), and session export/import.
#include "vk_attn_internal.h"

#include "spv/attn_append.spv.h"
#include "spv/attn_score.spv.h"
#include "spv/attn_select.spv.h"
#include "spv/attn_flash.spv.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nc::gpu {

void vk_internal_dispatch_addn(dptr a, dptr b, dptr gain, dptr z, dptr y, int B, int n, u32 mode, f32 eps_or_clamp);

namespace {

static constexpr int kGrowChunk = 4096;

struct AttnPipes {
    vk::VkPipeline append = vk::VK_NULL_H;
    vk::VkPipeline score  = vk::VK_NULL_H;
    vk::VkPipeline select = vk::VK_NULL_H;
    vk::VkPipeline flash  = vk::VK_NULL_H;

    void ensure() {
        if (append) return;
        auto& r = vk::rt();
        append = r.create_pipeline(spv_attn_append, sizeof(spv_attn_append), 64);
        score  = r.create_pipeline(spv_attn_score, sizeof(spv_attn_score), 64);
        select = r.create_pipeline(spv_attn_select, sizeof(spv_attn_select), 64);
        flash  = r.create_pipeline(spv_attn_flash, sizeof(spv_attn_flash), 64);
    }
};
static AttnPipes g_ap;

static bool (*g_alloc_hook)(size_t, void*) = nullptr;
static void* g_alloc_hook_ctx = nullptr;
static size_t g_alloc_headroom = 0;

struct PushAppend {
    u64 qkv_addr;
    u64 ikw_addr;
    u64 kn_w_addr;
    u64 kn_b_addr;
    u64 dst_K_addr;
    u64 dst_V_addr;
    u64 dst_IK_addr;
    u32 heads;
    u32 hd;
    u32 id;
    u32 ih;
    u32 pos0;
    u32 kv8_stride;
    u32 ik8_stride;
    u32 fp8;
    f32 idx_eps;
};

struct PushScore {
    u64 iq_addr;
    u64 ikw_addr;
    u64 ik_addr;
    u64 scores_addr;
    u32 id;
    u32 ih;
    u32 pos0;
    u32 max_ctx;
    u32 ik8_stride;
    u32 fp8;
    u32 pad0;
    u32 pad1;
};

struct PushSelect {
    u64 scores_addr;
    u64 sel_addr;
    u32 pos0;
    u32 max_ctx;
    u32 topk;
    u32 pad;
};

struct PushFlash {
    u64 qkv_addr;
    u64 K_addr;
    u64 V_addr;
    u64 sel_addr;
    u64 part_addr;
    u64 out_addr;
    u32 heads;
    u32 hd;
    u32 pos0;
    u32 topk;
    u32 nblk;
    u32 J;
    u32 kv8_stride;
    u32 fp8;
    u32 mode;
    u32 pad;
};

static int round_cap(int need, int max_ctx) {
    if (need <= 0) need = 1;
    int c = ((need + kGrowChunk - 1) / kGrowChunk) * kGrowChunk;
    return std::min(max_ctx, std::max(kGrowChunk, c));
}

static size_t cache_vram_bytes_for(const AttCore* a, int cap) {
    const auto& d = a->dims;
    size_t vram = 0;
    if (a->opts.fp8) {
        const size_t kv_b = (size_t)cap * (size_t)a->kv8_stride;
        const size_t ik_b = (size_t)cap * (size_t)a->ik8_stride;
        vram = a->opts.host_kv ? ik_b : (kv_b + ik_b);
    } else {
        vram = (size_t)cap * (size_t)(2 * d.head_dim + d.idx_dim) * sizeof(f32);
    }
    return vram;
}

static bool resize_core(AttCore* a, int new_cap, std::string* err) {
    if (new_cap == a->cap) return true;
    NC_CHECK(new_cap >= a->len && new_cap <= a->max_ctx, "attn resize_core: bad new_cap=%d len=%d max=%d", new_cap, a->len, a->max_ctx);

    const auto& d = a->dims;
    const size_t new_vram = cache_vram_bytes_for(a, new_cap);
    const size_t new_sc   = 8ull * (size_t)new_cap * sizeof(f32);
    const size_t need_peak = new_vram + new_sc;

    if (new_cap > a->cap && g_alloc_hook) {
        const size_t fr = mem_free();
        if (fr < need_peak + g_alloc_headroom) {
            if (!g_alloc_hook(need_peak + g_alloc_headroom - fr, g_alloc_hook_ctx)) {
                if (err) *err = strf("VRAM alloc hook declined %zu bytes for KV growth to %d tokens", need_peak, new_cap);
                return false;
            }
        }
    }

    sync();

    if (a->opts.fp8) {
        const size_t kv_b = (size_t)new_cap * (size_t)a->kv8_stride;
        const size_t ik_b = (size_t)new_cap * (size_t)a->ik8_stride;
        dptr n_kv8 = 0, n_ik8 = 0;
        void* n_kv8_host = nullptr;
        if (a->opts.host_kv) {
            n_kv8_host = alloc_mapped(kv_b, &n_kv8, false);
            n_ik8 = try_alloc(ik_b);
            if (!n_ik8) { free_pinned(n_kv8_host); if (err) *err = "OOM growing IK8"; return false; }
        } else {
            n_kv8 = try_alloc(kv_b);
            n_ik8 = n_kv8 ? try_alloc(ik_b) : 0;
            if (!n_kv8 || !n_ik8) {
                if (n_kv8) release(n_kv8);
                if (n_ik8) release(n_ik8);
                if (err) *err = "OOM growing FP8 KV cache";
                return false;
            }
        }
        dptr n_sc = try_alloc(new_sc);
        if (!n_sc) {
            if (n_kv8_host) free_pinned(n_kv8_host); else release(n_kv8);
            release(n_ik8);
            if (err) *err = "OOM growing scores buffer";
            return false;
        }
        if (a->len > 0) {
            if (a->opts.host_kv) memcpy(n_kv8_host, a->KV8_host, (size_t)a->len * (size_t)a->kv8_stride);
            else copy(n_kv8, a->KV8, (size_t)a->len * (size_t)a->kv8_stride);
            copy(n_ik8, a->IK8, (size_t)a->len * (size_t)a->ik8_stride);
            sync();
        }
        if (a->KV8_host) free_pinned(a->KV8_host); else if (a->KV8) release(a->KV8);
        if (a->IK8) release(a->IK8);
        if (a->scores) release(a->scores);
        a->KV8 = n_kv8; a->KV8_host = n_kv8_host; a->IK8 = n_ik8; a->scores = n_sc;
        a->bytes_committed = new_vram;
    } else {
        const size_t kv_b = (size_t)new_cap * (size_t)d.head_dim * sizeof(f32);
        const size_t ik_b = (size_t)new_cap * (size_t)d.idx_dim * sizeof(f32);
        dptr n_K = try_alloc(kv_b);
        dptr n_V = n_K ? try_alloc(kv_b) : 0;
        dptr n_IK = n_V ? try_alloc(ik_b) : 0;
        dptr n_sc = n_IK ? try_alloc(new_sc) : 0;
        if (!n_sc) {
            if (n_K) release(n_K); if (n_V) release(n_V); if (n_IK) release(n_IK);
            if (err) *err = "OOM growing FP32 KV cache";
            return false;
        }
        if (a->len > 0) {
            copy(n_K, a->K, (size_t)a->len * (size_t)d.head_dim * sizeof(f32));
            copy(n_V, a->V, (size_t)a->len * (size_t)d.head_dim * sizeof(f32));
            copy(n_IK, a->IK, (size_t)a->len * (size_t)d.idx_dim * sizeof(f32));
            sync();
        }
        if (a->K) release(a->K); if (a->V) release(a->V); if (a->IK) release(a->IK);
        if (a->scores) release(a->scores);
        a->K = n_K; a->V = n_V; a->IK = n_IK; a->scores = n_sc;
        a->bytes_committed = new_vram;
    }

    a->cap = new_cap;
    return true;
}

} // namespace

AttCore* attn_create(const AttDims& d, const std::vector<f32>& qn_w, const std::vector<f32>& qn_b,
                     const std::vector<f32>& kn_w, const std::vector<f32>& kn_b, int max_ctx, const AttOpts& opts) {
    NC_CHECK(max_ctx >= 1 && d.heads >= 1 && d.head_dim >= 1 && d.head_dim <= 512,
             "attn_create: invalid dims heads=%d hd=%d max_ctx=%d", d.heads, d.head_dim, max_ctx);
    g_ap.ensure();

    auto* a = new AttCore();
    a->dims = d;
    a->opts = opts;
    a->max_ctx = max_ctx;

    a->qn_w = upload_new(qn_w);
    a->qn_b = upload_new(qn_b);
    a->kn_w = upload_new(kn_w);
    a->kn_b = upload_new(kn_b);

    if (opts.fp8) {
        const int hd4 = (d.head_dim + 3) & ~3;
        const int id4 = (d.idx_dim + 3) & ~3;
        const int ng = (d.head_dim + 127) / 128;
        a->kv8_stride = 2 * hd4 + ((2 * ng + 3) & ~3);
        a->ik8_stride = id4 + 4;
    }

    const int init_cap = opts.grow ? std::min(max_ctx, kGrowChunk) : max_ctx;
    std::string err;
    if (!resize_core(a, init_cap, &err)) {
        die("attn_create: initial allocation failed (%s)", err.c_str());
    }

    const int maxB = 8;
    a->sel  = alloc((size_t)maxB * (size_t)d.idx_topk * sizeof(u32));
    a->part = alloc((size_t)maxB * (size_t)d.heads * (size_t)kAttnMaxSplits * (size_t)(2 + d.head_dim) * sizeof(f32));
    return a;
}

void attn_destroy(AttCore* a) {
    if (!a) return;
    release(a->qn_w); release(a->qn_b);
    release(a->kn_w); release(a->kn_b);
    if (a->K) release(a->K);
    if (a->V) release(a->V);
    if (a->IK) release(a->IK);
    if (a->KV8_host) free_pinned(a->KV8_host);
    else if (a->KV8) release(a->KV8);
    if (a->IK8) release(a->IK8);
    if (a->scores) release(a->scores);
    if (a->sel) release(a->sel);
    if (a->part) release(a->part);
    delete a;
}

void layernorm_load() {}
void layernorm(dptr x, dptr w, dptr b, dptr y, int B, int n, f32 eps) {
    vk_internal_dispatch_addn(x, b, w, 0, y, B, n, 3u, eps);
}

dptr attn_qn_w(AttCore* a) { return a->qn_w; }
dptr attn_qn_b(AttCore* a) { return a->qn_b; }
dptr attn_kn_w(AttCore* a) { return a->kn_w; }
dptr attn_kn_b(AttCore* a) { return a->kn_b; }

void attn_append_rows(AttCore* a, dptr qkv, dptr ikw, int M, int pos0) {
    NC_CHECK(a && M >= 1 && pos0 >= 0 && pos0 <= a->len && pos0 + M <= a->max_ctx,
             "attn_append_rows: pos0=%d M=%d len=%d max_ctx=%d", pos0, M, a ? a->len : 0, a ? a->max_ctx : 0);
    g_ap.ensure();
    if (!a->lent && pos0 + M > a->cap) {
        attn_reserve(a, pos0 + M);
    }
    const AttCore* mem = a->lent ? a->lent : a;
    const auto& d = a->dims;

    PushAppend pc{};
    pc.qkv_addr = qkv;
    pc.ikw_addr = ikw;
    pc.kn_w_addr = a->kn_w;
    pc.kn_b_addr = a->kn_b;
    pc.dst_K_addr  = a->opts.fp8 ? mem->KV8 : mem->K;
    pc.dst_V_addr  = a->opts.fp8 ? 0 : mem->V;
    pc.dst_IK_addr = a->opts.fp8 ? mem->IK8 : mem->IK;
    pc.heads = (u32)d.heads;
    pc.hd = (u32)d.head_dim;
    pc.id = (u32)d.idx_dim;
    pc.ih = (u32)d.idx_heads;
    pc.pos0 = (u32)pos0;
    pc.kv8_stride = (u32)mem->kv8_stride;
    pc.ik8_stride = (u32)mem->ik8_stride;
    pc.fp8 = a->opts.fp8 ? 1u : 0u;
    pc.idx_eps = d.idx_eps;
    vk::dispatch(g_ap.append, (u32)M, 1, 1, pc);

    a->len = pos0 + M;
}

void vk_attn_dispatch_select(dptr scores_addr, dptr sel_addr, int nq, int pos0, int scores_stride, int topk) {
    g_ap.ensure();
    PushSelect psel{scores_addr, sel_addr, (u32)pos0, (u32)scores_stride, (u32)topk, 0u};
    vk::dispatch(g_ap.select, (u32)nq, 1, 1, psel);
}

void vk_attn_dispatch_flash(const AttCore* a, dptr qkv, dptr sel_addr, dptr part_addr, dptr o,
                            int nq, int pos0, int max_splits) {
    g_ap.ensure();
    const AttCore* mem = a->lent ? a->lent : a;
    const auto& d = a->dims;
    const int L_max = pos0 + nq;
    const int L_eff_max = std::min(L_max, d.idx_topk);

    PushFlash pf{};
    pf.qkv_addr = qkv;
    pf.K_addr = a->opts.fp8 ? mem->KV8 : mem->K;
    pf.V_addr = a->opts.fp8 ? 0 : mem->V;
    pf.sel_addr = sel_addr;
    pf.part_addr = part_addr;
    pf.out_addr = o;
    pf.heads = (u32)d.heads;
    pf.hd = (u32)d.head_dim;
    pf.pos0 = (u32)pos0;
    pf.topk = (u32)d.idx_topk;
    pf.kv8_stride = (u32)mem->kv8_stride;
    pf.fp8 = a->opts.fp8 ? 1u : 0u;

    // 4-head MQA-fused fast path (hd == 256, heads % 4 == 0): 4x less K/V global bandwidth!
    if (d.head_dim == 256 && (d.heads % 4) == 0) {
        const u32 h_groups = (u32)(d.heads / 4);
        // Target >= 240 Wave64s across 60 CUs (4 waves/CU) while keeping J >= 128
        int want_splits = std::max(1, (240 + (int)h_groups * nq - 1) / ((int)h_groups * nq));
        want_splits = std::min({want_splits, max_splits, std::max(1, L_eff_max / 128)});
        if (want_splits <= 1) {
            pf.nblk = 1u;
            pf.J = (u32)L_eff_max;
            pf.mode = 3u;
            vk::dispatch(g_ap.flash, 1u, h_groups, (u32)nq, pf);
            return;
        }
        const int J = std::max(64, (L_eff_max + want_splits - 1) / want_splits);
        const int nblk = std::max(1, std::min(want_splits, (L_eff_max + J - 1) / J));
        pf.nblk = (u32)nblk;
        pf.J = (u32)J;
        pf.mode = 2u;
        vk::dispatch(g_ap.flash, (u32)nblk, h_groups, (u32)nq, pf);

        pf.mode = 1u;
        vk::dispatch(g_ap.flash, (u32)d.heads, (u32)nq, 1, pf);
        return;
    }

    const int J = std::max(32, (L_eff_max + max_splits - 1) / max_splits);
    const int nblk = std::max(1, std::min(max_splits, (L_eff_max + J - 1) / J));
    pf.nblk = (u32)nblk;
    pf.J = (u32)J;
    pf.mode = 0u;
    vk::dispatch(g_ap.flash, (u32)nblk, (u32)d.heads, (u32)nq, pf);

    pf.mode = 1u;
    vk::dispatch(g_ap.flash, (u32)d.heads, (u32)nq, 1, pf);
}

void attn_step(AttCore* a, dptr qkv, dptr ikw, dptr iq, dptr o, int B, int pos0) {
    NC_CHECK(a && B >= 1 && B <= 8, "attn_step: invalid B=%d", B);
    attn_append_rows(a, qkv, ikw, B, pos0);

    const AttCore* mem = a->lent ? a->lent : a;
    const auto& d = a->dims;
    const int L_max = pos0 + B;
    const bool any_sparse = (L_max > d.idx_topk);

    if (any_sparse) {
        NC_CHECK(iq != 0, "attn_step: sparse regime requires iq != 0");
        PushScore psc{};
        psc.iq_addr = iq;
        psc.ikw_addr = ikw;
        psc.ik_addr = a->opts.fp8 ? mem->IK8 : mem->IK;
        psc.scores_addr = a->scores;
        psc.id = (u32)d.idx_dim;
        psc.ih = (u32)d.idx_heads;
        psc.pos0 = (u32)pos0;
        psc.max_ctx = (u32)a->cap;
        psc.ik8_stride = (u32)mem->ik8_stride;
        psc.fp8 = a->opts.fp8 ? 1u : 0u;
        vk::dispatch(g_ap.score, ((u32)L_max + 7u) / 8u, (u32)B, 1, psc);

        vk_attn_dispatch_select(a->scores, a->sel, B, pos0, a->cap, d.idx_topk);
    }

    vk_attn_dispatch_flash(a, qkv, a->sel, a->part, o, B, pos0, kAttnMaxSplits);
}

void attn_reset(AttCore* a) {
    if (!a) return;
    a->len = 0;
    if (a->opts.grow && !a->lent && a->cap > kGrowChunk) {
        std::string ignored;
        resize_core(a, std::min(a->max_ctx, kGrowChunk), &ignored);
    }
}

int attn_len(AttCore* a) { return a ? a->len : 0; }

void attn_truncate(AttCore* a, int len) {
    NC_CHECK(a && len >= 0 && len <= a->len, "attn_truncate: len=%d > %d", len, a ? a->len : 0);
    a->len = len;
}

void attn_compact_window(AttCore* a, int sink_tokens, int keep_tail) {
    NC_CHECK(a && sink_tokens >= 0 && keep_tail >= 0, "attn_compact_window: invalid args");
    if (sink_tokens + keep_tail >= a->len) return;
    const int src_row = a->len - keep_tail;
    const int dst_row = sink_tokens;
    const AttCacheLayout lay = attn_cache_layout(a);
    for (int x = 0; x < lay.n_arrays; ++x) {
        if (keep_tail == 0) continue;
        const size_t bytes = (size_t)keep_tail * lay.stride[x];
        const dptr base = attn_array_ptr(a, x);
        const dptr s = base + (dptr)((size_t)src_row * lay.stride[x]);
        const dptr d = base + (dptr)((size_t)dst_row * lay.stride[x]);
        if (dst_row + keep_tail <= src_row) {
            copy(d, s, bytes);
        } else {
            dptr tmp = alloc(bytes);
            copy(tmp, s, bytes);
            copy(d, tmp, bytes);
            release(tmp);
        }
    }
    a->len = sink_tokens + keep_tail;
}

const AttDims& attn_dims(const AttCore* a) { return a->dims; }
int  attn_max_ctx(const AttCore* a) { return a->max_ctx; }
dptr attn_K(AttCore* a) { return a->opts.fp8 ? 0 : a->K; }
dptr attn_V(AttCore* a) { return a->opts.fp8 ? 0 : a->V; }
dptr attn_IK(AttCore* a) { return a->opts.fp8 ? 0 : a->IK; }
dptr attn_KV8(AttCore* a) { return a->opts.fp8 ? a->KV8 : 0; }
dptr attn_IK8(AttCore* a) { return a->opts.fp8 ? a->IK8 : 0; }
int  attn_kv8_stride(const AttCore* a) { return a->kv8_stride; }
int  attn_ik8_stride(const AttCore* a) { return a->ik8_stride; }

void attn_set_alloc_hook(bool (*fn)(size_t, void*), void* ctx) {
    g_alloc_hook = fn;
    g_alloc_hook_ctx = ctx;
}
void attn_set_alloc_headroom(size_t bytes) { g_alloc_headroom = bytes; }

bool attn_try_reserve(AttCore* a, int tokens, std::string* err) {
    if (!a) return false;
    if (tokens > a->max_ctx) {
        if (err) *err = strf("tokens %d exceeds max_ctx %d", tokens, a->max_ctx);
        return false;
    }
    if (tokens <= a->cap || a->lent) return true;
    int new_cap = std::max(round_cap(tokens, a->max_ctx), std::min(a->max_ctx, a->cap * 2));
    return resize_core(a, new_cap, err);
}

void attn_reserve(AttCore* a, int tokens) {
    std::string err;
    if (!attn_try_reserve(a, tokens, &err)) die("attn_reserve: %s", err.c_str());
}

void attn_trim(AttCore* a, int keep) {
    if (!a || !a->opts.grow || a->lent) return;
    int target = round_cap(std::max(keep, a->len), a->max_ctx);
    if (target < a->cap) {
        std::string ignored;
        resize_core(a, target, &ignored);
    }
}

bool attn_progressive(const AttCore* a) { return a && a->opts.grow; }

size_t attn_bytes_per_token(const AttCore* a) {
    if (a->opts.fp8) return (size_t)a->kv8_stride + (size_t)a->ik8_stride;
    return (size_t)(2 * a->dims.head_dim + a->dims.idx_dim) * sizeof(f32);
}
size_t attn_bytes_committed(const AttCore* a) { return a->bytes_committed; }
int    attn_capacity(const AttCore* a) { return a->cap; }
const AttOpts& attn_opts(const AttCore* a) { return a->opts; }

void attn_dbg_set_mem_free(size_t (*)(void*), void*) {}
void attn_dbg_set_len(AttCore* a, int len) { a->len = len; }
dptr attn_dbg_scores(AttCore* a) { return a->scores; }
dptr attn_dbg_sel(AttCore* a) { return a->sel; }

AttCacheLayout attn_cache_layout(const AttCore* a) {
    AttCacheLayout l{};
    l.fp8 = a->opts.fp8;
    if (a->opts.fp8) {
        l.n_arrays = 2;
        l.stride[0] = (size_t)a->kv8_stride;
        l.stride[1] = (size_t)a->ik8_stride;
        l.bytes_per_token = l.stride[0] + l.stride[1];
    } else {
        l.n_arrays = 3;
        l.stride[0] = (size_t)a->dims.head_dim * sizeof(f32);
        l.stride[1] = (size_t)a->dims.head_dim * sizeof(f32);
        l.stride[2] = (size_t)a->dims.idx_dim * sizeof(f32);
        l.bytes_per_token = l.stride[0] + l.stride[1] + l.stride[2];
    }
    return l;
}

dptr attn_array_ptr(const AttCore* a, int x) {
    const AttCore* mem = a->lent ? a->lent : a;
    if (a->opts.fp8) return (x == 0) ? mem->KV8 : mem->IK8;
    return (x == 0) ? mem->K : (x == 1) ? mem->V : mem->IK;
}

void attn_export(AttCore* a, int row0, int n, void* const* dst) {
    if (n <= 0) return;
    const AttCacheLayout l = attn_cache_layout(a);
    for (int x = 0; x < l.n_arrays; ++x) {
        download(dst[x], attn_array_ptr(a, x) + (dptr)((size_t)row0 * l.stride[x]), (size_t)n * l.stride[x]);
    }
}

void attn_import(AttCore* a, int row0, int n, const void* const* src) {
    NC_CHECK(row0 >= 0 && row0 <= a->len && row0 + n <= a->max_ctx, "attn_import: out of range");
    if (!a->lent && row0 + n > a->cap) attn_reserve(a, row0 + n);
    const AttCacheLayout l = attn_cache_layout(a);
    for (int x = 0; x < l.n_arrays; ++x) {
        if (n > 0) upload(attn_array_ptr(a, x) + (dptr)((size_t)row0 * l.stride[x]), src[x], (size_t)n * l.stride[x]);
    }
    a->len = row0 + n;
}

std::string attn_kernel_source() { return ""; }
std::vector<std::string> attn_kernel_defines(const AttCore*) { return {}; }
void attn_part_geometry(const AttCore*, int* jmax, int* nblkmax, int* nblk_target) {
    if (jmax) *jmax = 256;
    if (nblkmax) *nblkmax = kAttnMaxSplits;
    if (nblk_target) *nblk_target = 32;
}
void attn_cache_ptrs(AttCore* a, dptr* K, dptr* V, dptr* IK) {
    const AttCore* mem = a->lent ? a->lent : a;
    if (a->opts.fp8) { *K = mem->KV8; *V = mem->KV8; *IK = mem->IK8; }
    else { *K = mem->K; *V = mem->V; *IK = mem->IK; }
}
size_t attn_reserve_bytes(const AttCore* a, int tokens) {
    if (!a || tokens <= a->cap || a->lent) return 0;
    int new_cap = std::max(round_cap(tokens, a->max_ctx), std::min(a->max_ctx, a->cap * 2));
    size_t nv = cache_vram_bytes_for(a, new_cap);
    return (nv > a->bytes_committed) ? (nv - a->bytes_committed) : 0;
}
void attn_release_memory(AttCore* a) {
    if (!a || a->lent) return;
    sync();
    if (a->K) { release(a->K); a->K = 0; }
    if (a->V) { release(a->V); a->V = 0; }
    if (a->IK) { release(a->IK); a->IK = 0; }
    if (a->KV8_host) { free_pinned(a->KV8_host); a->KV8_host = nullptr; a->KV8 = 0; }
    else if (a->KV8) { release(a->KV8); a->KV8 = 0; }
    if (a->IK8) { release(a->IK8); a->IK8 = 0; }
    a->cap = 0; a->len = 0; a->bytes_committed = 0;
}
void attn_lend(AttCore* a, const AttCore* w) { a->lent = (w == a) ? nullptr : w; }
void attn_begin_append(AttCore* a, int pos0, int n) {
    NC_CHECK(pos0 >= 0 && pos0 <= a->len && pos0 + n <= a->max_ctx, "attn_begin_append: invalid range");
    if (!a->lent && pos0 + n > a->cap) attn_reserve(a, pos0 + n);
    a->len = pos0 + n;
}

} // namespace nc::gpu
