// vk_pexp.cpp — Vulkan 1.4 RDNA 3/4 implementation of pexp.h (Grouped MXFP4 Routed Experts for Prefill).
// Uses RDNA 3 VK_KHR_cooperative_matrix (16x16x16 FP16->FP32 WMMA, 64x64x32 tiles) with single grouped
// tile-descriptor dispatch across all experts in a chunk, deterministic rank-ordered reduction, and
// asynchronous DMA staging stream with per-slot timeline events.
#include "pexp.h"
#include "vk_runtime.h"

#include "spv/pexp_wmma.spv.h"
#include "spv/pexp_reduce.spv.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

namespace nc::gpu {

namespace {

static constexpr size_t al256(size_t x) { return (x + 255ull) & ~255ull; }

struct PexpPipes {
    vk::VkPipeline wmma   = vk::VK_NULL_H;
    vk::VkPipeline reduce = vk::VK_NULL_H;

    void ensure() {
        auto& r = vk::rt();
        if (!wmma)   wmma   = r.create_pipeline(spv_pexp_wmma, sizeof(spv_pexp_wmma), 32);
        if (!reduce) reduce = r.create_pipeline(spv_pexp_reduce, sizeof(spv_pexp_reduce), 64);
    }
};
static PexpPipes g_pp;

struct TileDesc {
    u64 rec_addr;
    u32 row_base;
    u32 pair_base;
    u32 tok_off;
    u32 m_cnt;
    u32 n0;
    u32 rec_cols;
};
static_assert(sizeof(TileDesc) == 32, "TileDesc must be 32 bytes");

struct PushPexpWmma {
    u64 tiles_addr;
    u64 tok_addr;
    u64 R_addr;
    u64 H_addr;
    u64 Y_addr;
    u32 L;
    u32 H;
    u32 phase;
    f32 clamp_val;
    u32 bug;
};

struct PushPexpReduce {
    u64 a_addr;
    u64 b_addr;
    u64 c_addr;
    u64 d_addr;
    u64 e_addr;
    u32 p0;
    u32 p1;
    u32 p2;
    u32 pad;
};

} // namespace

struct PexpBank {
    int L = 0, H = 0, n_slots = 0, max_pairs = 0, rows_inflight = 0;
    PexpTune tune{};
    size_t rec_stride = 0;
    size_t dev_bytes = 0;

    dptr slots_mem = 0;
    dptr H_buf = 0;       // [rows_inflight][H] F32
    dptr Y_buf = 0;       // [max_pairs][L] F32

    // Ring of metadata buffers (2 slots to overlap CPU prep / GPU execution)
    static constexpr int kRing = 2;
    int ring_idx = 0;
    Event ring_ev[kRing] = {};
    dptr tiles_d[kRing] = {};
    dptr tok_d[kRing] = {};
    dptr tok_off_d[kRing] = {};
    dptr pair_idx_d[kRing] = {};
    dptr pair_w_d[kRing] = {};
    size_t tiles_cap = 0;
    size_t tok_off_cap = 0;

    Stream copy_stream = nullptr;
    Stream run_stream = nullptr;
    std::vector<Event> stage_ev;
    std::vector<Event> use_ev;
};

size_t pexp_record_bytes(int latent, int hidden) {
    NC_CHECK(latent > 0 && hidden > 0 && (latent % 32) == 0 && (hidden % 32) == 0,
             "pexp_record_bytes: bad dims L=%d H=%d", latent, hidden);
    return (size_t)latent * (size_t)hidden * 17ull / 16ull;
}

int pexp_rows_cap(int latent, int hidden) {
    const long long per_row = (long long)latent * (long long)hidden;
    const long long cap = (per_row > 0) ? ((1LL << 35) / per_row) : 8192;
    return (int)std::max<long long>(64, std::min<long long>(cap, 65536));
}

size_t pexp_device_bytes_for(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune) {
    const PexpTune t = tune ? *tune : PexpTune{};
    const int cap = pexp_rows_cap(latent, hidden);
    const int rows = std::min({t.rows_inflight > 0 ? t.rows_inflight : 8192, cap, std::max(1, max_pairs)});
    const size_t rec = al256(pexp_record_bytes(latent, hidden));
    size_t bytes = (size_t)std::max(0, n_slots) * rec;
    bytes += (size_t)rows * (size_t)hidden * sizeof(f32);
    bytes += (size_t)std::max(1, max_pairs) * (size_t)latent * sizeof(f32);
    // Metadata ring estimate
    bytes += (size_t)std::max(1, max_pairs) * 128ull;
    return bytes;
}

PexpBank* pexp_create_dims(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune) {
    NC_CHECK(latent > 0 && hidden > 0 && (latent % 32) == 0 && (hidden % 32) == 0,
             "pexp_create_dims: L=%d H=%d must be positive multiples of 32", latent, hidden);
    NC_CHECK(n_slots >= 0 && max_pairs >= 1, "pexp_create_dims: n_slots=%d max_pairs=%d", n_slots, max_pairs);
    g_pp.ensure();

    auto* b = new PexpBank();
    b->L = latent;
    b->H = hidden;
    b->n_slots = n_slots;
    b->max_pairs = max_pairs;
    b->tune = tune ? *tune : PexpTune{};
    const int cap = pexp_rows_cap(latent, hidden);
    b->rows_inflight = std::min({b->tune.rows_inflight > 0 ? b->tune.rows_inflight : 8192, cap, max_pairs});
    b->rec_stride = al256(pexp_record_bytes(latent, hidden));

    size_t total = 0;
    if (n_slots > 0) {
        const size_t sb = (size_t)n_slots * b->rec_stride;
        b->slots_mem = alloc(sb);
        total += sb;
    }
    const size_t hb = (size_t)b->rows_inflight * (size_t)hidden * sizeof(f32);
    const size_t yb = (size_t)max_pairs * (size_t)latent * sizeof(f32);
    b->H_buf = alloc(hb);
    b->Y_buf = alloc(yb);
    total += hb + yb;

    // Initial metadata ring buffers (resized dynamically if T or tile count exceeds initial cap)
    b->tiles_cap = (size_t)std::max(4096, ((b->rows_inflight + 63) / 64 + 256) * ((std::max(hidden, latent) + 63) / 64));
    b->tok_off_cap = (size_t)std::max(4096, max_pairs + 1);
    for (int i = 0; i < PexpBank::kRing; ++i) {
        b->ring_ev[i]    = event_create();
        b->tiles_d[i]    = alloc(b->tiles_cap * sizeof(TileDesc));
        b->tok_d[i]      = alloc((size_t)max_pairs * sizeof(u32));
        b->tok_off_d[i]  = alloc(b->tok_off_cap * sizeof(u32));
        b->pair_idx_d[i] = alloc((size_t)max_pairs * sizeof(u32));
        b->pair_w_d[i]   = alloc((size_t)max_pairs * sizeof(f32));
        total += b->tiles_cap * sizeof(TileDesc) + (size_t)max_pairs * 12ull + b->tok_off_cap * 4ull;
    }
    b->dev_bytes = total;

    b->copy_stream = stream_create();
    b->stage_ev.resize((size_t)n_slots);
    b->use_ev.resize((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        b->stage_ev[s] = event_create();
        b->use_ev[s]   = event_create();
    }
    return b;
}

void pexp_load(int, int) { g_pp.ensure(); }

void pexp_free(PexpBank* b) {
    if (!b) return;
    sync();
    if (b->slots_mem) release(b->slots_mem);
    if (b->H_buf) release(b->H_buf);
    if (b->Y_buf) release(b->Y_buf);
    for (int i = 0; i < PexpBank::kRing; ++i) {
        if (b->tiles_d[i])    release(b->tiles_d[i]);
        if (b->tok_d[i])      release(b->tok_d[i]);
        if (b->tok_off_d[i])  release(b->tok_off_d[i]);
        if (b->pair_idx_d[i]) release(b->pair_idx_d[i]);
        if (b->pair_w_d[i])   release(b->pair_w_d[i]);
        event_destroy(b->ring_ev[i]);
    }
    for (auto& e : b->stage_ev) event_destroy(e);
    for (auto& e : b->use_ev)   event_destroy(e);
    if (b->copy_stream) stream_destroy(b->copy_stream);
    delete b;
}

size_t pexp_device_bytes(const PexpBank* b) { return b ? b->dev_bytes : 0; }
int pexp_slots(const PexpBank* b) { return b ? b->n_slots : 0; }
int pexp_max_pairs(const PexpBank* b) { return b ? b->max_pairs : 0; }
int pexp_rows_inflight(const PexpBank* b) { return b ? b->rows_inflight : 0; }
Stream pexp_copy_stream(const PexpBank* b) { return b ? b->copy_stream : nullptr; }

dptr pexp_slot_ptr(const PexpBank* b, int slot) {
    NC_CHECK(b && slot >= 0 && slot < b->n_slots, "pexp_slot_ptr: invalid slot %d", slot);
    return b->slots_mem + (u64)slot * (u64)b->rec_stride;
}

void pexp_stage(PexpBank* b, int slot, const void* host_record) {
    NC_CHECK(b && slot >= 0 && slot < b->n_slots && host_record, "pexp_stage: invalid args");
    Stream prev = current_stream();
    set_stream(b->copy_stream);
    stream_wait(b->copy_stream, b->use_ev[slot]);
    upload_async(pexp_slot_ptr(b, slot), host_record, pexp_record_bytes(b->L, b->H));
    record(b->stage_ev[slot]);
    flush();
    set_stream(prev);
}

void pexp_stage_dev(PexpBank* b, int slot, dptr src_record) {
    NC_CHECK(b && slot >= 0 && slot < b->n_slots && src_record != 0, "pexp_stage_dev: invalid args");
    Stream prev = current_stream();
    set_stream(b->copy_stream);
    stream_wait(b->copy_stream, b->use_ev[slot]);
    copy(pexp_slot_ptr(b, slot), src_record, pexp_record_bytes(b->L, b->H));
    record(b->stage_ev[slot]);
    flush();
    set_stream(prev);
}

bool pexp_stage_done(PexpBank* b, int slot) {
    NC_CHECK(b && slot >= 0 && slot < b->n_slots, "pexp_stage_done: invalid slot %d", slot);
    return event_done(b->stage_ev[slot]);
}

void pexp_stage_wait(PexpBank* b, int slot) {
    NC_CHECK(b && slot >= 0 && slot < b->n_slots, "pexp_stage_wait: invalid slot %d", slot);
    event_wait(b->stage_ev[slot]);
}

void pexp_run(PexpBank* b, dptr R, dptr Z, int T, const PexpGroup* groups, int n_groups, f32 clamp, bool accumulate) {
    NC_CHECK(b && R != 0 && Z != 0 && T >= 1 && clamp > 0.0f && n_groups >= 0, "pexp_run: invalid args");
    g_pp.ensure();

    Stream cur = current_stream();
    if (!b->run_stream) b->run_stream = cur;

    // Wait for any staged slots referenced by this call
    std::vector<int> used_slots;
    for (int gi = 0; gi < n_groups; ++gi) {
        const auto& g = groups[gi];
        if (g.n <= 0) continue;
        if (g.slot >= 0) {
            NC_CHECK(g.slot < b->n_slots && g.rec == 0, "pexp_run: bad slot %d", g.slot);
            stream_wait(cur, b->stage_ev[g.slot]);
            used_slots.push_back(g.slot);
        } else {
            NC_CHECK(g.rec != 0, "pexp_run: group %d has slot=-1 and rec=0", gi);
        }
    }

    // Flatten groups into sub-runs ("waves") of at most b->max_pairs pairs each.
    // Within each wave, execute in chunks of at most b->rows_inflight pairs, then ordered-reduce into Z.
    struct Slice {
        dptr rec_addr;
        bool rec_cols;
        const i32* tok;
        const f32* w;
        const i32* rank;
        int n;
        int group_ord;
    };

    std::vector<Slice> pending;
    pending.reserve((size_t)n_groups);
    for (int gi = 0; gi < n_groups; ++gi) {
        const auto& g = groups[gi];
        if (g.n <= 0) continue;
        dptr addr = (g.slot >= 0) ? pexp_slot_ptr(b, g.slot) : g.rec;
        pending.push_back(Slice{addr, g.slot < 0 && g.rec_cols, g.tok, g.w, g.rank, g.n, gi});
    }

    if (pending.empty()) {
        if (!accumulate) fill8(Z, 0, (size_t)T * (size_t)b->L * sizeof(f32));
        return;
    }

    size_t p_idx = 0;
    int p_off = 0;
    bool wave_acc = accumulate;

    std::vector<TileDesc> tiles1, tiles2;
    std::vector<u32> wave_toks;
    struct RedPair { i32 tok; i32 rank; i32 ord; u32 pair_idx; f32 w; };
    std::vector<RedPair> red_pairs;

    while (p_idx < pending.size()) {
        // Fill one wave up to b->max_pairs
        std::vector<Slice> wave;
        int wave_pairs = 0;
        while (p_idx < pending.size() && wave_pairs < b->max_pairs) {
            const Slice& s = pending[p_idx];
            const int take = std::min(s.n - p_off, b->max_pairs - wave_pairs);
            wave.push_back(Slice{
                s.rec_addr, s.rec_cols,
                s.tok + p_off, s.w + p_off, s.rank ? (s.rank + p_off) : nullptr,
                take, s.group_ord
            });
            wave_pairs += take;
            p_off += take;
            if (p_off >= s.n) { p_idx++; p_off = 0; }
        }

        // Select ring buffer slot and wait for its previous completion
        const int ri = b->ring_idx;
        b->ring_idx = (b->ring_idx + 1) % PexpBank::kRing;
        event_wait(b->ring_ev[ri]);

        if ((size_t)(T + 1) > b->tok_off_cap) {
            release(b->tok_off_d[ri]);
            b->tok_off_cap = (size_t)(T + 1) * 2ull;
            b->tok_off_d[ri] = alloc(b->tok_off_cap * sizeof(u32));
        }

        // Gather wave tokens and reduction pairs
        wave_toks.clear();
        wave_toks.reserve((size_t)wave_pairs);
        red_pairs.clear();
        red_pairs.reserve((size_t)wave_pairs);

        int pair_cursor = 0;
        for (const auto& sl : wave) {
            for (int i = 0; i < sl.n; ++i) {
                const i32 tok = sl.tok[i];
                NC_CHECK(tok >= 0 && tok < T, "pexp_run: token %d out of [0, %d)", tok, T);
                wave_toks.push_back((u32)tok);
                red_pairs.push_back(RedPair{
                    tok,
                    sl.rank ? sl.rank[i] : sl.group_ord,
                    sl.group_ord,
                    (u32)(pair_cursor + i),
                    sl.w[i]
                });
            }
            pair_cursor += sl.n;
        }
        upload_async(b->tok_d[ri], wave_toks.data(), wave_toks.size() * sizeof(u32));

        // Execute wave in chunks of at most b->rows_inflight pairs (H_buf capacity)
        const int n_tiles_h = (b->H + 63) / 64;
        const int n_tiles_l = (b->L + 63) / 64;

        size_t w_idx = 0;
        int w_off = 0;
        int wave_pair_base = 0;

        while (w_idx < wave.size()) {
            tiles1.clear();
            tiles2.clear();
            int chunk_rows = 0;

            while (w_idx < wave.size() && chunk_rows < b->rows_inflight) {
                const Slice& sl = wave[w_idx];
                const int take = std::min(sl.n - w_off, b->rows_inflight - chunk_rows);
                for (int m0 = 0; m0 < take; m0 += 64) {
                    const int mc = std::min(64, take - m0);
                    const u32 rb = (u32)(chunk_rows + m0);
                    const u32 pb = (u32)(wave_pair_base + m0);
                    const u32 to = pb; // wave_toks is indexed by wave pair index!
                    for (int nt = 0; nt < n_tiles_h; ++nt) {
                        tiles1.push_back(TileDesc{sl.rec_addr, rb, pb, to, (u32)mc, (u32)(nt * 64), sl.rec_cols ? 1u : 0u});
                    }
                    for (int nt = 0; nt < n_tiles_l; ++nt) {
                        tiles2.push_back(TileDesc{sl.rec_addr, rb, pb, to, (u32)mc, (u32)(nt * 64), sl.rec_cols ? 1u : 0u});
                    }
                }
                chunk_rows += take;
                wave_pair_base += take;
                w_off += take;
                if (w_off >= sl.n) { w_idx++; w_off = 0; }
            }

            const size_t need_tiles = tiles1.size() + tiles2.size();
            if (need_tiles > b->tiles_cap) {
                sync();
                for (int k = 0; k < PexpBank::kRing; ++k) {
                    release(b->tiles_d[k]);
                    b->tiles_d[k] = alloc(need_tiles * 2ull * sizeof(TileDesc));
                }
                b->tiles_cap = need_tiles * 2ull;
            }

            // Upload tiles1 followed by tiles2 into b->tiles_d[ri]
            const dptr t1_addr = b->tiles_d[ri];
            const dptr t2_addr = b->tiles_d[ri] + (u64)tiles1.size() * sizeof(TileDesc);
            upload_async(t1_addr, tiles1.data(), tiles1.size() * sizeof(TileDesc));
            upload_async(t2_addr, tiles2.data(), tiles2.size() * sizeof(TileDesc));

            PushPexpWmma pc1{};
            pc1.tiles_addr = t1_addr;
            pc1.tok_addr   = b->tok_d[ri];
            pc1.R_addr     = R;
            pc1.H_addr     = b->H_buf;
            pc1.Y_addr     = b->Y_buf;
            pc1.L          = (u32)b->L;
            pc1.H          = (u32)b->H;
            pc1.phase      = 0u;
            pc1.clamp_val  = clamp;
            pc1.bug        = (u32)b->tune.bug;
            vk::dispatch(g_pp.wmma, (u32)tiles1.size(), 1, 1, pc1);

            PushPexpWmma pc2 = pc1;
            pc2.tiles_addr = t2_addr;
            pc2.phase      = 1u;
            vk::dispatch(g_pp.wmma, (u32)tiles2.size(), 1, 1, pc2);

            // If multiple chunks in one wave, wait before overwriting tiles_d[ri]
            if (w_idx < wave.size()) {
                record(b->ring_ev[ri]);
                flush();
                event_wait(b->ring_ev[ri]);
            }
        }

        // Build deterministic CSR reduction tables sorted by (tok, rank, group_ord)
        std::sort(red_pairs.begin(), red_pairs.end(), [&](const RedPair& a, const RedPair& c) {
            if (a.tok != c.tok) return a.tok < c.tok;
            if (b->tune.bug == 4) {
                if (a.rank != c.rank) return a.rank > c.rank;
                return a.ord > c.ord;
            }
            if (a.rank != c.rank) return a.rank < c.rank;
            return a.ord < c.ord;
        });

        std::vector<u32> tok_off((size_t)T + 1, 0u);
        std::vector<u32> p_idx_u((size_t)wave_pairs);
        std::vector<f32> p_w_f((size_t)wave_pairs);
        for (const auto& rp : red_pairs) tok_off[(size_t)rp.tok + 1]++;
        for (int t = 0; t < T; ++t) tok_off[(size_t)t + 1] += tok_off[(size_t)t];
        for (size_t i = 0; i < red_pairs.size(); ++i) {
            p_idx_u[i] = red_pairs[i].pair_idx;
            p_w_f[i]   = red_pairs[i].w;
        }

        upload_async(b->tok_off_d[ri], tok_off.data(), tok_off.size() * sizeof(u32));
        upload_async(b->pair_idx_d[ri], p_idx_u.data(), p_idx_u.size() * sizeof(u32));
        upload_async(b->pair_w_d[ri], p_w_f.data(), p_w_f.size() * sizeof(f32));

        PushPexpReduce pcr{};
        pcr.a_addr = b->Y_buf;
        pcr.b_addr = Z;
        pcr.c_addr = b->tok_off_d[ri];
        pcr.d_addr = b->pair_idx_d[ri];
        pcr.e_addr = b->pair_w_d[ri];
        pcr.p0 = (u32)b->L;
        pcr.p1 = wave_acc ? 1u : 0u;
        pcr.p2 = 0u;
        vk::dispatch(g_pp.reduce, (u32)T, 1, 1, pcr);

        record(b->ring_ev[ri]);
        wave_acc = true;
    }

    for (int s : used_slots) record(b->use_ev[s]);
}

void pexp_margins(PexpBank*, dptr logits, dptr bias, int M, int E, int K, bool score_space, dptr out, bool first) {
    NC_CHECK(logits != 0 && out != 0 && M >= 1 && E >= 1 && E <= 1024 && K >= 1 && K <= E,
             "pexp_margins: M=%d E=%d K=%d", M, E, K);
    g_pp.ensure();
    if (first) {
        std::vector<i32> init((size_t)E, -1073741824);
        upload_async(out, init.data(), (size_t)E * sizeof(i32));
    }
    PushPexpReduce pc{};
    pc.a_addr = logits;
    pc.b_addr = bias;
    pc.c_addr = out;
    pc.p0 = (u32)E;
    pc.p1 = (u32)K;
    pc.p2 = 1u | (score_space ? 2u : 0u);
    vk::dispatch(g_pp.reduce, (u32)M, 1, 1, pc);
}

PexpRouting pexp_route(int n_experts, int top_k, int T, const int* n, const int* ids, const f32* w) {
    NC_CHECK(n_experts >= 1 && top_k >= 0 && T >= 0, "pexp_route: E=%d K=%d T=%d", n_experts, top_k, T);
    PexpRouting r;
    r.n_experts = n_experts;
    r.top_k = top_k;
    r.T = T;
    r.start.assign((size_t)n_experts + 1, 0);

    for (int t = 0; t < T; ++t) {
        const int nt = n[t];
        NC_CHECK(nt >= 0 && nt <= top_k, "pexp_route: n[%d]=%d outside [0, %d]", t, nt, top_k);
        for (int j = 0; j < nt; ++j) {
            const int e = ids[t * top_k + j];
            NC_CHECK(e >= 0 && e < n_experts, "pexp_route: id=%d outside [0, %d)", e, n_experts);
            for (int k = 0; k < j; ++k) {
                NC_CHECK(ids[t * top_k + k] != e, "pexp_route: duplicate expert %d for token %d", e, t);
            }
            r.start[(size_t)e + 1]++;
        }
    }
    for (int e = 0; e < n_experts; ++e) r.start[(size_t)e + 1] += r.start[(size_t)e];
    const int total = r.start[(size_t)n_experts];
    r.tok.resize((size_t)total);
    r.rank.resize((size_t)total);
    r.w.resize((size_t)total);
    std::vector<i32> cur = r.start;
    for (int t = 0; t < T; ++t) {
        const int nt = n[t];
        for (int j = 0; j < nt; ++j) {
            const int e = ids[t * top_k + j];
            const int dst = cur[(size_t)e]++;
            r.tok[(size_t)dst]  = t;
            r.rank[(size_t)dst] = j;
            r.w[(size_t)dst]    = w[t * top_k + j];
        }
    }
    return r;
}

} // namespace nc::gpu
