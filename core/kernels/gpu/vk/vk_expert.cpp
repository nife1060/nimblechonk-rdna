// vk_expert.cpp — Vulkan 1.4 RDNA 3/4 implementation of expert.h (routed MXFP4 experts in VRAM).
// Features:
//   * Wave64 256-entry FP32 LDS-LUT MXFP4 Phase 1 (8 lanes/row, 128B coalesced uvec4 loads)
//   * Canonical row-major W2 Phase 2 AND Column-Sparse W2 Phase 2 (slab_set_cols(true), skips ~80-90% zeros)
//   * Chunked VRAM slab allocation supporting slab_shrink / slab_grow / slab_set_limit
//   * Zero-sync host-mapped pair-table ring so experts_run / experts_run_y* never stall the pipeline!
#include "expert.h"
#include "vram.h"
#include "vk_runtime.h"

#include "spv/expert_p1.spv.h"
#include "spv/expert_p2_row.spv.h"
#include "spv/expert_p2_col.spv.h"
#include "spv/expert_turn_w2.spv.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nc::gpu {

ExpertYTune experty_tune;
EarlyTune early_tune;

namespace {

struct PairEntry {
    u64 rec_addr;
    u32 input_idx;
    u32 out_row;
    f32 weight;
    u32 pad[3];
};
static_assert(sizeof(PairEntry) == 32, "PairEntry must be 32 bytes");

struct PushP1 {
    u64 pairs_addr;
    u64 count_addr;
    u64 r_addr;
    u64 g_addr;
    u32 latent;
    u32 hidden;
    u32 r_stride;
    u32 n_pairs;
    f32 clamp_val;
    u32 pad0;
};

struct PushP2Row {
    u64 pairs_addr;
    u64 count_addr;
    u64 g_addr;
    u64 out_addr;
    u32 latent;
    u32 hidden;
    u32 n_pairs;
    u32 mode;
};

struct PushP2Col {
    u64 pairs_addr;
    u64 count_addr;
    u64 g_addr;
    u64 out_addr;
    u32 latent;
    u32 hidden;
    u32 n_pairs;
    u32 pad;
};

struct PushTurn {
    u64 src_w2;
    u64 dst_w2;
    u32 latent;
    u32 hidden;
    u32 mode;
    u32 pad;
};

struct ExpertPipes {
    vk::VkPipeline p1 = vk::VK_NULL_H;
    vk::VkPipeline p2_row = vk::VK_NULL_H;
    vk::VkPipeline p2_col = vk::VK_NULL_H;
    vk::VkPipeline turn = vk::VK_NULL_H;

    void ensure() {
        if (p1) return;
        auto& r = vk::rt();
        p1     = r.create_pipeline(spv_expert_p1, sizeof(spv_expert_p1), 64);
        p2_row = r.create_pipeline(spv_expert_p2_row, sizeof(spv_expert_p2_row), 64);
        p2_col = r.create_pipeline(spv_expert_p2_col, sizeof(spv_expert_p2_col), 64);
        turn   = r.create_pipeline(spv_expert_turn_w2, sizeof(spv_expert_turn_w2), 64);
    }
};

static ExpertPipes g_ep;

struct SlabChunk {
    dptr base = 0;
    int first_slot = 0;
    int n_slots = 0;
    size_t bytes = 0;
};

} // namespace

struct ExpertSlab {
    int latent = 0;
    int hidden = 0;
    int top_k = 0;
    size_t rec_bytes = 0;
    size_t stride = 0;
    size_t w2_off = 0;
    size_t w2_bytes = 0;
    int chunk_slots = 0;
    int n_slots = 0;
    int max_limit = -1;
    bool cols_mode = false;
    ExpertTune tune{};

    std::vector<SlabChunk> chunks;
    std::vector<u8> filled;
    std::vector<u8> is_cols;

    // Device scratch: g[max_pairs][hidden] + turn scratch (1 W2 buffer) + listed pairs
    int max_pairs = 0;
    dptr g_scratch = 0;
    dptr turn_scratch = 0;
    dptr listed_pairs = 0;

    // Host-mapped coherent ring buffer for pair entries (64 calls in flight, zero upload sync!)
    static constexpr int kPairRing = 64;
    PairEntry* pair_ring_h = nullptr;
    dptr pair_ring_d = 0;
    int pair_ring_idx = 0;

    // Early queue ticket tracking
    u32 next_ticket = 1;
    int early_outcomes[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    dptr slot_addr(int slot) const {
        NC_CHECK(slot >= 0 && slot < n_slots, "ExpertSlab: slot %d out of 0..%d", slot, n_slots);
        for (const auto& ch : chunks) {
            if (slot >= ch.first_slot && slot < ch.first_slot + ch.n_slots) {
                return ch.base + (dptr)(slot - ch.first_slot) * (dptr)stride;
            }
        }
        die("ExpertSlab: slot %d not found in chunks", slot);
    }

    dptr write_pairs(const PairEntry* pe, int n) {
        NC_CHECK(n <= max_pairs, "ExpertSlab: %d pairs exceeds max_pairs %d", n, max_pairs);
        const int idx = pair_ring_idx;
        pair_ring_idx = (pair_ring_idx + 1) % kPairRing;
        PairEntry* dst_h = pair_ring_h + (size_t)idx * (size_t)max_pairs;
        memcpy(dst_h, pe, (size_t)n * sizeof(PairEntry));
        return pair_ring_d + (dptr)((size_t)idx * (size_t)max_pairs * sizeof(PairEntry));
    }

    void turn_slot(int slot, bool to_cols) {
        if ((is_cols[(size_t)slot] != 0) == to_cols) return;
        g_ep.ensure();
        if (!turn_scratch) turn_scratch = alloc(w2_bytes);
        dptr w2 = slot_addr(slot) + w2_off;
        PushTurn pc{w2, turn_scratch, (u32)latent, (u32)hidden, to_cols ? 0u : 1u, 0u};
        u32 gx = to_cols ? (((u32)hidden + 15u) / 16u) : (((u32)(hidden / 2) + 15u) / 16u);
        u32 gy = to_cols ? (((u32)(latent / 2) + 15u) / 16u) : (((u32)latent + 15u) / 16u);
        vk::dispatch(g_ep.turn, gx, gy, 1, pc);
        copy(w2, turn_scratch, w2_bytes);
        is_cols[(size_t)slot] = to_cols ? 1 : 0;
    }
};

size_t expert_record_bytes(int latent, int hidden) {
    return (size_t)latent * (size_t)hidden * 17u / 16u;
}

ExpertSlab* slab_create_dims(int latent, int hidden, int top_k, int n_slots, const ExpertTune* tune, int chunk_slots) {
    NC_CHECK(latent >= 32 && latent % 32 == 0 && hidden >= 32 && hidden % 32 == 0,
             "slab_create: invalid dims %dx%d", latent, hidden);
    NC_CHECK(top_k >= 1 && n_slots >= 0, "slab_create: top_k=%d n_slots=%d", top_k, n_slots);
    g_ep.ensure();

    auto* s = new ExpertSlab();
    s->latent = latent;
    s->hidden = hidden;
    s->top_k = top_k;
    s->rec_bytes = expert_record_bytes(latent, hidden);
    s->stride = (s->rec_bytes + 255u) & ~size_t(255u);
    s->w2_off = (size_t)hidden * (size_t)latent * 17u / 32u;
    s->w2_bytes = s->rec_bytes - s->w2_off;
    if (tune) s->tune = *tune;

    const int default_cs = std::max(1, (int)((1ull << 30) / s->stride));
    s->chunk_slots = (chunk_slots > 0) ? chunk_slots : default_cs;
    s->max_pairs = std::max(64, 8 * top_k);

    // Allocate fixed scratch first so slab chunks never starve scratch allocations on WDDM
    s->g_scratch = alloc((size_t)s->max_pairs * (size_t)hidden * sizeof(f32));
    s->pair_ring_h = (PairEntry*)alloc_mapped((size_t)ExpertSlab::kPairRing * (size_t)s->max_pairs * sizeof(PairEntry),
                                              &s->pair_ring_d, false);

    // Allocate slab chunks via try_alloc while preserving >= 512 MiB WDDM headroom
    const size_t min_headroom = 512ull << 20;
    int rem = n_slots;
    int first = 0;
    while (rem > 0) {
        int take = std::min(rem, s->chunk_slots);
        size_t bytes = (size_t)take * s->stride;
        if (mem_free() < bytes + min_headroom) break;
        dptr p = try_alloc(bytes);
        if (!p) break;
        s->chunks.push_back(SlabChunk{p, first, take, bytes});
        first += take;
        rem -= take;
    }
    // Leave breathing room if we hit the WDDM ceiling
    while (s->chunks.size() > 1 && mem_free() < min_headroom) {
        release(s->chunks.back().base);
        first -= s->chunks.back().n_slots;
        s->chunks.pop_back();
    }
    s->n_slots = first;
    s->filled.assign((size_t)s->n_slots, 0);
    s->is_cols.assign((size_t)s->n_slots, 0);
    return s;
}

void slab_free(ExpertSlab* s) {
    if (!s) return;
    sync();
    for (auto& ch : s->chunks) release(ch.base);
    if (s->g_scratch) release(s->g_scratch);
    if (s->turn_scratch) release(s->turn_scratch);
    if (s->listed_pairs) release(s->listed_pairs);
    if (s->pair_ring_h) free_pinned(s->pair_ring_h);
    delete s;
}

size_t slab_shrink(ExpertSlab* s, int keep) {
    if (!s || keep >= s->n_slots) return 0;
    sync();
    size_t freed = 0;
    while (!s->chunks.empty() && s->chunks.back().first_slot >= keep) {
        freed += s->chunks.back().bytes;
        release(s->chunks.back().base);
        s->n_slots = s->chunks.back().first_slot;
        s->chunks.pop_back();
    }
    s->filled.resize((size_t)s->n_slots);
    s->is_cols.resize((size_t)s->n_slots);
    return freed;
}

int slab_grow(ExpertSlab* s, int n_slots, size_t min_free) {
    if (!s) return 0;
    if (s->max_limit >= 0) n_slots = std::min(n_slots, s->max_limit);
    if (n_slots <= s->n_slots) return 0;
    int added = 0;
    while (s->n_slots < n_slots) {
        int take = std::min(n_slots - s->n_slots, s->chunk_slots);
        size_t bytes = (size_t)take * s->stride;
        if (vram_free() < bytes + min_free) break;
        dptr p = try_alloc(bytes);
        if (!p) break;
        s->chunks.push_back(SlabChunk{p, s->n_slots, take, bytes});
        s->n_slots += take;
        added += take;
    }
    s->filled.resize((size_t)s->n_slots, 0);
    s->is_cols.resize((size_t)s->n_slots, 0);
    return added;
}

void slab_set_limit(ExpertSlab* s, int max_slots) { if (s) s->max_limit = max_slots; }
int  slab_limit(const ExpertSlab* s) { return s ? s->max_limit : -1; }
size_t slab_stride(const ExpertSlab* s) { return s ? s->stride : 0; }
int    slab_chunk_slots(const ExpertSlab* s) { return s ? s->chunk_slots : 0; }

int slab_shrink_target(const ExpertSlab* s, size_t bytes) {
    if (!s || bytes == 0) return s ? s->n_slots : 0;
    size_t acc = 0;
    int keep = s->n_slots;
    for (int i = (int)s->chunks.size() - 1; i >= 0; --i) {
        acc += s->chunks[(size_t)i].bytes;
        keep = s->chunks[(size_t)i].first_slot;
        if (acc >= bytes) break;
    }
    return keep;
}

size_t slab_bytes(const ExpertSlab* s) {
    if (!s) return 0;
    size_t tot = 0;
    for (const auto& ch : s->chunks) tot += ch.bytes;
    return tot;
}

void slab_upload(ExpertSlab* s, int slot, const u8* canonical_record) {
    dptr p = s->slot_addr(slot);
    upload(p, canonical_record, s->rec_bytes);
    s->filled[(size_t)slot] = 1;
    s->is_cols[(size_t)slot] = 0;
}

void slab_upload_async(ExpertSlab* s, int slot, const u8* pinned_canonical_record) {
    dptr p = s->slot_addr(slot);
    upload_async(p, pinned_canonical_record, s->rec_bytes);
    s->filled[(size_t)slot] = 1;
    s->is_cols[(size_t)slot] = 0;
}

void slab_download_async(ExpertSlab* s, int slot, u8* pinned_dst) {
    if (s->is_cols[(size_t)slot]) s->turn_slot(slot, false);
    download_async(pinned_dst, s->slot_addr(slot), s->rec_bytes);
}

void slab_download(ExpertSlab* s, int slot, u8* dst) {
    if (s->is_cols[(size_t)slot]) s->turn_slot(slot, false);
    download(dst, s->slot_addr(slot), s->rec_bytes);
}

void slab_set_cols(ExpertSlab* s, bool on) {
    if (!s) return;
    s->cols_mode = on;
    if (!on) {
        for (int i = 0; i < s->n_slots; ++i) {
            if (s->filled[(size_t)i] && s->is_cols[(size_t)i]) s->turn_slot(i, false);
        }
    }
}

bool slab_cols(const ExpertSlab* s) { return s && s->cols_mode; }
bool slab_slot_cols(const ExpertSlab* s, int slot) { return s && slot >= 0 && slot < s->n_slots && s->is_cols[(size_t)slot] != 0; }
bool slab_can_cols(int latent, int hidden, int) { return (latent % 32 == 0) && (hidden % 32 == 0); }

int slab_turn(ExpertSlab* s, int least) {
    if (!s || !s->cols_mode) return 0;
    std::vector<int> todo;
    for (int i = 0; i < s->n_slots; ++i) {
        if (s->filled[(size_t)i] && !s->is_cols[(size_t)i]) todo.push_back(i);
    }
    if ((int)todo.size() < least) return 0;
    for (int slot : todo) s->turn_slot(slot, true);
    return (int)todo.size();
}

void slab_turn(ExpertSlab* s, const int* slots, int n) {
    if (!s || !s->cols_mode) return;
    for (int i = 0; i < n; ++i) {
        int slot = slots[i];
        if (slot >= 0 && slot < s->n_slots && s->filled[(size_t)slot] && !s->is_cols[(size_t)slot]) {
            s->turn_slot(slot, true);
        }
    }
}

void experts_run(ExpertSlab* s, dptr r, dptr z, int B, const int* n, const int* slots, const f32* weights, f32 clamp) {
    NC_CHECK(s && B >= 1 && B <= EXPERT_MAX_B && !s->cols_mode, "experts_run: invalid state");
    g_ep.ensure();

    std::vector<PairEntry> pe;
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < n[b]; ++k) {
            int slot = slots[b * s->top_k + k];
            NC_CHECK(s->filled[(size_t)slot], "experts_run: slot %d not filled", slot);
            pe.push_back(PairEntry{s->slot_addr(slot), (u32)b, (u32)b, weights[b * s->top_k + k], {0, 0, 0}});
        }
    }
    if (pe.empty()) {
        fill8(z, 0, (size_t)B * (size_t)s->latent * sizeof(f32));
        return;
    }

    dptr pairs_d = s->write_pairs(pe.data(), (int)pe.size());
    PushP1 p1{pairs_d, 0, r, s->g_scratch, (u32)s->latent, (u32)s->hidden, (u32)s->latent, (u32)pe.size(), clamp, 0};
    vk::dispatch(g_ep.p1, ((u32)s->hidden + 31u) / 32u, (u32)pe.size(), 1, p1);

    PushP2Row p2{pairs_d, 0, s->g_scratch, z, (u32)s->latent, (u32)s->hidden, (u32)pe.size(), 1u};
    vk::dispatch(g_ep.p2_row, ((u32)s->latent + 7u) / 8u, (u32)B, 1, p2);
}

SlabPairs slab_pairs(const ExpertSlab* s) {
    auto* mut = const_cast<ExpertSlab*>(s);
    if (!mut->listed_pairs) mut->listed_pairs = alloc(4096);
    return SlabPairs{mut->listed_pairs, s->top_k};
}

void experts_run_listed(ExpertSlab*, dptr, dptr, f32) {
    die("experts_run_listed: MTP listed path wired in Phase 3");
}

static void dispatch_experts_y_impl(ExpertSlab* s, dptr r, int r_stride, dptr Y, int n,
                                    const int* slots, const int* inputs, const int* rows, f32 clamp) {
    if (n <= 0) return;
    g_ep.ensure();

    std::vector<PairEntry> pe((size_t)n);
    for (int i = 0; i < n; ++i) {
        int slot = slots[i];
        NC_CHECK(s->filled[(size_t)slot], "experts_run_y: slot %d not filled", slot);
        if (s->cols_mode && !s->is_cols[(size_t)slot]) s->turn_slot(slot, true);
        pe[(size_t)i] = PairEntry{s->slot_addr(slot), inputs ? (u32)inputs[i] : 0u, (u32)rows[i], 1.0f, {0, 0, 0}};
    }

    dptr pairs_d = s->write_pairs(pe.data(), n);
    PushP1 p1{pairs_d, 0, r, s->g_scratch, (u32)s->latent, (u32)s->hidden, (u32)r_stride, (u32)n, clamp, 0};
    vk::dispatch(g_ep.p1, ((u32)s->hidden + 31u) / 32u, (u32)n, 1, p1);

    if (s->cols_mode) {
        PushP2Col p2{pairs_d, 0, s->g_scratch, Y, (u32)s->latent, (u32)s->hidden, (u32)n, 0u};
        vk::dispatch(g_ep.p2_col, ((u32)s->latent + 127u) / 128u, (u32)n, 1, p2);
    } else {
        PushP2Row p2{pairs_d, 0, s->g_scratch, Y, (u32)s->latent, (u32)s->hidden, (u32)n, 0u};
        vk::dispatch(g_ep.p2_row, ((u32)s->latent + 7u) / 8u, (u32)n, 1, p2);
    }
}

void experts_run_y(ExpertSlab* s, dptr r, dptr Y, int n, const int* slots, const int* rows, f32 clamp) {
    dispatch_experts_y_impl(s, r, s->latent, Y, n, slots, nullptr, rows, clamp);
}

void experts_run_y_pair(ExpertSlab* s, dptr r, int r_stride, dptr Y, int n, const int* slots, const int* inputs, const int* rows, f32 clamp) {
    dispatch_experts_y_impl(s, r, r_stride, Y, n, slots, inputs, rows, clamp);
}

void experts_run_y_batch(ExpertSlab* s, dptr r, int r_stride, dptr Y, int, int n, const int* slots, const int* inputs, const int* rows, f32 clamp) {
    dispatch_experts_y_impl(s, r, r_stride, Y, n, slots, inputs, rows, clamp);
}

// Early-queue tickets: clean fallback returning outcome=0 (caller immediately runs experts_run_y)
u32 experts_early_queue(ExpertSlab* s, dptr, dptr, f32, u32, int) {
    u32 t = s->next_ticket++;
    s->early_outcomes[t & 7u] = 0;
    return t;
}
void experts_early_release(ExpertSlab*, u32, int, const int*, const int*, const int*) {}
int  experts_early_outcome(const ExpertSlab* s, u32 ticket) { return s->early_outcomes[ticket & 7u]; }
void experts_early_prepare(ExpertSlab*, bool) { g_ep.ensure(); }
bool slab_ready(const ExpertSlab* s, int slot) { return s && slot >= 0 && slot < s->n_slots && s->filled[(size_t)slot] && (!s->cols_mode || s->is_cols[(size_t)slot]); }

int    slab_slots(const ExpertSlab* s) { return s ? s->n_slots : 0; }
int    slab_top_k(const ExpertSlab* s) { return s ? s->top_k : 0; }
size_t slab_record_bytes(const ExpertSlab* s) { return s ? s->rec_bytes : 0; }
bool   slab_filled(const ExpertSlab* s, int slot) { return s && slot >= 0 && slot < s->n_slots && s->filled[(size_t)slot] != 0; }
dptr   slab_slot_ptr(const ExpertSlab* s, int slot) { return s->slot_addr(slot); }
const ExpertTune& slab_tune(const ExpertSlab* s) { return s->tune; }

} // namespace nc::gpu
