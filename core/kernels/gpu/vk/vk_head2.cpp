// vk_head2.cpp — Vulkan 1.4 implementation of head2.h and headdraft.h.
// On RDNA 3/4, head2_upload / draft_upload cleanly report unavailable in Phase 2 so Engine uses
// the exact BF16 / Q6_RHT64 linear::mv + gpu::logits_cand path (zero accuracy loss, zero extra VRAM).
// StateCopy is implemented natively via batched device-to-device copy().
#include "head2.h"
#include "headdraft.h"
#include "small.h"

#include <cstring>
#include <unordered_map>
#include <vector>

namespace nc::gpu {

// ================================================================================================ head2.h
bool head2_upload(const HostMat&, Head2Mat& m, std::string* why) {
    m = Head2Mat{};
    if (why) *why = "Vulkan backend uses direct linear::mv + logits_cand";
    return false;
}

void head2_release(Head2Mat& m) { m = Head2Mat{}; }
size_t head2_scratch_bytes(int rows, int cap2) { return cand_scratch_bytes(rows) + (size_t)cap2 * 8; }
size_t head2_part_count(int rows) { return (size_t)((rows + 255) / 256); }
dptr   head2_part(dptr scratch) { return scratch; }
void   head2_constants(int, int, float* k1, float* k2, float* kabs, float* bmax) {
    if (k1) *k1 = 0; if (k2) *k2 = 0; if (kabs) *kabs = 0; if (bmax) *bmax = 0;
}
void head2_full(const Head2Mat&, dptr, dptr) { die("head2_full called when head2_upload returned false"); }
void head2_full_batch(const Head2Mat&, dptr, dptr, int) { die("head2_full_batch called when head2_upload returned false"); }
void head2_coarse_logits_batch(const Head2Mat&, dptr, dptr, int) { die("head2_coarse_logits_batch called when head2_upload returned false"); }
void head2_select(const Head2Mat&, dptr, f32, dptr, dptr, int, dptr, int) { die("head2_select called when head2_upload returned false"); }
void head2_select_batch(const Head2Mat&, dptr, int, f32, dptr, dptr, dptr, int, dptr, size_t, int) { die("head2_select_batch called when head2_upload returned false"); }
void head2_tail(const Head2Mat&, dptr, f32, f32, dptr, dptr, int, dptr, int, dptr, int, const RankOrder&) { die("head2_tail called when head2_upload returned false"); }
void head2_coarse_debug(const Head2Mat&, dptr, dptr) {}

// ================================================================================================ headdraft.h
bool draft_upload(const HostMat&, const Head2Mat&, DraftMat& d, std::string* why, bool) {
    d = DraftMat{};
    if (why) *why = "Vulkan backend uses direct exact output head";
    return false;
}
void draft_release(DraftMat& d) { d = DraftMat{}; }
void draft_prepare(const DraftMat&, dptr, dptr, dptr) { die("draft_prepare called when draft_upload returned false"); }
void draft_rank(const DraftMat&, dptr, dptr) { die("draft_rank called when draft_upload returned false"); }
void draft_rank_some(const DraftMat&, int, dptr, dptr) { die("draft_rank_some called when draft_upload returned false"); }
void cert_piece(const Head2Mat&, const DraftMat&, dptr, dptr, dptr, dptr, int, int) { die("cert_piece called when draft_upload returned false"); }
void cert_pieces_asked(const Head2Mat&, const DraftMat&, dptr, dptr, dptr, dptr, int, int, dptr, u32, dptr, dptr) { die("cert_pieces_asked called when draft_upload returned false"); }

// ---- StateCopy (used by Engine for speculative rollback & Radix checkpoints!) ----
namespace {
static std::unordered_map<dptr, std::vector<std::pair<dptr, size_t>>> g_sc_map;
static u64 g_sc_next_id = 1;
} // namespace

StateCopy state_copy_create(const std::vector<std::pair<dptr, size_t>>& bufs) {
    StateCopy s{};
    s.tab = g_sc_next_id++;
    s.chunks = (int)bufs.size();
    for (const auto& p : bufs) s.bytes += p.second;
    g_sc_map[s.tab] = bufs;
    return s;
}

void state_copy_release(StateCopy& s) {
    if (s.tab) g_sc_map.erase(s.tab);
    s = StateCopy{};
}

void state_copy_run(const StateCopy& s, dptr block, bool restore) {
    auto it = g_sc_map.find(s.tab);
    if (it == g_sc_map.end()) return;
    size_t off = 0;
    for (const auto& p : it->second) {
        if (restore) copy(p.first, block + off, p.second);
        else         copy(block + off, p.first, p.second);
        off += p.second;
    }
}

} // namespace nc::gpu
