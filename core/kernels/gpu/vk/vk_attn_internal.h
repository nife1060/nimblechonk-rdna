// vk_attn_internal.h — Shared internal AttCore & pipeline access between vk_attn.cpp and vk_attnb.cpp.
#pragma once

#include "attn.h"
#include "vk_runtime.h"

namespace nc::gpu {

static constexpr int kAttnMaxSplits = 64;

struct AttCore {
    AttDims dims{};
    AttOpts opts{};
    int max_ctx = 0;
    int cap = 0;
    int len = 0;

    dptr qn_w = 0, qn_b = 0;
    dptr kn_w = 0, kn_b = 0;

    // FP32 cache arrays
    dptr K = 0, V = 0, IK = 0;
    // FP8 cache arrays
    dptr KV8 = 0, IK8 = 0;
    void* KV8_host = nullptr; // non-null if opts.host_kv
    int kv8_stride = 0;
    int ik8_stride = 0;
    size_t bytes_committed = 0;

    // Borrowed cache pointer (attn_lend)
    const AttCore* lent = nullptr;

    // Decode scratch for B <= 8
    dptr scores = 0;
    dptr sel = 0;
    dptr part = 0;
};

// Shared internal dispatchers implemented in vk_attn.cpp
void vk_attn_dispatch_select(dptr scores_addr, dptr sel_addr, int nq, int pos0, int scores_stride, int topk);
void vk_attn_dispatch_flash(const AttCore* a, dptr qkv, dptr sel_addr, dptr part_addr, dptr o,
                            int nq, int pos0, int max_splits);

} // namespace nc::gpu
