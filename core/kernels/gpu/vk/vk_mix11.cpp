// vk_mix11.cpp — Vulkan 1.4 RDNA 3/4 implementation of mix11.h.
// On RDNA 3/4, BF16 matrices stay in clean native BF16 (or FP8/NVFP4) rather than CUDA packed-12/11.35b;
// mix11_close cleanly returns false ("A matrix outside them keeps the 12-bit form").
#include "mix11.h"

namespace nc::gpu {

Mix11Tune mix11_tune;

Mix11Stats mix11_stats() { return Mix11Stats{}; }

bool mix11_close(Mat&, std::string* why) {
    if (why) *why = "mix11 not used on Vulkan RDNA 3/4";
    return false;
}

bool mat_is_mix11(const Mat&) { return false; }

void mix11_reopen(Mat&) {}

size_t mix11_open_bytes(const Mat&) { return 0; }

Mat mix11_open(const Mat& m, dptr) { return m; }

void mix11_forget(dptr) {}

Mix11Kernel mix11_kernel(int) { return Mix11Kernel{0, 256}; }

const PackInfo* pack_find(const Mat&, const char*) { return nullptr; }
void pack_set(const PackInfo&) {}
void pack_drop(dptr) {}
int kernel_attr(Fn, int) { return 0; }
void mix11_mv(const PackInfo&, int, dptr, dptr, int) {
    die("mix11_mv: mix11 is not used on Vulkan RDNA 3/4");
}

} // namespace nc::gpu
