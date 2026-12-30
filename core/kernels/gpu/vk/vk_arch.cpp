// vk_arch.cpp — Runtime GPU architecture profile for AMD RDNA 3/4 Vulkan 1.4 backend.
#include "arch_dispatch.h"
#include "vk_runtime.h"

namespace nc::gpu {

const GpuKernelProfile& kernel_profile() {
    static GpuKernelProfile prof;
    static bool done = false;
    if (!done) {
        done = true;
        auto& r = vk::rt();
        prof.arch = GpuArch::Ada; // closest logical capability tier (no native FP8, WMMA FP16/BF16, Wave64)
        prof.name = "rdna3_vulkan";
        prof.sm = (int)r.device_id();
        prof.has_tc_bf16 = r.has_coop_matrix();
        prof.has_hw_e4m3 = false; // RDNA 3 lacks hardware FP8; uses LDS-LUT E4M3 / register-direct INT8
        prof.has_l2_evict_first = false;
        prof.has_nvfp4 = true; // Wave64 LDS-LUT256 E2M1 (562 GB/s measured on RX 7800 XT)
        prof.gemm_tc_bm_large = 128;
        prof.gemm_tc_bm_small = 64;
        prof.pexp_tc_default = r.has_coop_matrix() ? 1 : 0;
    }
    return prof;
}

std::string kernel_profile_desc() {
    const auto& p = kernel_profile();
    return strf("%s (0x%04x): %s, Wave64-LDS-LUT, AMD-Coherent-Doorbell",
                p.name, p.sm, p.has_tc_bf16 ? "WMMA-16x16x16" : "SIMT");
}

} // namespace nc::gpu
