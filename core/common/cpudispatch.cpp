// cpudispatch.cpp — see cpudispatch.h.
#include "cpudispatch.h"

#ifdef _WIN32
#include <intrin.h>
#include <cstring>
#else
#include <cpuid.h>
#include <strings.h>
#endif

#include <atomic>
#include <cstdlib>

namespace nc {

namespace {

enum : unsigned { READY = 1, HW_AVX512 = 2, HW_BF16 = 4, HW_AVXVNNI = 8, USE_AVX512 = 16, USE_AVXVNNI = 32 };

unsigned detect_hw() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
#ifdef _WIN32
    int regs[4] = {};
    __cpuidex(regs, 0, 0);
    eax = (unsigned)regs[0];
    if (eax < 7) return 0;

    // Leaf 1: OSXSAVE (ECX bit 27), FMA (ECX bit 12)
    __cpuidex(regs, 1, 0);
    ecx = (unsigned)regs[2];
    if (!((ecx >> 27) & 1u)) return 0;
    const bool fma = (ecx >> 12) & 1u;

    // XCR0: bits 1 (SSE), 2 (AVX) => 0x06; plus 5 (opmask), 6 (ZMM_Hi256), 7 (Hi16_ZMM) => 0xE6
    const unsigned long long xcr0 = _xgetbv(0);
    const unsigned lo = (unsigned)(xcr0 & 0xFFFFFFFFull);
    if ((lo & 0x06u) != 0x06u) return 0;

    // Leaf 7, subleaf 0: AVX2 (EBX 5), BMI2 (EBX 8); AVX-512 F (EBX 16), BW (EBX 30), VL (EBX 31), VBMI (ECX 1), VNNI (ECX 11)
    __cpuidex(regs, 7, 0);
    eax = (unsigned)regs[0]; ebx = (unsigned)regs[1]; ecx = (unsigned)regs[2];
    const unsigned v3 = (1u << 5) | (1u << 8), v4 = (1u << 16) | (1u << 30) | (1u << 31), v4c = (1u << 1) | (1u << 11);
    const bool avx2 = fma && (ebx & v3) == v3;
    const bool avx512 = (lo & 0xE6u) == 0xE6u && (ebx & v4) == v4 && (ecx & v4c) == v4c;
    unsigned sub1 = 0;                               // Leaf 7, subleaf 1: AVX-VNNI (EAX 4), AVX512_BF16 (EAX 5)
    if (eax >= 1) { __cpuidex(regs, 7, 1); sub1 = (unsigned)regs[0]; }
    return (avx512 ? HW_AVX512 : 0u) | (avx512 && ((sub1 >> 5) & 1u) ? HW_BF16 : 0u) | (avx2 && ((sub1 >> 4) & 1u) ? HW_AVXVNNI : 0u);
#else
    __cpuid_count(0, 0, eax, ebx, ecx, edx);
    if (eax < 7) return 0;

    // Leaf 1: OSXSAVE (ECX bit 27), FMA (ECX bit 12)
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if (!((ecx >> 27) & 1u)) return 0;
    const bool fma = (ecx >> 12) & 1u;

    // XCR0: bits 1 (SSE), 2 (AVX) => 0x06; plus 5 (opmask), 6 (ZMM_Hi256), 7 (Hi16_ZMM) => 0xE6
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0x06u) != 0x06u) return 0;

    // Leaf 7, subleaf 0: AVX2 (EBX 5), BMI2 (EBX 8); AVX-512 F (EBX 16), BW (EBX 30), VL (EBX 31), VBMI (ECX 1), VNNI (ECX 11)
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const unsigned v3 = (1u << 5) | (1u << 8), v4 = (1u << 16) | (1u << 30) | (1u << 31), v4c = (1u << 1) | (1u << 11);
    const bool avx2 = fma && (ebx & v3) == v3;
    const bool avx512 = (lo & 0xE6u) == 0xE6u && (ebx & v4) == v4 && (ecx & v4c) == v4c;
    unsigned sub1 = 0;                               // Leaf 7, subleaf 1: AVX-VNNI (EAX 4), AVX512_BF16 (EAX 5)
    if (eax >= 1) __cpuid_count(7, 1, sub1, ebx, ecx, edx);
    return (avx512 ? HW_AVX512 : 0u) | (avx512 && ((sub1 >> 5) & 1u) ? HW_BF16 : 0u) | (avx2 && ((sub1 >> 4) & 1u) ? HW_AVXVNNI : 0u);
#endif
}

unsigned compute_state() {
    const unsigned hw = detect_hw();
    const char* v = std::getenv("NC_CPU_KERNEL");
    const bool avx2 = v && !strcasecmp(v, "avx2"), vnni = v && !strcasecmp(v, "avxvnni");
    unsigned use = 0;
    if ((hw & HW_AVX512) && !avx2 && !vnni) use = USE_AVX512;
    else if ((hw & HW_AVXVNNI) && !avx2) use = USE_AVXVNNI;
    return READY | hw | use;
}

std::atomic<unsigned> g_state{0};

unsigned load_state() {
    unsigned s = g_state.load(std::memory_order_acquire);
    if (!s) { s = compute_state(); g_state.store(s, std::memory_order_release); }
    return s;
}

} // namespace

bool cpu_has_avx512() { return (load_state() & HW_AVX512) != 0; }
bool cpu_has_avx512_bf16() { return (load_state() & HW_BF16) != 0; }
bool cpu_has_avxvnni() { return (load_state() & HW_AVXVNNI) != 0; }

bool cpu_use_avx512() { return (load_state() & USE_AVX512) != 0; }
bool cpu_use_avxvnni() { return (load_state() & USE_AVXVNNI) != 0; }
bool cpu_use_avx512_bf16() { return cpu_use_avx512() && cpu_has_avx512_bf16(); }

const char* cpu_kernel_name() { return cpu_use_avx512() ? "AVX-512" : cpu_use_avxvnni() ? "AVX-VNNI" : "AVX2"; }

void cpu_refresh_dispatch() { g_state.store(compute_state(), std::memory_order_release); }

} // namespace nc
