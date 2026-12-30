// Native Win32 implementation of NimbleChonk platform helpers (replaces Linux win_compat.cpp on Windows).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {

std::atomic<bool> g_rt_io_enabled{false};

inline int popcnt64(uint64_t x) {
    int c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
}

uint64_t filetime_to_u64(const FILETIME& ft) {
    return ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
}

} // namespace

void nc_platform_unpin_thread() {
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) || !proc_mask) {
        return;
    }
    // Leave CPU 0 free for OS / WDDM GPU IRQs when there are at least 4 logical CPUs.
    DWORD_PTR mask = proc_mask;
    if (popcnt64((uint64_t)mask) >= 4 && (mask & ~static_cast<DWORD_PTR>(1))) {
        mask &= ~static_cast<DWORD_PTR>(1);
    }
    SetThreadAffinityMask(GetCurrentThread(), mask);
    if (g_rt_io_enabled.load(std::memory_order_relaxed)) {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

void nc_platform_set_rt_io_thread(bool enable) {
    g_rt_io_enabled.store(enable, std::memory_order_relaxed);
}

int nc_platform_physical_cores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return 1;
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        return 1;
    }
    int cores = 0;
    DWORD off = 0;
    while (off < len) {
        auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) ++cores;
        if (info->Size == 0) break;
        off += info->Size;
    }
    return cores > 0 ? cores : 1;
}

double nc_platform_mem_available_gib() {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) return 0.0;
    return (double)st.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
}

double nc_platform_loadavg_1m() {
    static std::mutex mu;
    static bool has_prev = false;
    static uint64_t prev_idle = 0, prev_kernel = 0, prev_user = 0;
    static double ema_busy_cores = 0.0;
    static int n_logical = 0;

    std::lock_guard<std::mutex> lk(mu);
    if (n_logical == 0) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        n_logical = si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
    }

    FILETIME f_idle{}, f_kernel{}, f_user{};
    if (!GetSystemTimes(&f_idle, &f_kernel, &f_user)) return ema_busy_cores;
    const uint64_t idle = filetime_to_u64(f_idle);
    const uint64_t kernel = filetime_to_u64(f_kernel);
    const uint64_t user = filetime_to_u64(f_user);

    if (!has_prev) {
        prev_idle = idle;
        prev_kernel = kernel;
        prev_user = user;
        has_prev = true;
        return 0.0;
    }

    const uint64_t d_idle = idle - prev_idle;
    const uint64_t d_total = (kernel - prev_kernel) + (user - prev_user);
    if (d_total >= 1000000ull) { // >= 100 ms of total CPU time across logical cores
        prev_idle = idle;
        prev_kernel = kernel;
        prev_user = user;
        const double busy_frac = (d_total > d_idle) ? (double)(d_total - d_idle) / (double)d_total : 0.0;
        const double inst_cores = busy_frac * (double)n_logical;
        ema_busy_cores = (ema_busy_cores == 0.0) ? inst_cores : (0.85 * ema_busy_cores + 0.15 * inst_cores);
    }
    return ema_busy_cores;
}
