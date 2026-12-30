// vk_vram_nvml.cpp — AMD RDNA 3/4 VRAM budget & telemetry (implements vram.h and nvml.h).
// Uses VK_EXT_memory_budget for real-time WDDM physical VRAM tracking (no NVIDIA NVML required).
#include "vram.h"
#include "nvml.h"
#include "vk_runtime.h"

#include <algorithm>
#include <atomic>
#include <mutex>

namespace nc::gpu {

// ================================================================================================ nvml.h (AMD Vulkan budget/telemetry)
namespace nvml {

static std::mutex g_mu;
static bool g_opened = false;

bool open() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!is_init()) return false;
    g_opened = true;
    return true;
}

Sample read() {
    Sample s{};
    if (!is_init()) return s;
    s.ok = true;
    s.name = device_name();
    return s;
}

bool memory_open(const char*) {
    return open();
}

bool memory(u64* total, u64* free) {
    if (!is_init()) return false;
    u64 tot = 0, fr = 0, bud = 0, use = 0;
    if (!vk::rt().query_vram_budget(&tot, &fr, &bud, &use)) return false;
    if (total) *total = tot;
    if (free) *free = fr;
    return true;
}

std::vector<const char*> throttle_reasons(u64) { return {}; }

const std::vector<const char*>& all_throttle_reasons() {
    static const std::vector<const char*> kReasons = {"power", "thermal", "hw_slowdown", "power_brake"};
    return kReasons;
}

std::string health_json(const Sample& s) {
    if (!s.ok) return "";
    return strf("\"gpu\":{\"name\":\"%s\"}", s.name.c_str());
}

std::string metrics_text(const Sample&) { return ""; }

} // namespace nvml

// ================================================================================================ vram.h
namespace {

std::mutex g_vram_mu;
bool g_phys_on = false;
size_t g_floor = 0;
size_t g_reserve = 0;
thread_local int g_budget_depth = 0;
bool (*g_dbg_reader)(u64* total, u64* free) = nullptr;

bool read_phys_mem(u64* total, u64* free) {
    if (g_dbg_reader) return g_dbg_reader(total, free);
    return nvml::memory(total, free);
}

} // namespace

std::string vram_phys_open(size_t floor, size_t reserve) {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    u64 tot = 0, fr = 0;
    if (!read_phys_mem(&tot, &fr) || tot == 0) {
        g_phys_on = false;
        return "VK_EXT_memory_budget unavailable";
    }
    g_floor = floor;
    g_reserve = reserve;
    g_phys_on = true;
    return "";
}

void vram_phys_close() {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    g_phys_on = false;
}

bool vram_phys_on() {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    return g_phys_on;
}

size_t vram_phys_floor() {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    return g_floor;
}

size_t vram_phys_free() {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    if (!g_phys_on) return 0;
    u64 tot = 0, fr = 0;
    if (!read_phys_mem(&tot, &fr)) return 0;
    return (size_t)fr;
}

bool vram_phys_check(size_t) {
    return vram_phys_on();
}

size_t vram_free() {
    if (g_budget_depth > 0) return mem_free();
    std::lock_guard<std::mutex> lk(g_vram_mu);
    if (!g_phys_on) return mem_free();
    u64 tot = 0, fr = 0;
    if (!read_phys_mem(&tot, &fr)) return mem_free();
    if (fr <= g_floor) return 0;
    const u64 avail = fr - g_floor + g_reserve;
    return (size_t)std::min<u64>(avail, tot);
}

bool vram_low() {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    if (!g_phys_on) return false;
    u64 tot = 0, fr = 0;
    if (!read_phys_mem(&tot, &fr)) return false;
    return fr < g_floor;
}

bool vram_phys_poll(size_t* free_bytes) {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    if (!g_phys_on) return false;
    u64 tot = 0, fr = 0;
    if (!read_phys_mem(&tot, &fr)) return false;
    if (free_bytes) *free_bytes = (size_t)fr;
    return true;
}

VramBudgetRule::VramBudgetRule() { g_budget_depth++; }
VramBudgetRule::~VramBudgetRule() { if (g_budget_depth > 0) g_budget_depth--; }

VramPhysRule::VramPhysRule() : depth(g_budget_depth) { g_budget_depth = 0; }
VramPhysRule::~VramPhysRule() { g_budget_depth = depth; }

void vram_dbg_set_reader(bool (*fn)(u64* total, u64* free)) {
    std::lock_guard<std::mutex> lk(g_vram_mu);
    g_dbg_reader = fn;
}

} // namespace nc::gpu
