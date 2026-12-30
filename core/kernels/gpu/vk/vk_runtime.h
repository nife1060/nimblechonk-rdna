// vk_runtime.h — Zero-SDK Vulkan 1.4 Compute runtime for AMD RDNA 3/4 (nimblechonkRDNA).
// Dynamically loads vulkan-1.dll from System32. Provides BDA device allocations, MT#7 AMD coherent
// host-mapped memory for sub-10us doorbell overlap, timeline-semaphore streams/events, and
// deferred single-CB command recording.
#pragma once

#include "cuda.h"
#include "graph.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nc::gpu::vk {

// ---- Minimal Khronos Vulkan 1.4 C-ABI types ----
using VkResult = i32;
using VkBool32 = u32;
using VkFlags = u32;
using VkFlags64 = u64;
using VkDeviceSize = u64;
using VkDeviceAddress = u64;

using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkCommandPool = void*;
using VkCommandBuffer = void*;

using VkFence = u64;
using VkSemaphore = u64;
using VkBuffer = u64;
using VkDeviceMemory = u64;
using VkShaderModule = u64;
using VkPipelineLayout = u64;
using VkPipeline = u64;
using VkPipelineCache = u64;
using VkDescriptorSetLayout = u64;

static constexpr u64 VK_NULL_H = 0;
static constexpr i32 VK_SUCCESS = 0;
static constexpr u32 VK_TRUE = 1;
static constexpr u32 VK_FALSE = 0;
static constexpr u32 VK_API_VERSION_1_4 = (1u << 22) | (4u << 12);

// Structure types
static constexpr u32 VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
static constexpr u32 VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
static constexpr u32 VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
static constexpr u32 VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
static constexpr u32 VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
static constexpr u32 VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
static constexpr u32 VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8;
static constexpr u32 VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO = 9;
static constexpr u32 VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
static constexpr u32 VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
static constexpr u32 VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
static constexpr u32 VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
static constexpr u32 VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
static constexpr u32 VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
static constexpr u32 VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
static constexpr u32 VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
static constexpr u32 VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 = 1000059006;
static constexpr u32 VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES = 1000177000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR = 1000181000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES = 1000207000;
static constexpr u32 VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO = 1000207002;
static constexpr u32 VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO = 1000207003;
static constexpr u32 VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO = 1000207004;
static constexpr u32 VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO = 1000207005;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES = 1000211000;
static constexpr u32 VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES = 1000225002;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_COHERENT_MEMORY_FEATURES_AMD = 1000229000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT = 1000237000;
static constexpr u32 VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES = 1000280000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES = 1000314002;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000;

// Flags
static constexpr u32 VK_QUEUE_GRAPHICS_BIT = 0x0001;
static constexpr u32 VK_QUEUE_COMPUTE_BIT  = 0x0002;
static constexpr u32 VK_QUEUE_TRANSFER_BIT = 0x0004;

static constexpr u32 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT    = 0x0001;
static constexpr u32 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT    = 0x0002;
static constexpr u32 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT   = 0x0004;
static constexpr u32 VK_MEMORY_PROPERTY_HOST_CACHED_BIT     = 0x0008;
static constexpr u32 VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD = 0x0040;
static constexpr u32 VK_MEMORY_PROPERTY_DEVICE_UNCACHED_AMD = 0x0080;

static constexpr u32 VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT = 0x0002;
static constexpr u32 VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x0001;
static constexpr u32 VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x0002;
static constexpr u32 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x0020;
static constexpr u32 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x00020000;

static constexpr u32 VK_SHADER_STAGE_COMPUTE_BIT = 0x0020;
static constexpr u32 VK_PIPELINE_BIND_POINT_COMPUTE = 1;
static constexpr u32 VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x0002;
static constexpr u32 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x0002;
static constexpr u32 VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x0001;

static constexpr u32 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x0800;
static constexpr u32 VK_PIPELINE_STAGE_TRANSFER_BIT       = 0x1000;
static constexpr u32 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT   = 0x10000;

static constexpr u32 VK_ACCESS_SHADER_READ_BIT    = 0x0020;
static constexpr u32 VK_ACCESS_SHADER_WRITE_BIT   = 0x0040;
static constexpr u32 VK_ACCESS_TRANSFER_READ_BIT  = 0x0800;
static constexpr u32 VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000;
static constexpr u32 VK_ACCESS_MEMORY_READ_BIT    = 0x8000;
static constexpr u32 VK_ACCESS_MEMORY_WRITE_BIT   = 0x10000;

static constexpr u32 VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2;
static constexpr u32 VK_SEMAPHORE_TYPE_TIMELINE = 1;

struct VkSpecializationMapEntry {
    u32 constantID = 0;
    u32 offset = 0;
    size_t size = 0;
};

struct VkSpecializationInfo {
    u32 mapEntryCount = 0;
    const VkSpecializationMapEntry* pMapEntries = nullptr;
    size_t dataSize = 0;
    const void* pData = nullptr;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset = 0;
    VkDeviceSize dstOffset = 0;
    VkDeviceSize size = 0;
};

struct VkMemoryBarrier {
    u32 sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const void* pNext = nullptr;
    VkFlags srcAccessMask = 0;
    VkFlags dstAccessMask = 0;
};

// Resolved buffer location for a BDA device pointer (dptr)
struct ResolvedBuf {
    VkBuffer buf = VK_NULL_H;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    void* host_ptr = nullptr; // non-null if mapped (alloc_mapped / alloc_pinned)
};

struct Runtime {
    // Pipeline management (created once, cached for process lifetime; layout has 256B compute push constants)
    VkPipeline create_pipeline(const u32* spv, size_t spv_bytes,
                               u32 req_subgroup_size = 0,
                               const VkSpecializationInfo* spec = nullptr);
    void destroy_pipeline(VkPipeline p);

    // Command recording on the calling thread's current stream (deferred single-CB batching)
    void dispatch(VkPipeline pipe, u32 gx, u32 gy, u32 gz,
                  const void* push_data, u32 push_bytes,
                  bool barrier_after = true);
    void barrier();

    // Pointer resolution (works for any dptr returned by alloc / try_alloc / alloc_mapped / alloc_pinned + offset)
    bool resolve_device(dptr p, ResolvedBuf* out);
    bool resolve_host(const void* p, ResolvedBuf* out);

    // Hardware properties & calibrated clock
    double gpu_clock_mhz() const; // calibrated clockRealtimeEXT() frequency (~97.5-100 MHz on RX 7800 XT)
    u32    us_to_ticks(u32 us) const;
    bool   has_amd_coherent() const;
    bool   has_coop_matrix() const;
    u32    vendor_id() const;
    u32    device_id() const;
    u32    subgroup_size() const;

    // Memory budget query (VK_EXT_memory_budget on VRAM heap)
    bool   query_vram_budget(u64* total_bytes, u64* free_bytes, u64* budget_bytes, u64* usage_bytes);
};

// Returns the initialized Vulkan 1.4 runtime (calls nc::gpu::init() if needed).
Runtime& rt();

// Helper for typed push-constant dispatch
template <class PushT>
inline void dispatch(VkPipeline pipe, u32 gx, u32 gy, u32 gz, const PushT& pc, bool barrier_after = true) {
    static_assert(sizeof(PushT) <= 256, "Push constant exceeds 256-byte RDNA 3 hardware limit");
    rt().dispatch(pipe, gx, gy, gz, &pc, (u32)sizeof(PushT), barrier_after);
}

} // namespace nc::gpu::vk
