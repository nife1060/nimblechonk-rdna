// vk_cuda.cpp — Vulkan 1.4 RDNA 3/4 implementation of vk_runtime.h, cuda.h, and graph.h.
// Zero Vulkan SDK dependency: dynamically loads vulkan-1.dll from System32.
// Uses dedicated async compute queue (QF 1), 64-bit BDA device pointers, timeline-semaphore
// streams/events, MT#7 VK_AMD_device_coherent_memory for alloc_mapped doorbells, and
// deferred single-CB command recording.

#include "vk_runtime.h"

#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace nc::gpu {

// ================================================================================================ Internal Vulkan C-ABI structs & procs
namespace vk {
namespace {

struct VkApplicationInfo {
    u32 sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    const void* pNext = nullptr;
    const char* pApplicationName = "nimblechonkRDNA";
    u32 applicationVersion = 1;
    const char* pEngineName = "nimblechonkRDNA";
    u32 engineVersion = 1;
    u32 apiVersion = VK_API_VERSION_1_4;
};

struct VkInstanceCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    const VkApplicationInfo* pApplicationInfo = nullptr;
    u32 enabledLayerCount = 0;
    const char* const* ppEnabledLayerNames = nullptr;
    u32 enabledExtensionCount = 0;
    const char* const* ppEnabledExtensionNames = nullptr;
};

struct VkPhysicalDeviceProperties {
    u32 apiVersion;
    u32 driverVersion;
    u32 vendorID;
    u32 deviceID;
    u32 deviceType;
    char deviceName[256];
    u8 pipelineCacheUUID[16];
    u8 limits_and_sparse[544];
};

struct VkPhysicalDeviceFeatures {
    VkBool32 flags[55] = {};
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    u32 queueCount;
    u32 timestampValidBits;
    u32 minImageTransferGranularity[3];
};

struct VkMemoryType {
    VkFlags propertyFlags;
    u32 heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
    u32 memoryTypeCount;
    VkMemoryType memoryTypes[32];
    u32 memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    void* pNext = nullptr;
    VkDeviceSize heapBudget[16] = {};
    VkDeviceSize heapUsage[16] = {};
};

struct VkPhysicalDeviceMemoryProperties2 {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    void* pNext = nullptr;
    VkPhysicalDeviceMemoryProperties memoryProperties{};
};

struct VkExtensionProperties {
    char extensionName[256];
    u32 specVersion;
};

struct VkDeviceQueueCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    u32 queueFamilyIndex = 0;
    u32 queueCount = 1;
    const f32* pQueuePriorities = nullptr;
};

struct VkDeviceCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    u32 queueCreateInfoCount = 0;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos = nullptr;
    u32 enabledLayerCount = 0;
    const char* const* ppEnabledLayerNames = nullptr;
    u32 enabledExtensionCount = 0;
    const char* const* ppEnabledExtensionNames = nullptr;
    const VkPhysicalDeviceFeatures* pEnabledFeatures = nullptr;
};

struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    void* pNext = nullptr;
    VkBool32 bufferDeviceAddress = VK_TRUE;
    VkBool32 bufferDeviceAddressCaptureReplay = VK_FALSE;
    VkBool32 bufferDeviceAddressMultiDevice = VK_FALSE;
};

struct VkPhysicalDeviceVulkanMemoryModelFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    void* pNext = nullptr;
    VkBool32 vulkanMemoryModel = VK_TRUE;
    VkBool32 vulkanMemoryModelDeviceScope = VK_TRUE;
    VkBool32 vulkanMemoryModelAvailabilityVisibilityChains = VK_FALSE;
};

struct VkPhysicalDeviceTimelineSemaphoreFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    void* pNext = nullptr;
    VkBool32 timelineSemaphore = VK_TRUE;
};

struct VkPhysicalDeviceShaderClockFeaturesKHR {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
    void* pNext = nullptr;
    VkBool32 shaderSubgroupClock = VK_TRUE;
    VkBool32 shaderDeviceClock = VK_TRUE;
};

struct VkPhysicalDeviceCoherentMemoryFeaturesAMD {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_COHERENT_MEMORY_FEATURES_AMD;
    void* pNext = nullptr;
    VkBool32 deviceCoherentMemory = VK_TRUE;
};

struct VkPhysicalDeviceShaderFloat16Int8Features {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    void* pNext = nullptr;
    VkBool32 shaderFloat16 = VK_TRUE;
    VkBool32 shaderInt8 = VK_TRUE;
};

struct VkPhysicalDevice16BitStorageFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    void* pNext = nullptr;
    VkBool32 storageBuffer16BitAccess = VK_TRUE;
    VkBool32 uniformAndStorageBuffer16BitAccess = VK_FALSE;
    VkBool32 storagePushConstant16 = VK_FALSE;
    VkBool32 storageInputOutput16 = VK_FALSE;
};

struct VkPhysicalDevice8BitStorageFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    void* pNext = nullptr;
    VkBool32 storageBuffer8BitAccess = VK_TRUE;
    VkBool32 uniformAndStorageBuffer8BitAccess = VK_FALSE;
    VkBool32 storagePushConstant8 = VK_FALSE;
};

struct VkPhysicalDeviceSubgroupSizeControlFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
    void* pNext = nullptr;
    VkBool32 subgroupSizeControl = VK_TRUE;
    VkBool32 computeFullSubgroups = VK_TRUE;
};

struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    void* pNext = nullptr;
    VkBool32 shaderIntegerDotProduct = VK_TRUE;
};

struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    u32 sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    void* pNext = nullptr;
    VkBool32 cooperativeMatrix = VK_TRUE;
    VkBool32 cooperativeMatrixRobustBufferAccess = VK_FALSE;
};

struct VkBufferCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    VkDeviceSize size = 0;
    VkFlags usage = 0;
    u32 sharingMode = 0;
    u32 queueFamilyIndexCount = 0;
    const u32* pQueueFamilyIndices = nullptr;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    u32 memoryTypeBits;
};

struct VkMemoryAllocateFlagsInfo {
    u32 sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    const void* pNext = nullptr;
    VkFlags flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    u32 deviceMask = 0;
};

struct VkMemoryAllocateInfo {
    u32 sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    const void* pNext = nullptr;
    VkDeviceSize allocationSize = 0;
    u32 memoryTypeIndex = 0;
};

struct VkBufferDeviceAddressInfo {
    u32 sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    const void* pNext = nullptr;
    VkBuffer buffer = VK_NULL_H;
};

struct VkShaderModuleCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    size_t codeSize = 0;
    const u32* pCode = nullptr;
};

struct VkPushConstantRange {
    VkFlags stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    u32 offset = 0;
    u32 size = 0;
};

struct VkPipelineLayoutCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    u32 setLayoutCount = 0;
    const VkDescriptorSetLayout* pSetLayouts = nullptr;
    u32 pushConstantRangeCount = 0;
    const VkPushConstantRange* pPushConstantRanges = nullptr;
};

struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    const void* pNext = nullptr;
    u32 requiredSubgroupSize = 64;
};

struct VkPipelineShaderStageCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    VkFlags stage = VK_SHADER_STAGE_COMPUTE_BIT;
    VkShaderModule module = VK_NULL_H;
    const char* pName = "main";
    const void* pSpecializationInfo = nullptr;
};

struct VkComputePipelineCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout = VK_NULL_H;
    VkPipeline basePipelineHandle = VK_NULL_H;
    i32 basePipelineIndex = -1;
};

struct VkCommandPoolCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    u32 queueFamilyIndex = 0;
};

struct VkCommandBufferAllocateInfo {
    u32 sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    const void* pNext = nullptr;
    VkCommandPool commandPool = nullptr;
    u32 level = 0;
    u32 commandBufferCount = 1;
};

struct VkCommandBufferBeginInfo {
    u32 sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    const void* pNext = nullptr;
    VkFlags flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const void* pInheritanceInfo = nullptr;
};

struct VkSemaphoreTypeCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    const void* pNext = nullptr;
    u32 semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    u64 initialValue = 0;
};

struct VkSemaphoreCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
};

struct VkTimelineSemaphoreSubmitInfo {
    u32 sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    const void* pNext = nullptr;
    u32 waitSemaphoreValueCount = 0;
    const u64* pWaitSemaphoreValues = nullptr;
    u32 signalSemaphoreValueCount = 0;
    const u64* pSignalSemaphoreValues = nullptr;
};

struct VkSemaphoreWaitInfo {
    u32 sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
    u32 semaphoreCount = 0;
    const VkSemaphore* pSemaphores = nullptr;
    const u64* pValues = nullptr;
};

struct VkSubmitInfo {
    u32 sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    const void* pNext = nullptr;
    u32 waitSemaphoreCount = 0;
    const VkSemaphore* pWaitSemaphores = nullptr;
    const VkFlags* pWaitDstStageMask = nullptr;
    u32 commandBufferCount = 0;
    const VkCommandBuffer* pCommandBuffers = nullptr;
    u32 signalSemaphoreCount = 0;
    const VkSemaphore* pSignalSemaphores = nullptr;
};

// Function pointer table
#define VK_FN(ret, name, ...) static ret (__stdcall *pfn_##name)(__VA_ARGS__) = nullptr
VK_FN(void*, vkGetInstanceProcAddr, VkInstance, const char*);
VK_FN(void*, vkGetDeviceProcAddr, VkDevice, const char*);
VK_FN(VkResult, vkCreateInstance, const VkInstanceCreateInfo*, const void*, VkInstance*);
VK_FN(void, vkDestroyInstance, VkInstance, const void*);
VK_FN(VkResult, vkEnumeratePhysicalDevices, VkInstance, u32*, VkPhysicalDevice*);
VK_FN(void, vkGetPhysicalDeviceProperties, VkPhysicalDevice, VkPhysicalDeviceProperties*);
VK_FN(void, vkGetPhysicalDeviceFeatures, VkPhysicalDevice, VkPhysicalDeviceFeatures*);
VK_FN(void, vkGetPhysicalDeviceQueueFamilyProperties, VkPhysicalDevice, u32*, VkQueueFamilyProperties*);
VK_FN(void, vkGetPhysicalDeviceMemoryProperties, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
VK_FN(void, vkGetPhysicalDeviceMemoryProperties2, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VK_FN(VkResult, vkEnumerateDeviceExtensionProperties, VkPhysicalDevice, const char*, u32*, VkExtensionProperties*);
VK_FN(VkResult, vkCreateDevice, VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
VK_FN(void, vkDestroyDevice, VkDevice, const void*);
VK_FN(void, vkGetDeviceQueue, VkDevice, u32, u32, VkQueue*);
VK_FN(VkResult, vkDeviceWaitIdle, VkDevice);
VK_FN(VkResult, vkCreateBuffer, VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
VK_FN(void, vkDestroyBuffer, VkDevice, VkBuffer, const void*);
VK_FN(void, vkGetBufferMemoryRequirements, VkDevice, VkBuffer, VkMemoryRequirements*);
VK_FN(VkResult, vkAllocateMemory, VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
VK_FN(void, vkFreeMemory, VkDevice, VkDeviceMemory, const void*);
VK_FN(VkResult, vkBindBufferMemory, VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
VK_FN(VkResult, vkMapMemory, VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
VK_FN(void, vkUnmapMemory, VkDevice, VkDeviceMemory);
VK_FN(VkDeviceAddress, vkGetBufferDeviceAddress, VkDevice, const VkBufferDeviceAddressInfo*);
VK_FN(VkResult, vkCreateShaderModule, VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
VK_FN(void, vkDestroyShaderModule, VkDevice, VkShaderModule, const void*);
VK_FN(VkResult, vkCreatePipelineLayout, VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
VK_FN(void, vkDestroyPipelineLayout, VkDevice, VkPipelineLayout, const void*);
VK_FN(VkResult, vkCreateComputePipelines, VkDevice, VkPipelineCache, u32, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
VK_FN(void, vkDestroyPipeline, VkDevice, VkPipeline, const void*);
VK_FN(VkResult, vkCreateCommandPool, VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
VK_FN(void, vkDestroyCommandPool, VkDevice, VkCommandPool, const void*);
VK_FN(VkResult, vkAllocateCommandBuffers, VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
VK_FN(VkResult, vkResetCommandBuffer, VkCommandBuffer, VkFlags);
VK_FN(VkResult, vkBeginCommandBuffer, VkCommandBuffer, const VkCommandBufferBeginInfo*);
VK_FN(VkResult, vkEndCommandBuffer, VkCommandBuffer);
VK_FN(void, vkCmdBindPipeline, VkCommandBuffer, u32, VkPipeline);
VK_FN(void, vkCmdPushConstants, VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, const void*);
VK_FN(void, vkCmdDispatch, VkCommandBuffer, u32, u32, u32);
VK_FN(void, vkCmdCopyBuffer, VkCommandBuffer, VkBuffer, VkBuffer, u32, const VkBufferCopy*);
VK_FN(void, vkCmdFillBuffer, VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
VK_FN(void, vkCmdPipelineBarrier, VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, const VkMemoryBarrier*, u32, const void*, u32, const void*);
VK_FN(VkResult, vkCreateSemaphore, VkDevice, const VkSemaphoreCreateInfo*, const void*, VkSemaphore*);
VK_FN(void, vkDestroySemaphore, VkDevice, VkSemaphore, const void*);
VK_FN(VkResult, vkGetSemaphoreCounterValue, VkDevice, VkSemaphore, u64*);
VK_FN(VkResult, vkWaitSemaphores, VkDevice, const VkSemaphoreWaitInfo*, u64);
VK_FN(VkResult, vkQueueSubmit, VkQueue, u32, const VkSubmitInfo*, VkFence);
VK_FN(VkResult, vkQueueWaitIdle, VkQueue);

using VkQueryPool = u64;
struct VkQueryPoolCreateInfo {
    u32 sType = 11; // VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
    const void* pNext = nullptr;
    VkFlags flags = 0;
    u32 queryType = 2; // VK_QUERY_TYPE_TIMESTAMP
    u32 queryCount = 0;
    VkFlags pipelineStatistics = 0;
};
VK_FN(VkResult, vkCreateQueryPool, VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*);
VK_FN(void, vkCmdResetQueryPool, VkCommandBuffer, VkQueryPool, u32, u32);
VK_FN(void, vkCmdWriteTimestamp, VkCommandBuffer, u32, VkQueryPool, u32);
VK_FN(VkResult, vkGetQueryPoolResults, VkDevice, VkQueryPool, u32, u32, size_t, void*, VkDeviceSize, VkFlags);

static std::atomic<DeviceLostFn> g_lost_fn{nullptr};

static void vk_ck(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    if (r == -4 /* VK_ERROR_DEVICE_LOST */) {
        if (DeviceLostFn f = g_lost_fn.load()) {
            char msg[256];
            snprintf(msg, sizeof msg, "Vulkan VK_ERROR_DEVICE_LOST in %s", what);
            f(r, msg);
        }
    }
    die("Vulkan error %d in %s", (int)r, what);
}
#define VK_CK(expr) vk_ck((expr), #expr)

// ---- Allocation tracking ----
struct AllocRec {
    dptr addr = 0;
    size_t size = 0;
    VkBuffer buf = VK_NULL_H;
    VkDeviceMemory mem = VK_NULL_H;
    void* host = nullptr;
    bool is_vram = false;
    bool is_pinned = false;
};

// ---- Stream & Event state (timeline semaphore backed) ----
static constexpr int kRingSize = 16;

struct StreamImpl {
    VkQueue queue = nullptr;
    VkCommandPool pool = nullptr;
    VkCommandBuffer cbs[kRingSize] = {};
    u64 cb_done_seq[kRingSize] = {};
    int ring_idx = 0;

    VkSemaphore sem = VK_NULL_H;
    u64 next_seq = 0;
    u64 submitted_seq = 0;
    bool recording = false;
    VkPipeline bound_pipe = VK_NULL_H;
    u32 cmd_count = 0;

    // Optional NC_VK_PROF=1 hardware timestamp pools (zero overhead when disabled)
    static constexpr u32 kProfQueries = 2048;
    VkQueryPool qpool[kRingSize] = {};
    struct ProfSpan { VkPipeline pipe; u32 q0, q1; };
    std::vector<ProfSpan> prof_spans[kRingSize];
    u32 prof_cursor = 0;

    std::vector<VkSemaphore> wait_sems;
    std::vector<u64> wait_vals;
    std::vector<VkFlags> wait_stages;
    bool destroyed = false;
};

struct EventImpl {
    StreamImpl* stream = nullptr;
    VkSemaphore sem = VK_NULL_H;
    u64 val = 0;
    bool recorded = false;
    double host_ts_ms = 0.0; // fallback timing
};

// ---- Global Vulkan state ----
struct State {
    bool init = false;
    HMODULE dll = nullptr;
    VkInstance inst = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice dev = nullptr;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPipelineLayout layout = VK_NULL_H;

    u32 qfam = 0;
    u32 q_count = 1;
    VkQueue q_main = nullptr;
    VkQueue q_copy = nullptr;

    u32 vram_heap_idx = 0;
    u64 vram_total = 0;
    int mt_vram = -1;
    int mt_pinned = -1;
    int mt_mapped_wb = -1;
    int mt_mapped_wc = -1;

    bool has_amd_coh = false;
    bool has_coop_mat = false;
    bool has_mem_budget = false;
    double clock_mhz = 97.5; // calibrated for RX 7800 XT (timestampPeriod = 10 ns -> ~97.5-100 MHz)

    std::mutex mu;
    std::map<dptr, AllocRec> dev_allocs;
    std::map<uintptr_t, AllocRec> host_allocs;

    // Reusable host-cached staging buffer for sync upload/download
    AllocRec staging{};
    std::mutex staging_mu;

    // Active streams (0 = default stream)
    StreamImpl* default_stream = nullptr;
    std::vector<StreamImpl*> streams;
    std::mutex stream_mu;

    std::atomic<u64> dev_bytes{0};
    std::atomic<u64> launches{0};
    double last_alloc_ms = 0.0;

    bool prof_on = false;
    std::mutex prof_mu;
    struct PipeProf { size_t spv_bytes = 0; u64 calls = 0; u64 ticks = 0; };
    std::map<VkPipeline, PipeProf> pipe_prof;
    u64 prof_submits = 0;
    double prof_submit_ms = 0.0;
};

static State g_st;
static Runtime g_rt;
static thread_local StreamImpl* tl_stream = nullptr;
static thread_local dptr tl_run_if = 0;
static thread_local int tl_graph_depth = 0;
static thread_local bool tl_graph_paused = false;

static double qpc_ms() {
    static double scale = []() {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return 1e3 / (double)f.QuadPart;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * scale;
}

static int find_mt(u32 type_bits, u32 req, u32 forbid = 0) {
    for (u32 i = 0; i < g_st.mem_props.memoryTypeCount; ++i) {
        if (!(type_bits & (1u << i))) continue;
        u32 f = g_st.mem_props.memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0) return (int)i;
    }
    return -1;
}

static void harvest_prof(StreamImpl* s, int idx) {
    if (!g_st.prof_on || !s->qpool[idx] || s->prof_spans[idx].empty()) return;
    const u32 nq = std::min<u32>(StreamImpl::kProfQueries, (u32)s->prof_spans[idx].size() * 2u);
    std::vector<u64> ts(nq, 0);
    if (pfn_vkGetQueryPoolResults(g_st.dev, s->qpool[idx], 0, nq, ts.size() * sizeof(u64),
                                  ts.data(), sizeof(u64), 1u /* VK_QUERY_RESULT_64_BIT */) == VK_SUCCESS) {
        std::lock_guard<std::mutex> lk(g_st.prof_mu);
        for (const auto& sp : s->prof_spans[idx]) {
            if (sp.q1 < nq && ts[sp.q1] >= ts[sp.q0]) {
                auto& pp = g_st.pipe_prof[sp.pipe];
                pp.calls++;
                pp.ticks += (ts[sp.q1] - ts[sp.q0]);
            }
        }
    }
    s->prof_spans[idx].clear();
}

static const char* spv_size_name(size_t b) {
    switch (b) {
        case 20108: return "attn_append";
        case 20812: return "attn_flash";
        case 10760: return "attn_score/pexp_red";
        case 12008: return "attn_select";
        case 14548: return "attnb_score";
        case 6960:  return "batch_ops";
        case 15084: return "dflash_taps";
        case 12360: return "expert_p1";
        case 17212: return "expert_p2_col";
        case 17656: return "expert_p2_row";
        case 8820:  return "expert_turn_w2";
        case 40164: return "gdp_step";
        case 22496: return "gemm_f32_simt";
        case 21580: return "gemm_wmma";
        case 15716: return "linear_ffn_cols";
        case 12444: return "linear_mv_bf16";
        case 13260: return "linear_mv_fp8";
        case 11324: return "linear_mv_nvfp4";
        case 9060:  return "linear_rht";
        case 23728: return "mtp_ops";
        case 14164: return "mtp_q2";
        case 23100: return "pexp_wmma";
        case 15052: return "small_add_rmsnorm";
        case 23504: return "small_cand";
        case 5072:  return "small_host";
        case 13128: return "small_moes";
        case 15552: return "small_resn";
        default:    return "unknown";
    }
}

static void dump_vk_prof() {
    if (!g_st.prof_on || !g_st.init) return;
    if (g_st.q_main) pfn_vkQueueWaitIdle(g_st.q_main);
    for (auto* s : g_st.streams) {
        for (int i = 0; i < kRingSize; ++i) harvest_prof(s, i);
    }
    struct Row { std::string name; size_t sz; u64 calls; double ms; };
    std::vector<Row> rows;
    double tot_ms = 0.0;
    const double tick_ms = 1.0 / (g_st.clock_mhz * 1e3); // ticks -> ms (at 97.5 MHz, 1 tick = 10.26 ns -> 1e-5 ms)
    for (const auto& kv : g_st.pipe_prof) {
        double ms = (double)kv.second.ticks * tick_ms;
        tot_ms += ms;
        rows.push_back(Row{spv_size_name(kv.second.spv_bytes), kv.second.spv_bytes, kv.second.calls, ms});
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ms > b.ms; });
    fprintf(stderr, "\n=== NC_VK_PROF GPU Hardware Timestamp Breakdown ===\n");
    fprintf(stderr, "  vkQueueSubmits: %llu (CPU submit time: %.1f ms, avg %.1f us/submit)\n",
            (unsigned long long)g_st.prof_submits, g_st.prof_submit_ms,
            g_st.prof_submits ? (g_st.prof_submit_ms * 1000.0 / g_st.prof_submits) : 0.0);
    fprintf(stderr, "  Total GPU shader active time: %.1f ms\n", tot_ms);
    for (const auto& r : rows) {
        if (r.calls == 0) continue;
        fprintf(stderr, "  %-20s (spv=%5zu) : %7llu calls | %8.2f ms (%5.1f%%) | %6.1f us/call\n",
                r.name.c_str(), r.sz, (unsigned long long)r.calls, r.ms,
                tot_ms > 0 ? 100.0 * r.ms / tot_ms : 0.0,
                r.ms * 1000.0 / (double)r.calls);
    }
}

static StreamImpl* create_stream_impl(VkQueue q) {
    auto* s = new StreamImpl();
    s->queue = q;
    VkCommandPoolCreateInfo cpci{};
    cpci.queueFamilyIndex = g_st.qfam;
    VK_CK(pfn_vkCreateCommandPool(g_st.dev, &cpci, nullptr, &s->pool));
    VkCommandBufferAllocateInfo cbai{};
    cbai.commandPool = s->pool;
    cbai.commandBufferCount = kRingSize;
    VK_CK(pfn_vkAllocateCommandBuffers(g_st.dev, &cbai, s->cbs));

    VkSemaphoreTypeCreateInfo stci{};
    VkSemaphoreCreateInfo sci{};
    sci.pNext = &stci;
    VK_CK(pfn_vkCreateSemaphore(g_st.dev, &sci, nullptr, &s->sem));

    if (g_st.prof_on && pfn_vkCreateQueryPool) {
        VkQueryPoolCreateInfo qci{};
        qci.queryCount = StreamImpl::kProfQueries;
        for (int i = 0; i < kRingSize; ++i) {
            VK_CK(pfn_vkCreateQueryPool(g_st.dev, &qci, nullptr, &s->qpool[i]));
        }
    }

    std::lock_guard<std::mutex> lk(g_st.stream_mu);
    g_st.streams.push_back(s);
    return s;
}

static void wait_sem(VkSemaphore sem, u64 val) {
    if (val == 0) return;
    u64 cur = 0;
    VK_CK(pfn_vkGetSemaphoreCounterValue(g_st.dev, sem, &cur));
    if (cur >= val) return;
    VkSemaphoreWaitInfo wi{};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &val;
    VK_CK(pfn_vkWaitSemaphores(g_st.dev, &wi, 60000000000ull)); // 60 s guard
}

static StreamImpl* active_stream() {
    return tl_stream ? tl_stream : g_st.default_stream;
}

static VkCommandBuffer ensure_recording(StreamImpl* s) {
    if (!s->recording) {
        int idx = s->ring_idx;
        if (s->cb_done_seq[idx] > 0) {
            wait_sem(s->sem, s->cb_done_seq[idx]);
            harvest_prof(s, idx);
        }
        VK_CK(pfn_vkResetCommandBuffer(s->cbs[idx], 0));
        VkCommandBufferBeginInfo bi{};
        VK_CK(pfn_vkBeginCommandBuffer(s->cbs[idx], &bi));
        if (g_st.prof_on && s->qpool[idx]) {
            pfn_vkCmdResetQueryPool(s->cbs[idx], s->qpool[idx], 0, StreamImpl::kProfQueries);
            s->prof_cursor = 0;
        }
        s->recording = true;
        s->bound_pipe = VK_NULL_H;
        s->cmd_count = 0;
    }
    return s->cbs[s->ring_idx];
}

static void flush_stream_impl(StreamImpl* s, bool wait_done = false) {
    if (!s) return;
    if (s->recording) {
        int idx = s->ring_idx;
        VK_CK(pfn_vkEndCommandBuffer(s->cbs[idx]));
        u64 sig_val = ++s->next_seq;

        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.waitSemaphoreValueCount = (u32)s->wait_vals.size();
        tsi.pWaitSemaphoreValues = s->wait_vals.empty() ? nullptr : s->wait_vals.data();
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &sig_val;

        VkSubmitInfo si{};
        si.pNext = &tsi;
        si.waitSemaphoreCount = (u32)s->wait_sems.size();
        si.pWaitSemaphores = s->wait_sems.empty() ? nullptr : s->wait_sems.data();
        si.pWaitDstStageMask = s->wait_stages.empty() ? nullptr : s->wait_stages.data();
        si.commandBufferCount = 1;
        si.pCommandBuffers = &s->cbs[idx];
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &s->sem;

        double t_sub0 = g_st.prof_on ? qpc_ms() : 0.0;
        VK_CK(pfn_vkQueueSubmit(s->queue, 1, &si, VK_NULL_H));
        if (g_st.prof_on) {
            g_st.prof_submits++;
            g_st.prof_submit_ms += (qpc_ms() - t_sub0);
        }
        s->submitted_seq = sig_val;
        s->cb_done_seq[idx] = sig_val;
        s->ring_idx = (idx + 1) % kRingSize;
        s->recording = false;
        s->bound_pipe = VK_NULL_H;
        s->cmd_count = 0;
        s->wait_sems.clear();
        s->wait_vals.clear();
        s->wait_stages.clear();
    }
    if (wait_done && s->submitted_seq > 0) {
        wait_sem(s->sem, s->submitted_seq);
    }
}

static bool alloc_buffer_raw(size_t bytes, int mt, bool map_host, bool is_vram, bool is_pinned, AllocRec& out, bool die_on_oom) {
    const size_t sz = std::max<size_t>((bytes + 255u) & ~size_t(255u), 256u);
    VkBufferCreateInfo bci{};
    bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf = VK_NULL_H;
    VkResult r = pfn_vkCreateBuffer(g_st.dev, &bci, nullptr, &buf);
    if (r != VK_SUCCESS) {
        if (die_on_oom) vk_ck(r, "vkCreateBuffer");
        return false;
    }
    VkMemoryRequirements mr{};
    pfn_vkGetBufferMemoryRequirements(g_st.dev, buf, &mr);

    int use_mt = mt;
    if (use_mt < 0 || !(mr.memoryTypeBits & (1u << use_mt))) {
        use_mt = find_mt(mr.memoryTypeBits, is_vram ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                                    : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    }
    if (use_mt < 0) {
        pfn_vkDestroyBuffer(g_st.dev, buf, nullptr);
        if (die_on_oom) die("Vulkan: no compatible memory type for %zu bytes", bytes);
        return false;
    }

    VkMemoryAllocateFlagsInfo afi{};
    VkMemoryAllocateInfo mai{};
    mai.pNext = &afi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = (u32)use_mt;
    VkDeviceMemory mem = VK_NULL_H;
    r = pfn_vkAllocateMemory(g_st.dev, &mai, nullptr, &mem);
    if (r != VK_SUCCESS) {
        pfn_vkDestroyBuffer(g_st.dev, buf, nullptr);
        if (die_on_oom) die("Vulkan OOM allocating %zu bytes (err=%d)", bytes, (int)r);
        return false;
    }
    VK_CK(pfn_vkBindBufferMemory(g_st.dev, buf, mem, 0));

    VkBufferDeviceAddressInfo bdai{};
    bdai.buffer = buf;
    dptr addr = pfn_vkGetBufferDeviceAddress(g_st.dev, &bdai);

    void* host = nullptr;
    if (map_host) {
        VK_CK(pfn_vkMapMemory(g_st.dev, mem, 0, sz, 0, &host));
    }

    out = AllocRec{addr, sz, buf, mem, host, is_vram, is_pinned};
    if (is_vram) {
        g_st.dev_bytes.fetch_add((u64)mr.size, std::memory_order_relaxed);
        g_st.last_alloc_ms = qpc_ms();
    }
    return true;
}

static void free_buffer_raw(AllocRec& rec) {
    if (rec.host) {
        pfn_vkUnmapMemory(g_st.dev, rec.mem);
        rec.host = nullptr;
    }
    if (rec.buf) {
        pfn_vkDestroyBuffer(g_st.dev, rec.buf, nullptr);
        rec.buf = VK_NULL_H;
    }
    if (rec.mem) {
        pfn_vkFreeMemory(g_st.dev, rec.mem, nullptr);
        rec.mem = VK_NULL_H;
    }
    if (rec.is_vram) {
        u64 cur = g_st.dev_bytes.load(std::memory_order_relaxed);
        g_st.dev_bytes.store(cur > rec.size ? cur - rec.size : 0, std::memory_order_relaxed);
    }
}

static void ensure_staging(size_t need) {
    if (g_st.staging.size >= need) return;
    if (g_st.staging.buf) {
        sync();
        free_buffer_raw(g_st.staging);
    }
    size_t cap = std::max<size_t>(need, 64ull << 20);
    alloc_buffer_raw(cap, g_st.mt_pinned, true, false, true, g_st.staging, true);
}

static void cmd_compute_barrier_impl(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    pfn_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
}

static void cmd_barrier_impl(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    pfn_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
}

} // namespace

// ================================================================================================ Runtime methods
Runtime& rt() {
    if (!g_st.init) nc::gpu::init();
    return g_rt;
}

VkPipeline Runtime::create_pipeline(const u32* spv, size_t spv_bytes, u32 req_subgroup_size,
                                    const VkSpecializationInfo* spec) {
    VkShaderModuleCreateInfo smci{};
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule mod = VK_NULL_H;
    VK_CK(pfn_vkCreateShaderModule(g_st.dev, &smci, nullptr, &mod));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo ssci{};
    ssci.requiredSubgroupSize = req_subgroup_size;

    VkComputePipelineCreateInfo pci{};
    pci.stage.module = mod;
    pci.stage.pSpecializationInfo = spec;
    if (req_subgroup_size == 32 || req_subgroup_size == 64) {
        pci.stage.pNext = &ssci;
        pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    pci.layout = g_st.layout;

    VkPipeline pipe = VK_NULL_H;
    VK_CK(pfn_vkCreateComputePipelines(g_st.dev, VK_NULL_H, 1, &pci, nullptr, &pipe));
    pfn_vkDestroyShaderModule(g_st.dev, mod, nullptr);
    if (g_st.prof_on) {
        std::lock_guard<std::mutex> lk(g_st.prof_mu);
        g_st.pipe_prof[pipe].spv_bytes = spv_bytes;
    }
    return pipe;
}

void Runtime::destroy_pipeline(VkPipeline p) {
    if (p && g_st.dev) pfn_vkDestroyPipeline(g_st.dev, p, nullptr);
}

void Runtime::dispatch(VkPipeline pipe, u32 gx, u32 gy, u32 gz,
                       const void* push_data, u32 push_bytes, bool barrier_after) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    StreamImpl* s = active_stream();
    VkCommandBuffer cb = ensure_recording(s);
    if (s->bound_pipe != pipe) {
        pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        s->bound_pipe = pipe;
    }
    if (push_data && push_bytes > 0) {
        pfn_vkCmdPushConstants(cb, g_st.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    bool do_prof = g_st.prof_on && s->qpool[s->ring_idx] && (s->prof_cursor + 2u <= StreamImpl::kProfQueries);
    u32 q0 = 0, q1 = 0;
    if (do_prof) {
        q0 = s->prof_cursor++;
        q1 = s->prof_cursor++;
        pfn_vkCmdWriteTimestamp(cb, 0x0001 /* TOP_OF_PIPE */, s->qpool[s->ring_idx], q0);
    }
    pfn_vkCmdDispatch(cb, gx, gy, gz);
    if (do_prof) {
        pfn_vkCmdWriteTimestamp(cb, 0x2000 /* BOTTOM_OF_PIPE */, s->qpool[s->ring_idx], q1);
        s->prof_spans[s->ring_idx].push_back({pipe, q0, q1});
    }
    if (barrier_after) cmd_compute_barrier_impl(cb);
    s->cmd_count++;
    g_st.launches.fetch_add(1, std::memory_order_relaxed);
}

void Runtime::barrier() {
    StreamImpl* s = active_stream();
    if (!s->recording) return;
    cmd_barrier_impl(s->cbs[s->ring_idx]);
}

bool Runtime::resolve_device(dptr p, ResolvedBuf* out) {
    std::lock_guard<std::mutex> lk(g_st.mu);
    auto it = g_st.dev_allocs.upper_bound(p);
    if (it == g_st.dev_allocs.begin()) return false;
    --it;
    const AllocRec& r = it->second;
    if (p < r.addr || p >= r.addr + r.size) return false;
    if (out) {
        out->buf = r.buf;
        out->offset = p - r.addr;
        out->size = r.size - (p - r.addr);
        out->host_ptr = r.host ? (void*)((u8*)r.host + (p - r.addr)) : nullptr;
    }
    return true;
}

bool Runtime::resolve_host(const void* p, ResolvedBuf* out) {
    uintptr_t hp = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_st.mu);
    auto it = g_st.host_allocs.upper_bound(hp);
    if (it == g_st.host_allocs.begin()) return false;
    --it;
    const AllocRec& r = it->second;
    uintptr_t base = (uintptr_t)r.host;
    if (hp < base || hp >= base + r.size) return false;
    if (out) {
        out->buf = r.buf;
        out->offset = hp - base;
        out->size = r.size - (hp - base);
        out->host_ptr = (void*)p;
    }
    return true;
}

double Runtime::gpu_clock_mhz() const { return g_st.clock_mhz; }
u32    Runtime::us_to_ticks(u32 us) const {
    double t = (double)us * g_st.clock_mhz;
    return (t > 4e9) ? 0xFFFFFFFFu : (u32)std::max(1.0, t);
}
bool Runtime::has_amd_coherent() const { return g_st.has_amd_coh; }
bool Runtime::has_coop_matrix() const { return g_st.has_coop_mat; }
u32  Runtime::vendor_id() const { return g_st.props.vendorID; }
u32  Runtime::device_id() const { return g_st.props.deviceID; }
u32  Runtime::subgroup_size() const { return 64u; }

bool Runtime::query_vram_budget(u64* total_bytes, u64* free_bytes, u64* budget_bytes, u64* usage_bytes) {
    if (!g_st.init) return false;
    if (total_bytes) *total_bytes = g_st.vram_total;
    if (g_st.has_mem_budget && pfn_vkGetPhysicalDeviceMemoryProperties2) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{};
        VkPhysicalDeviceMemoryProperties2 mp2{};
        mp2.pNext = &bud;
        pfn_vkGetPhysicalDeviceMemoryProperties2(g_st.phys, &mp2);
        const u32 h = g_st.vram_heap_idx;
        const u64 b = bud.heapBudget[h];
        const u64 u = bud.heapUsage[h];
        if (budget_bytes) *budget_bytes = b;
        if (usage_bytes) *usage_bytes = u;
        if (free_bytes) *free_bytes = (b > u) ? (b - u) : 0;
        return true;
    }
    const u64 used = g_st.dev_bytes.load(std::memory_order_relaxed);
    const u64 fr = g_st.vram_total > used ? g_st.vram_total - used : 0;
    if (budget_bytes) *budget_bytes = g_st.vram_total;
    if (usage_bytes) *usage_bytes = used;
    if (free_bytes) *free_bytes = fr;
    return true;
}

} // namespace vk

// ================================================================================================ Public nc::gpu (cuda.h)
void init(const char*) {
    if (vk::g_st.init) return;
    using namespace vk;

    g_st.dll = LoadLibraryA("vulkan-1.dll");
    if (!g_st.dll) die("vulkan-1.dll not found: an AMD/Vulkan 1.4 graphics driver is required");
    pfn_vkGetInstanceProcAddr = (decltype(pfn_vkGetInstanceProcAddr))(void*)GetProcAddress(g_st.dll, "vkGetInstanceProcAddr");
    if (!pfn_vkGetInstanceProcAddr) die("Vulkan: vkGetInstanceProcAddr missing");

    auto gi = [&](const char* n, auto& fp) {
        fp = (std::remove_reference_t<decltype(fp)>)pfn_vkGetInstanceProcAddr(g_st.inst, n);
        if (!fp) die("Vulkan: missing instance proc %s", n);
    };
    auto gd = [&](const char* n, auto& fp) {
        fp = (std::remove_reference_t<decltype(fp)>)pfn_vkGetDeviceProcAddr(g_st.dev, n);
        if (!fp) die("Vulkan: missing device proc %s", n);
    };

    gi("vkCreateInstance", pfn_vkCreateInstance);
    VkApplicationInfo ai{};
    VkInstanceCreateInfo ici{};
    ici.pApplicationInfo = &ai;
    VK_CK(pfn_vkCreateInstance(&ici, nullptr, &g_st.inst));

    gi("vkDestroyInstance", pfn_vkDestroyInstance);
    gi("vkEnumeratePhysicalDevices", pfn_vkEnumeratePhysicalDevices);
    gi("vkGetPhysicalDeviceProperties", pfn_vkGetPhysicalDeviceProperties);
    gi("vkGetPhysicalDeviceFeatures", pfn_vkGetPhysicalDeviceFeatures);
    gi("vkGetPhysicalDeviceQueueFamilyProperties", pfn_vkGetPhysicalDeviceQueueFamilyProperties);
    gi("vkGetPhysicalDeviceMemoryProperties", pfn_vkGetPhysicalDeviceMemoryProperties);
    gi("vkEnumerateDeviceExtensionProperties", pfn_vkEnumerateDeviceExtensionProperties);
    gi("vkCreateDevice", pfn_vkCreateDevice);
    gi("vkGetDeviceProcAddr", pfn_vkGetDeviceProcAddr);
    pfn_vkGetPhysicalDeviceMemoryProperties2 = (decltype(pfn_vkGetPhysicalDeviceMemoryProperties2))
        pfn_vkGetInstanceProcAddr(g_st.inst, "vkGetPhysicalDeviceMemoryProperties2");

    u32 ndev = 0;
    VK_CK(pfn_vkEnumeratePhysicalDevices(g_st.inst, &ndev, nullptr));
    if (ndev == 0) die("Vulkan: no physical GPUs found");
    std::vector<VkPhysicalDevice> devs(ndev);
    VK_CK(pfn_vkEnumeratePhysicalDevices(g_st.inst, &ndev, devs.data()));

    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        pfn_vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            g_st.phys = d;
            g_st.props = p;
            break;
        }
    }
    if (!g_st.phys) {
        g_st.phys = devs[0];
        pfn_vkGetPhysicalDeviceProperties(g_st.phys, &g_st.props);
    }

    // Keep calibrated RDNA 3/4 realtime clock (97.5 MHz measured in Phase 0 on RX 7800 XT);
    // do not read hardcoded blind offsets into VkPhysicalDeviceLimits.
    g_st.clock_mhz = 97.5;

    // Query supported device extensions
    u32 nexts = 0;
    VK_CK(pfn_vkEnumerateDeviceExtensionProperties(g_st.phys, nullptr, &nexts, nullptr));
    std::vector<VkExtensionProperties> ext_list(nexts);
    VK_CK(pfn_vkEnumerateDeviceExtensionProperties(g_st.phys, nullptr, &nexts, ext_list.data()));
    auto has_ext = [&](const char* name) {
        for (const auto& e : ext_list) if (strcmp(e.extensionName, name) == 0) return true;
        return false;
    };

    g_st.has_amd_coh = has_ext("VK_AMD_device_coherent_memory");
    g_st.has_coop_mat = has_ext("VK_KHR_cooperative_matrix");
    g_st.has_mem_budget = has_ext("VK_EXT_memory_budget");
    const bool has_clk = has_ext("VK_KHR_shader_clock");

    // Pick dedicated async compute queue family if available (QF 1 on RX 7800 XT)
    u32 nq = 0;
    pfn_vkGetPhysicalDeviceQueueFamilyProperties(g_st.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qps(nq);
    pfn_vkGetPhysicalDeviceQueueFamilyProperties(g_st.phys, &nq, qps.data());
    g_st.qfam = 0;
    bool found_dedicated = false;
    for (u32 i = 0; i < nq; ++i) {
        if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            g_st.qfam = i;
            found_dedicated = true;
            break;
        }
    }
    if (!found_dedicated) {
        for (u32 i = 0; i < nq; ++i) {
            if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g_st.qfam = i; break; }
        }
    }
    g_st.q_count = std::min<u32>(qps[g_st.qfam].queueCount, 2u);

    // Memory types & VRAM heap
    pfn_vkGetPhysicalDeviceMemoryProperties(g_st.phys, &g_st.mem_props);
    for (u32 i = 0; i < g_st.mem_props.memoryTypeCount; ++i) {
        const auto& mt = g_st.mem_props.memoryTypes[i];
        const u32 f = mt.propertyFlags;
        const bool dev = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        const bool host = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        const bool coh = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        const bool cached = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        const bool amd_coh = (f & (VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_AMD)) ==
                             (VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_AMD);
        const bool any_amd = (f & 0xC0u) != 0;
        const u64 hsz = g_st.mem_props.memoryHeaps[mt.heapIndex].size;

        if (dev && !host && !any_amd && hsz > g_st.vram_total) {
            g_st.mt_vram = (int)i;
            g_st.vram_heap_idx = mt.heapIndex;
            g_st.vram_total = hsz;
        }
        if (!dev && host && coh && cached && !any_amd && g_st.mt_pinned < 0) {
            g_st.mt_pinned = (int)i;
        }
        if (!dev && host && coh && cached && amd_coh && g_st.mt_mapped_wb < 0) {
            g_st.mt_mapped_wb = (int)i;
        }
        if (!dev && host && coh && !cached && amd_coh && g_st.mt_mapped_wc < 0) {
            g_st.mt_mapped_wc = (int)i;
        }
    }
    if (g_st.mt_vram < 0) {
        g_st.mt_vram = find_mt(~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0xC0u);
        if (g_st.mt_vram >= 0) {
            g_st.vram_heap_idx = g_st.mem_props.memoryTypes[g_st.mt_vram].heapIndex;
            g_st.vram_total = g_st.mem_props.memoryHeaps[g_st.vram_heap_idx].size;
        }
    }
    if (g_st.mt_pinned < 0) g_st.mt_pinned = find_mt(~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0xC0u);
    if (g_st.mt_mapped_wb < 0) g_st.mt_mapped_wb = g_st.mt_pinned;
    if (g_st.mt_mapped_wc < 0) g_st.mt_mapped_wc = find_mt(~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);

    // Feature chain
    VkPhysicalDeviceFeatures core_feats{};
    pfn_vkGetPhysicalDeviceFeatures(g_st.phys, &core_feats);
    core_feats.flags[0] = VK_FALSE; // robustBufferAccess = false for peak bandwidth

    std::vector<const char*> exts;
    if (has_clk) exts.push_back("VK_KHR_shader_clock");
    if (g_st.has_amd_coh) exts.push_back("VK_AMD_device_coherent_memory");
    if (g_st.has_coop_mat) exts.push_back("VK_KHR_cooperative_matrix");
    if (g_st.has_mem_budget) exts.push_back("VK_EXT_memory_budget");

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coop{};
    VkPhysicalDeviceCoherentMemoryFeaturesAMD f_amd{};
    VkPhysicalDeviceShaderClockFeaturesKHR f_clk{};
    VkPhysicalDeviceShaderIntegerDotProductFeatures f_idp{};
    VkPhysicalDeviceSubgroupSizeControlFeatures f_sub{};
    VkPhysicalDevice8BitStorageFeatures f_8{};
    VkPhysicalDevice16BitStorageFeatures f_16{};
    VkPhysicalDeviceShaderFloat16Int8Features f_f16i8{};
    VkPhysicalDeviceTimelineSemaphoreFeatures f_tsem{};
    VkPhysicalDeviceVulkanMemoryModelFeatures f_vmm{};
    VkPhysicalDeviceBufferDeviceAddressFeatures f_bda{};

    void* chain = nullptr;
    auto push_feat = [&](auto& f) { f.pNext = chain; chain = &f; };
    if (g_st.has_coop_mat) push_feat(f_coop);
    if (g_st.has_amd_coh) push_feat(f_amd);
    if (has_clk) push_feat(f_clk);
    push_feat(f_idp);
    push_feat(f_sub);
    push_feat(f_8);
    push_feat(f_16);
    push_feat(f_f16i8);
    push_feat(f_tsem);
    push_feat(f_vmm);
    push_feat(f_bda);

    f32 prios[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci{};
    qci.queueFamilyIndex = g_st.qfam;
    qci.queueCount = g_st.q_count;
    qci.pQueuePriorities = prios;

    VkDeviceCreateInfo dci{};
    dci.pNext = chain;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (u32)exts.size();
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    dci.pEnabledFeatures = &core_feats;
    VK_CK(pfn_vkCreateDevice(g_st.phys, &dci, nullptr, &g_st.dev));

    gd("vkDestroyDevice", pfn_vkDestroyDevice);
    gd("vkGetDeviceQueue", pfn_vkGetDeviceQueue);
    gd("vkDeviceWaitIdle", pfn_vkDeviceWaitIdle);
    gd("vkCreateBuffer", pfn_vkCreateBuffer);
    gd("vkDestroyBuffer", pfn_vkDestroyBuffer);
    gd("vkGetBufferMemoryRequirements", pfn_vkGetBufferMemoryRequirements);
    gd("vkAllocateMemory", pfn_vkAllocateMemory);
    gd("vkFreeMemory", pfn_vkFreeMemory);
    gd("vkBindBufferMemory", pfn_vkBindBufferMemory);
    gd("vkMapMemory", pfn_vkMapMemory);
    gd("vkUnmapMemory", pfn_vkUnmapMemory);
    gd("vkGetBufferDeviceAddress", pfn_vkGetBufferDeviceAddress);
    gd("vkCreateShaderModule", pfn_vkCreateShaderModule);
    gd("vkDestroyShaderModule", pfn_vkDestroyShaderModule);
    gd("vkCreatePipelineLayout", pfn_vkCreatePipelineLayout);
    gd("vkDestroyPipelineLayout", pfn_vkDestroyPipelineLayout);
    gd("vkCreateComputePipelines", pfn_vkCreateComputePipelines);
    gd("vkDestroyPipeline", pfn_vkDestroyPipeline);
    gd("vkCreateCommandPool", pfn_vkCreateCommandPool);
    gd("vkDestroyCommandPool", pfn_vkDestroyCommandPool);
    gd("vkAllocateCommandBuffers", pfn_vkAllocateCommandBuffers);
    gd("vkResetCommandBuffer", pfn_vkResetCommandBuffer);
    gd("vkBeginCommandBuffer", pfn_vkBeginCommandBuffer);
    gd("vkEndCommandBuffer", pfn_vkEndCommandBuffer);
    gd("vkCmdBindPipeline", pfn_vkCmdBindPipeline);
    gd("vkCmdPushConstants", pfn_vkCmdPushConstants);
    gd("vkCmdDispatch", pfn_vkCmdDispatch);
    gd("vkCmdCopyBuffer", pfn_vkCmdCopyBuffer);
    gd("vkCmdFillBuffer", pfn_vkCmdFillBuffer);
    gd("vkCmdPipelineBarrier", pfn_vkCmdPipelineBarrier);
    gd("vkCreateSemaphore", pfn_vkCreateSemaphore);
    gd("vkDestroySemaphore", pfn_vkDestroySemaphore);
    gd("vkGetSemaphoreCounterValue", pfn_vkGetSemaphoreCounterValue);
    gd("vkWaitSemaphores", pfn_vkWaitSemaphores);
    gd("vkQueueSubmit", pfn_vkQueueSubmit);
    gd("vkQueueWaitIdle", pfn_vkQueueWaitIdle);
    if (const char* ep = std::getenv("NC_VK_PROF"); ep && ep[0] == '1') {
        g_st.prof_on = true;
        gd("vkCreateQueryPool", pfn_vkCreateQueryPool);
        gd("vkCmdResetQueryPool", pfn_vkCmdResetQueryPool);
        gd("vkCmdWriteTimestamp", pfn_vkCmdWriteTimestamp);
        gd("vkGetQueryPoolResults", pfn_vkGetQueryPoolResults);
        std::atexit(dump_vk_prof);
    }

    pfn_vkGetDeviceQueue(g_st.dev, g_st.qfam, 0, &g_st.q_main);
    pfn_vkGetDeviceQueue(g_st.dev, g_st.qfam, g_st.q_count > 1 ? 1u : 0u, &g_st.q_copy);

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 256;
    VkPipelineLayoutCreateInfo plci{};
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VK_CK(pfn_vkCreatePipelineLayout(g_st.dev, &plci, nullptr, &g_st.layout));

    g_st.default_stream = create_stream_impl(g_st.q_main);
    g_st.init = true;
}

bool is_init() { return vk::g_st.init; }

static std::string g_kc_dir, g_kc_desc = "Vulkan SPIR-V embedded (no runtime compile cache)";
void set_kernel_cache(const std::vector<std::string>&, u64) {}
std::string kernel_cache_dir() { return g_kc_dir; }
std::string kernel_cache_desc() { return g_kc_desc; }
const char* device_name() { return vk::g_st.init ? vk::g_st.props.deviceName : ""; }
int arch() { return 110; } // RDNA 3 (gfx1101)
bool is_device_lost_error(int code) { return code == -4; }
void set_device_lost_handler(DeviceLostFn f) { vk::g_lost_fn.store(f); }

size_t mem_free() {
    u64 tot = 0, fr = 0, bud = 0, use = 0;
    if (!vk::rt().query_vram_budget(&tot, &fr, &bud, &use)) return 0;
    return (size_t)fr;
}
size_t mem_total() { return (size_t)vk::g_st.vram_total; }
std::string pci_bus_id() { return ""; }
u64 device_bytes() { return vk::g_st.dev_bytes.load(std::memory_order_relaxed); }
void device_note(long long bytes) {
    if (bytes > 0) vk::g_st.dev_bytes.fetch_add((u64)bytes, std::memory_order_relaxed);
    else if (bytes < 0) {
        u64 sub = (u64)(-bytes);
        u64 cur = vk::g_st.dev_bytes.load(std::memory_order_relaxed);
        vk::g_st.dev_bytes.store(cur > sub ? cur - sub : 0, std::memory_order_relaxed);
    }
}
double device_alloc_ms() { return vk::g_st.last_alloc_ms; }

dptr try_alloc(size_t bytes) {
    if (!vk::g_st.init) init();
    vk::AllocRec rec{};
    if (!vk::alloc_buffer_raw(bytes, vk::g_st.mt_vram, false, true, false, rec, false)) return 0;
    std::lock_guard<std::mutex> lk(vk::g_st.mu);
    vk::g_st.dev_allocs[rec.addr] = rec;
    return rec.addr;
}

dptr alloc(size_t bytes) {
    if (!vk::g_st.init) init();
    vk::AllocRec rec{};
    vk::alloc_buffer_raw(bytes, vk::g_st.mt_vram, false, true, false, rec, true);
    std::lock_guard<std::mutex> lk(vk::g_st.mu);
    vk::g_st.dev_allocs[rec.addr] = rec;
    return rec.addr;
}

void release(dptr p) {
    if (!p) return;
    sync();
    vk::AllocRec rec{};
    {
        std::lock_guard<std::mutex> lk(vk::g_st.mu);
        auto it = vk::g_st.dev_allocs.find(p);
        if (it == vk::g_st.dev_allocs.end()) return;
        rec = it->second;
        vk::g_st.dev_allocs.erase(it);
        if (rec.host) vk::g_st.host_allocs.erase((uintptr_t)rec.host);
    }
    vk::free_buffer_raw(rec);
}

void* alloc_pinned(size_t bytes) {
    if (!vk::g_st.init) init();
    vk::AllocRec rec{};
    vk::alloc_buffer_raw(bytes, vk::g_st.mt_pinned, true, false, true, rec, true);
    std::lock_guard<std::mutex> lk(vk::g_st.mu);
    vk::g_st.host_allocs[(uintptr_t)rec.host] = rec;
    vk::g_st.dev_allocs[rec.addr] = rec;
    return rec.host;
}

void* alloc_mapped(size_t bytes, dptr* dev, bool write_combined) {
    if (!vk::g_st.init) init();
    vk::AllocRec rec{};
    const int mt = write_combined ? vk::g_st.mt_mapped_wc : vk::g_st.mt_mapped_wb;
    vk::alloc_buffer_raw(bytes, mt, true, false, true, rec, true);
    if (dev) *dev = rec.addr;
    std::lock_guard<std::mutex> lk(vk::g_st.mu);
    vk::g_st.host_allocs[(uintptr_t)rec.host] = rec;
    vk::g_st.dev_allocs[rec.addr] = rec;
    return rec.host;
}

void free_pinned(void* p) {
    if (!p) return;
    vk::AllocRec rec{};
    {
        std::lock_guard<std::mutex> lk(vk::g_st.mu);
        auto it = vk::g_st.host_allocs.find((uintptr_t)p);
        if (it == vk::g_st.host_allocs.end()) return;
        rec = it->second;
        vk::g_st.host_allocs.erase(it);
        vk::g_st.dev_allocs.erase(rec.addr);
    }
    vk::free_buffer_raw(rec);
}

bool host_register(void*, size_t) { return false; }
void host_unregister(void*) {}

void upload(dptr dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    vk::ResolvedBuf rb{};
    if (!vk::rt().resolve_device(dst, &rb)) die("gpu::upload: unknown dst dptr 0x%llx", (unsigned long long)dst);
    vk::StreamImpl* s = vk::active_stream();
    if (rb.host_ptr) {
        vk::flush_stream_impl(s, true);
        memcpy(rb.host_ptr, src, bytes);
        return;
    }
    // Chunked staging upload ordered on current stream
    std::lock_guard<std::mutex> lk(vk::g_st.staging_mu);
    const size_t chunk = std::min<size_t>(bytes, 64ull << 20);
    vk::ensure_staging(chunk);
    const u8* sp = (const u8*)src;
    size_t off = 0;
    while (off < bytes) {
        const size_t take = std::min<size_t>(bytes - off, chunk);
        memcpy(vk::g_st.staging.host, sp + off, take);
        vk::VkCommandBuffer cb = vk::ensure_recording(s);
        vk::VkBufferCopy reg{0, rb.offset + off, take};
        vk::pfn_vkCmdCopyBuffer(cb, vk::g_st.staging.buf, rb.buf, 1, &reg);
        vk::cmd_barrier_impl(cb);
        vk::flush_stream_impl(s, true);
        off += take;
    }
}

void download(void* dst, dptr src, size_t bytes) {
    if (bytes == 0) return;
    vk::ResolvedBuf rb{};
    if (!vk::rt().resolve_device(src, &rb)) die("gpu::download: unknown src dptr 0x%llx", (unsigned long long)src);
    vk::StreamImpl* s = vk::active_stream();
    if (rb.host_ptr) {
        vk::flush_stream_impl(s, true);
        memcpy(dst, rb.host_ptr, bytes);
        return;
    }
    std::lock_guard<std::mutex> lk(vk::g_st.staging_mu);
    const size_t chunk = std::min<size_t>(bytes, 64ull << 20);
    vk::ensure_staging(chunk);
    u8* dp = (u8*)dst;
    size_t off = 0;
    while (off < bytes) {
        const size_t take = std::min<size_t>(bytes - off, chunk);
        vk::VkCommandBuffer cb = vk::ensure_recording(s);
        vk::VkBufferCopy reg{rb.offset + off, 0, take};
        vk::pfn_vkCmdCopyBuffer(cb, rb.buf, vk::g_st.staging.buf, 1, &reg);
        vk::cmd_barrier_impl(cb);
        vk::flush_stream_impl(s, true);
        memcpy(dp + off, vk::g_st.staging.host, take);
        off += take;
    }
}

void copy(dptr dst, dptr src, size_t bytes) {
    if (bytes == 0) return;
    vk::ResolvedBuf rsrc{}, rdst{};
    if (!vk::rt().resolve_device(src, &rsrc)) die("gpu::copy: unknown src dptr 0x%llx", (unsigned long long)src);
    if (!vk::rt().resolve_device(dst, &rdst)) die("gpu::copy: unknown dst dptr 0x%llx", (unsigned long long)dst);
    vk::StreamImpl* s = vk::active_stream();
    vk::VkCommandBuffer cb = vk::ensure_recording(s);
    vk::VkBufferCopy reg{rsrc.offset, rdst.offset, bytes};
    vk::pfn_vkCmdCopyBuffer(cb, rsrc.buf, rdst.buf, 1, &reg);
    vk::cmd_barrier_impl(cb);
}

void fill8(dptr dst, u8 value, size_t bytes) {
    if (bytes == 0) return;
    vk::ResolvedBuf rb{};
    if (!vk::rt().resolve_device(dst, &rb)) die("gpu::fill8: unknown dst dptr 0x%llx", (unsigned long long)dst);
    if ((rb.offset & 3u) == 0 && (bytes & 3u) == 0) {
        vk::StreamImpl* s = vk::active_stream();
        vk::VkCommandBuffer cb = vk::ensure_recording(s);
        const u32 fill32 = (u32)value * 0x01010101u;
        vk::pfn_vkCmdFillBuffer(cb, rb.buf, rb.offset, bytes, fill32);
        vk::cmd_barrier_impl(cb);
        return;
    }
    std::vector<u8> tmp(bytes, value);
    upload(dst, tmp.data(), bytes);
}

void sync() {
    if (!vk::g_st.init) return;
    std::vector<vk::StreamImpl*> snap;
    {
        std::lock_guard<std::mutex> lk(vk::g_st.stream_mu);
        snap = vk::g_st.streams;
    }
    for (auto* s : snap) {
        if (s && !s->destroyed) vk::flush_stream_impl(s, true);
    }
}

void upload_async(dptr dst, const void* src, size_t bytes, Stream s_raw) {
    if (bytes == 0) return;
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    vk::ResolvedBuf rdst{}, rsrc{};
    if (!vk::rt().resolve_device(dst, &rdst)) die("gpu::upload_async: unknown dst");
    if (vk::rt().resolve_host(src, &rsrc)) {
        vk::VkCommandBuffer cb = vk::ensure_recording(s);
        vk::VkBufferCopy reg{rsrc.offset, rdst.offset, bytes};
        vk::pfn_vkCmdCopyBuffer(cb, rsrc.buf, rdst.buf, 1, &reg);
        vk::cmd_barrier_impl(cb);
        return;
    }
    // Pageable fallback: synchronous staging on target stream
    StreamScope sc(s_raw);
    upload(dst, src, bytes);
}

void download_async(void* dst, dptr src, size_t bytes, Stream s_raw) {
    if (bytes == 0) return;
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    vk::ResolvedBuf rsrc{}, rdst{};
    if (!vk::rt().resolve_device(src, &rsrc)) die("gpu::download_async: unknown src");
    if (vk::rt().resolve_host(dst, &rdst)) {
        vk::VkCommandBuffer cb = vk::ensure_recording(s);
        vk::VkBufferCopy reg{rsrc.offset, rdst.offset, bytes};
        vk::pfn_vkCmdCopyBuffer(cb, rsrc.buf, rdst.buf, 1, &reg);
        vk::cmd_barrier_impl(cb);
        return;
    }
    StreamScope sc(s_raw);
    download(dst, src, bytes);
}

void upload_async(dptr dst, const void* src, size_t bytes) { upload_async(dst, src, bytes, current_stream()); }
void download_async(void* dst, dptr src, size_t bytes) { download_async(dst, src, bytes, current_stream()); }

// ---- Streams & Events ----
Stream stream_create(bool, int) {
    if (!vk::g_st.init) init();
    return (Stream)vk::create_stream_impl(vk::g_st.q_copy);
}

void stream_destroy(Stream s_raw) {
    if (!s_raw) return;
    auto* s = (vk::StreamImpl*)s_raw;
    if (vk::tl_stream == s) vk::tl_stream = nullptr;
    vk::flush_stream_impl(s, false);
    s->destroyed = true;
}

void stream_priority_range(int* least, int* greatest) {
    if (least) *least = 0;
    if (greatest) *greatest = 0;
}

Stream current_stream() { return (Stream)vk::tl_stream; }
void set_stream(Stream s) { vk::tl_stream = (vk::StreamImpl*)s; }

void stream_sync(Stream s_raw) {
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    vk::flush_stream_impl(s, true);
}

bool stream_done(Stream s_raw) {
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    vk::flush_stream_impl(s, false);
    if (s->submitted_seq == 0) return true;
    u64 cur = 0;
    vk::VK_CK(vk::pfn_vkGetSemaphoreCounterValue(vk::g_st.dev, s->sem, &cur));
    return cur >= s->submitted_seq;
}

void flush() { vk::flush_stream_impl(vk::active_stream(), false); }
void flush(Stream s_raw) {
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    vk::flush_stream_impl(s, false);
}

Event event_create(bool, bool) {
    if (!vk::g_st.init) init();
    return (Event)(new vk::EventImpl());
}

void event_destroy(Event e) {
    delete (vk::EventImpl*)e;
}

void record(Event e_raw, Stream s_raw) {
    auto* e = (vk::EventImpl*)e_raw;
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    // Flush current recording so this event corresponds to an exact timeline value
    vk::flush_stream_impl(s, false);
    e->stream = s;
    e->sem = s->sem;
    e->val = s->submitted_seq;
    e->recorded = true;
    e->host_ts_ms = vk::qpc_ms();
}

void record(Event e) { record(e, current_stream()); }

bool event_done(Event e_raw) {
    auto* e = (vk::EventImpl*)e_raw;
    if (!e || !e->recorded || e->val == 0) return true;
    u64 cur = 0;
    vk::VK_CK(vk::pfn_vkGetSemaphoreCounterValue(vk::g_st.dev, e->sem, &cur));
    return cur >= e->val;
}

void event_wait(Event e_raw) {
    auto* e = (vk::EventImpl*)e_raw;
    if (!e || !e->recorded || e->val == 0) return;
    vk::wait_sem(e->sem, e->val);
}

u64 event_spin(Event e_raw, double timeout_s) {
    Timer t;
    u64 polls = 0;
    while (!event_done(e_raw)) {
        _mm_pause();
        polls++;
        if (t.sec() > timeout_s) die("gpu::event_spin timed out after %.2fs", timeout_s);
    }
    return polls;
}

void stream_wait(Stream s_raw, Event e_raw) {
    auto* e = (vk::EventImpl*)e_raw;
    if (!e || !e->recorded || e->val == 0) return;
    vk::StreamImpl* s = s_raw ? (vk::StreamImpl*)s_raw : vk::g_st.default_stream;
    if (s == e->stream) return; // already ordered in the same stream
    // Flush any already-recorded commands on s before waiting for e
    vk::flush_stream_impl(s, false);
    s->wait_sems.push_back(e->sem);
    s->wait_vals.push_back(e->val);
    s->wait_stages.push_back(vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

float event_ms(Event start, Event end) {
    auto* a = (vk::EventImpl*)start;
    auto* b = (vk::EventImpl*)end;
    if (!a || !b) return 0.0f;
    return (float)std::max(0.0, b->host_ts_ms - a->host_ts_ms);
}

u64 spin_u32(const volatile u32* p, u32 value, double timeout_s) {
    Timer t;
    u64 polls = 0;
    while (*p != value) {
        _mm_pause();
        polls++;
        if ((polls & 4095u) == 0 && t.sec() > timeout_s) {
            die("gpu::spin_u32 timed out after %.2fs (got=%u want=%u)", timeout_s, (u32)*p, value);
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return polls;
}

void set_run_if(dptr p) { vk::tl_run_if = p; }
dptr run_if() { return vk::tl_run_if; }

// ---- Legacy NVRTC/CUfunction stubs (unused by native Vulkan shaders) ----
Module* compile(const char* name, const char*, const std::vector<std::string>&) {
    die("Vulkan backend does not compile CUDA/NVRTC source (%s)", name ? name : "");
}
u64 kernel_source_hash() { return 0xcbf29ce484222325ull; }
void use_context() {}
void set_side_rule(SideRule) {}
void side_wait() {}
Fn function(Module*, const char*) { return nullptr; }
void launch(Fn, u32, u32, u32, u32, u32, u32, u32, void**) { die("Vulkan backend uses vk::dispatch"); }
u64 launch_count() { return vk::g_st.launches.load(std::memory_order_relaxed); }
void kprobe_bytes(u64) {}

// ---- VMM (Phase 2: disabled so attn allocates contiguous FP8 KV; Phase 3 adds vkQueueBindSparse) ----
bool vmm_available() { return false; }
size_t vmm_granularity() { return 0; }
dptr vmm_reserve(size_t) { die("vmm_reserve called when vmm_available() == false"); }
void vmm_unreserve(dptr, size_t) {}
u64 vmm_commit(dptr, size_t) { return 0; }
void vmm_decommit(dptr, size_t, u64) {}

// ---- Run-ahead prefetch (no-op on RDNA 3 — 64 MiB Infinity Cache handles streaming automatically) ----
AheadTune ahead_tune;
void run_ahead(dptr, size_t) {}
bool ahead_pending() { return false; }
int ahead_take(AheadArg* a, int, int) { if (a) memset(a, 0, sizeof(*a)); return 0; }
const char* const AHEAD_KSRC = "";

// ================================================================================================ graph.h
// Vulkan already batches all dispatches into a single command buffer between flushes.
GraphTune graph_tune;

bool graphs_available(std::string* why) {
    if (why) *why = "Vulkan single-CB batching active";
    return true;
}

GraphScope::GraphScope(bool on, u32) : mine(on && vk::tl_graph_depth == 0) {
    if (mine) vk::tl_graph_depth++;
}
GraphScope::~GraphScope() {
    if (mine) {
        vk::tl_graph_depth--;
        if (vk::tl_graph_depth == 0) flush();
    }
}
void graph_key(u32) {}
void graph_cut() { flush(); }
bool graph_open() { return vk::tl_graph_depth > 0 && !vk::tl_graph_paused; }

GraphPause::GraphPause(bool on) : was(vk::tl_graph_paused) { if (on) vk::tl_graph_paused = true; }
GraphPause::~GraphPause() { vk::tl_graph_paused = was; }

void graph_fork() {}
void graph_join() { vk::rt().barrier(); }
GraphSide::GraphSide(Side) {}
GraphSide::~GraphSide() {}
GraphAside::GraphAside(bool) {}
GraphAside::~GraphAside() {}

GraphStats graph_stats() { return GraphStats{}; }
void graphs_clear(bool) {}
bool graph_take(Fn, u32, u32, u32, u32, u32, u32, u32, void**) { return false; }
void launch_now(Fn, u32, u32, u32, u32, u32, u32, u32, void**) {}
void check(int r, const char* what) { vk::vk_ck(r, what); }
bool kprobe_active() { return false; }

} // namespace nc::gpu
