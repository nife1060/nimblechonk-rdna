// Experiment 0: Vulkan 1.4 Coherent-BDA Host<->GPU Doorbell Microbenchmark for AMD RDNA 3 (RX 7800 XT)
// Zero Vulkan SDK dependency: dynamically loads vulkan-1.dll from System32.
//
// Tests across 28 simulated MoE layers:
//   0. GPU clockRealtimeEXT() calibration (ticks/us)
//   1. Memory-type coherence matrix (HOST_COHERENT, HOST_CACHED, AMD DEVICE_COHERENT|DEVICE_UNCACHED, ReBAR)
//      x (VMM acquire/release vs plain coherent)
//   2. Single-CB 28-layer zero-work doorbell RTT (both GPU->CPU 1 KB payload & CPU->GPU 3 KB payload checksummed!)
//   3. Single-CB 28-layer overlapped work (150 us GPU VRAM read + 150 us CPU busy work)
//   4. Baseline: 28 separate vkQueueSubmit + vkWaitForFences stalls (0 work and 150 us overlapped work)
//   5. Bounded timeout safety test (skip ringing bell -> GPU exits cleanly in limit_us, sets run=0, res=2*want+1, 0 TDR)

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using u8  = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using f32 = float;

// ---- Minimal Vulkan 1.4 C-ABI definitions ----
using VkResult = i32;
using VkBool32 = u32;
using VkFlags = u32;
using VkDeviceSize = u64;
using VkDeviceAddress = u64;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkCommandPool = void*;
using VkCommandBuffer = void*;
using VkFence = u64;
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

static constexpr u32 VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
static constexpr u32 VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
static constexpr u32 VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
static constexpr u32 VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
static constexpr u32 VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
static constexpr u32 VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
static constexpr u32 VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8;
static constexpr u32 VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
static constexpr u32 VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
static constexpr u32 VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
static constexpr u32 VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
static constexpr u32 VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
static constexpr u32 VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
static constexpr u32 VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
static constexpr u32 VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
static constexpr u32 VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46;
static constexpr u32 VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR = 1000181000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES = 1000211000;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_COHERENT_MEMORY_FEATURES_AMD = 1000229000;
static constexpr u32 VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001;
static constexpr u32 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000;

static constexpr u32 VK_QUEUE_GRAPHICS_BIT = 0x0001;
static constexpr u32 VK_QUEUE_COMPUTE_BIT  = 0x0002;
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
static constexpr u32 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x0002;
static constexpr u32 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x0800;
static constexpr u32 VK_ACCESS_SHADER_READ_BIT = 0x0020;
static constexpr u32 VK_ACCESS_SHADER_WRITE_BIT = 0x0040;
static constexpr u32 VK_ACCESS_MEMORY_READ_BIT = 0x8000;
static constexpr u32 VK_ACCESS_MEMORY_WRITE_BIT = 0x10000;
static constexpr u32 VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2;

struct VkApplicationInfo {
    u32 sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    const void* pNext = nullptr;
    const char* pApplicationName = "exp0_doorbell";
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
    VkFlags flags = 0;
    const void* pInheritanceInfo = nullptr;
};

struct VkMemoryBarrier {
    u32 sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const void* pNext = nullptr;
    VkFlags srcAccessMask = 0;
    VkFlags dstAccessMask = 0;
};

struct VkSubmitInfo {
    u32 sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    const void* pNext = nullptr;
    u32 waitSemaphoreCount = 0;
    const u64* pWaitSemaphores = nullptr;
    const VkFlags* pWaitDstStageMask = nullptr;
    u32 commandBufferCount = 0;
    const VkCommandBuffer* pCommandBuffers = nullptr;
    u32 signalSemaphoreCount = 0;
    const u64* pSignalSemaphores = nullptr;
};

struct VkFenceCreateInfo {
    u32 sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    const void* pNext = nullptr;
    VkFlags flags = 0;
};

// ---- Vulkan function pointers ----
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
VK_FN(VkResult, vkCreateDevice, VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
VK_FN(void, vkDestroyDevice, VkDevice, const void*);
VK_FN(void, vkGetDeviceQueue, VkDevice, u32, u32, VkQueue*);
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
VK_FN(void, vkCmdPipelineBarrier, VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, const VkMemoryBarrier*, u32, const void*, u32, const void*);
VK_FN(VkResult, vkCreateFence, VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
VK_FN(void, vkDestroyFence, VkDevice, VkFence, const void*);
VK_FN(VkResult, vkResetFences, VkDevice, u32, const VkFence*);
VK_FN(VkResult, vkWaitForFences, VkDevice, u32, const VkFence*, VkBool32, u64);
VK_FN(VkResult, vkQueueSubmit, VkQueue, u32, const VkSubmitInfo*, VkFence);
VK_FN(VkResult, vkQueueWaitIdle, VkQueue);

static void die(const char* msg, i32 code = 0) {
    fprintf(stderr, "FATAL: %s (code=%d)\n", msg, code);
    exit(1);
}
#define VK_CK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) die(#expr, _r); } while (0)

static double g_qpc_inv_us = 0.0;
static inline double now_us() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * g_qpc_inv_us;
}

static void spin_busy_us(double us) {
    if (us <= 0.0) return;
    double end = now_us() + us;
    while (now_us() < end) { _mm_pause(); }
}

static std::vector<u32> load_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<u32> out((sz + 3) / 4);
    f.read((char*)out.data(), (std::streamsize)sz);
    return out;
}

struct Buf {
    VkBuffer buf = VK_NULL_H;
    VkDeviceMemory mem = VK_NULL_H;
    VkDeviceAddress addr = 0;
    void* host = nullptr;
    size_t size = 0;
    u32 mem_type = 0;
};

struct VkCtx {
    HMODULE dll = nullptr;
    VkInstance inst = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice dev = nullptr;
    VkQueue queue = nullptr;
    u32 qfam = 0;
    VkCommandPool pool = nullptr;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceProperties dev_props{};
    VkPipelineLayout layout = VK_NULL_H;
    VkPipeline pipe_signal = VK_NULL_H;
    VkPipeline pipe_gate = VK_NULL_H;
    VkPipeline pipe_work = VK_NULL_H;

    void init(const char* spv_dir, bool use_dedicated_compute_queue) {
        dll = LoadLibraryA("vulkan-1.dll");
        if (!dll) die("LoadLibraryA(vulkan-1.dll) failed");
        pfn_vkGetInstanceProcAddr = (decltype(pfn_vkGetInstanceProcAddr))GetProcAddress(dll, "vkGetInstanceProcAddr");
        if (!pfn_vkGetInstanceProcAddr) die("vkGetInstanceProcAddr missing");

        auto gi = [&](const char* n, auto& fp) {
            fp = (std::remove_reference_t<decltype(fp)>)pfn_vkGetInstanceProcAddr(inst, n);
            if (!fp) { fprintf(stderr, "FATAL: missing instance proc %s\n", n); exit(1); }
        };
        auto gd = [&](const char* n, auto& fp) {
            fp = (std::remove_reference_t<decltype(fp)>)pfn_vkGetDeviceProcAddr(dev, n);
            if (!fp) { fprintf(stderr, "FATAL: missing device proc %s\n", n); exit(1); }
        };

        gi("vkCreateInstance", pfn_vkCreateInstance);
        VkApplicationInfo ai{};
        VkInstanceCreateInfo ici{};
        ici.pApplicationInfo = &ai;
        VK_CK(pfn_vkCreateInstance(&ici, nullptr, &inst));

        gi("vkDestroyInstance", pfn_vkDestroyInstance);
        gi("vkEnumeratePhysicalDevices", pfn_vkEnumeratePhysicalDevices);
        gi("vkGetPhysicalDeviceProperties", pfn_vkGetPhysicalDeviceProperties);
        gi("vkGetPhysicalDeviceFeatures", pfn_vkGetPhysicalDeviceFeatures);
        gi("vkGetPhysicalDeviceQueueFamilyProperties", pfn_vkGetPhysicalDeviceQueueFamilyProperties);
        gi("vkGetPhysicalDeviceMemoryProperties", pfn_vkGetPhysicalDeviceMemoryProperties);
        gi("vkCreateDevice", pfn_vkCreateDevice);
        gi("vkGetDeviceProcAddr", pfn_vkGetDeviceProcAddr);

        u32 ndev = 0;
        VK_CK(pfn_vkEnumeratePhysicalDevices(inst, &ndev, nullptr));
        std::vector<VkPhysicalDevice> devs(ndev);
        VK_CK(pfn_vkEnumeratePhysicalDevices(inst, &ndev, devs.data()));
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            pfn_vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys = d;
                dev_props = p;
                break;
            }
        }
        if (!phys) { phys = devs[0]; pfn_vkGetPhysicalDeviceProperties(phys, &dev_props); }
        pfn_vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        u32 nq = 0;
        pfn_vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qps(nq);
        pfn_vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps.data());
        qfam = 0;
        if (use_dedicated_compute_queue) {
            for (u32 i = 0; i < nq; ++i) {
                if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                    qfam = i;
                    break;
                }
            }
        } else {
            for (u32 i = 0; i < nq; ++i) {
                if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
            }
        }

        printf("Device: %s (vendor=0x%04x device=0x%04x) | QueueFamily=%u (flags=0x%x, count=%u)\n",
               dev_props.deviceName, dev_props.vendorID, dev_props.deviceID,
               qfam, qps[qfam].queueFlags, qps[qfam].queueCount);

        f32 prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceCoherentMemoryFeaturesAMD coh_feat{};
        VkPhysicalDeviceShaderClockFeaturesKHR clk_feat{};
        clk_feat.pNext = &coh_feat;
        VkPhysicalDeviceVulkanMemoryModelFeatures vmm_feat{};
        vmm_feat.pNext = &clk_feat;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{};
        bda_feat.pNext = &vmm_feat;

        VkPhysicalDeviceFeatures feats{};
        pfn_vkGetPhysicalDeviceFeatures(phys, &feats);
        feats.flags[0] = VK_FALSE; // robustBufferAccess = false

        const char* exts[] = {
            "VK_KHR_shader_clock",
            "VK_AMD_device_coherent_memory",
        };

        VkDeviceCreateInfo dci{};
        dci.pNext = &bda_feat;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 2;
        dci.ppEnabledExtensionNames = exts;
        dci.pEnabledFeatures = &feats;

        VK_CK(pfn_vkCreateDevice(phys, &dci, nullptr, &dev));

        gd("vkDestroyDevice", pfn_vkDestroyDevice);
        gd("vkGetDeviceQueue", pfn_vkGetDeviceQueue);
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
        gd("vkCmdPipelineBarrier", pfn_vkCmdPipelineBarrier);
        gd("vkCreateFence", pfn_vkCreateFence);
        gd("vkDestroyFence", pfn_vkDestroyFence);
        gd("vkResetFences", pfn_vkResetFences);
        gd("vkWaitForFences", pfn_vkWaitForFences);
        gd("vkQueueSubmit", pfn_vkQueueSubmit);
        gd("vkQueueWaitIdle", pfn_vkQueueWaitIdle);

        pfn_vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.queueFamilyIndex = qfam;
        VK_CK(pfn_vkCreateCommandPool(dev, &cpci, nullptr, &pool));

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 128;
        VkPipelineLayoutCreateInfo plci{};
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VK_CK(pfn_vkCreatePipelineLayout(dev, &plci, nullptr, &layout));

        auto make_pipe = [&](const std::string& path) -> VkPipeline {
            auto spv = load_spv(path.c_str());
            VkShaderModuleCreateInfo smci{};
            smci.codeSize = spv.size() * 4;
            smci.pCode = spv.data();
            VkShaderModule mod = VK_NULL_H;
            VK_CK(pfn_vkCreateShaderModule(dev, &smci, nullptr, &mod));
            VkComputePipelineCreateInfo pci{};
            pci.stage.module = mod;
            pci.layout = layout;
            VkPipeline p = VK_NULL_H;
            VK_CK(pfn_vkCreateComputePipelines(dev, VK_NULL_H, 1, &pci, nullptr, &p));
            pfn_vkDestroyShaderModule(dev, mod, nullptr);
            return p;
        };

        pipe_signal = make_pipe(std::string(spv_dir) + "/doorbell_signal.spv");
        pipe_gate   = make_pipe(std::string(spv_dir) + "/doorbell_gate.spv");
        pipe_work   = make_pipe(std::string(spv_dir) + "/doorbell_work.spv");
    }

    int find_mem_type(u32 type_bits, u32 req_flags, u32 forbid_flags = 0) const {
        for (u32 i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (!(type_bits & (1u << i))) continue;
            u32 f = mem_props.memoryTypes[i].propertyFlags;
            if ((f & req_flags) == req_flags && (f & forbid_flags) == 0) return (int)i;
        }
        return -1;
    }

    Buf alloc_buf(size_t bytes, u32 req_flags, u32 forbid_flags = 0, bool map_host = false) {
        Buf b{};
        b.size = bytes;
        VkBufferCreateInfo bci{};
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CK(pfn_vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr{};
        pfn_vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        int mt = find_mem_type(mr.memoryTypeBits, req_flags, forbid_flags);
        if (mt < 0) {
            pfn_vkDestroyBuffer(dev, b.buf, nullptr);
            b.buf = VK_NULL_H;
            return b;
        }
        b.mem_type = (u32)mt;
        VkMemoryAllocateFlagsInfo afi{};
        VkMemoryAllocateInfo mai{};
        mai.pNext = &afi;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = b.mem_type;
        VK_CK(pfn_vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VK_CK(pfn_vkBindBufferMemory(dev, b.buf, b.mem, 0));
        VkBufferDeviceAddressInfo bdai{};
        bdai.buffer = b.buf;
        b.addr = pfn_vkGetBufferDeviceAddress(dev, &bdai);
        if (map_host) {
            VK_CK(pfn_vkMapMemory(dev, b.mem, 0, bytes, 0, &b.host));
            memset(b.host, 0, bytes);
        }
        return b;
    }

    void free_buf(Buf& b) {
        if (b.host) { pfn_vkUnmapMemory(dev, b.mem); b.host = nullptr; }
        if (b.buf)  { pfn_vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_H; }
        if (b.mem)  { pfn_vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_H; }
    }

    void barrier_compute(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        pfn_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
};

struct PushSignal {
    u64 dst_addr;
    u64 flag_addr;
    u64 run_if_addr;
    u32 n;
    u32 seq;
    u32 layer_idx;
    u32 use_vmm;
};

struct PushGate {
    u64 yc_addr;
    u64 bell_addr;
    u64 res_addr;
    u64 spin_addr;
    u64 run_addr;
    u64 out_addr;
    u32 n;
    u32 want;
    u32 layer_idx;
    u32 limit_ticks;
    u32 use_vmm;
    u32 pad;
};

struct PushWork {
    u64 src_addr;
    u64 sink_addr;
    u32 vec4_count;
    u32 iters;
    u32 mode;
    u32 pad;
};

static inline u32 expected_gd_bits(u32 seq, u32 layer_idx, u32 i) {
    u32 bits = (seq * 2654435761u) ^ (layer_idx * 40503u) ^ (i * 2246822519u);
    return 0x3F800000u | (bits & 0x007FFFFFu);
}

static inline u32 fill_yc_and_hash(f32* dst, u32 n, u32 want, u32 layer_idx) {
    u32 acc = 0;
    for (u32 i = 0; i < n; ++i) {
        u32 bits = (want * 2246822519u) ^ (layer_idx * 3266489917u) ^ (i * 668265263u);
        f32 v = (f32)((bits & 0xFFFFu) + 1u) * 0.00025f;
        dst[i] = v;
        u32 fb;
        memcpy(&fb, &v, 4);
        acc ^= (fb * 16777619u) ^ (i * 2654435761u);
    }
    return acc;
}

static double calibrate_gpu_clock_mhz(VkCtx& vk, VkCommandBuffer cb, VkFence fence, Buf& sink) {
    // Run mode=1 busy loop for 5,000,000 ticks and time host wall clock + read t1-t0
    const u32 target_ticks = 5000000u;
    VkCommandBufferBeginInfo bi{};
    pfn_vkResetCommandBuffer(cb, 0);
    VK_CK(pfn_vkBeginCommandBuffer(cb, &bi));
    pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_work);
    PushWork pw{0, sink.addr, 0, target_ticks, 1u, 0};
    pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
    pfn_vkCmdDispatch(cb, 1, 1, 1);
    VK_CK(pfn_vkEndCommandBuffer(cb));

    VK_CK(pfn_vkResetFences(vk.dev, 1, &fence));
    VkSubmitInfo si{};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    double t0 = now_us();
    VK_CK(pfn_vkQueueSubmit(vk.queue, 1, &si, fence));
    VK_CK(pfn_vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, 10000000000ull));
    double dt_us = now_us() - t0;

    u32* s = (u32*)sink.host;
    u64 gt0 = ((u64)s[1] << 32) | s[0];
    u64 gt1 = ((u64)s[3] << 32) | s[2];
    double dt_ticks = (double)(gt1 - gt0);
    double mhz = dt_ticks / dt_us;
    printf("[Clock Calib] clockRealtimeEXT delta=%.0f ticks in %.1f us => %.2f MHz (1 us = %.2f ticks)\n",
           dt_ticks, dt_us, mhz, mhz);
    return mhz;
}

struct MemPreset {
    const char* name;
    u32 req;
    u32 forbid;
};

struct RunResult {
    bool ok = false;
    int timeouts = 0;
    int gd_errors = 0;
    int yc_errors = 0;
    double median_total_us = 0.0;
    double p95_total_us = 0.0;
    double median_layer_us = 0.0;
    double mean_gpu_spin_us = 0.0;
};

static RunResult run_single_cb_doorbell(
    VkCtx& vk, VkCommandBuffer cb, VkFence fence,
    Buf& host_ctrl, Buf& dev_run, Buf& vram_work,
    int n_layers, int n_iters, int warmup,
    double gpu_mhz, u32 limit_us, bool use_vmm,
    double cpu_work_us, u32 gpu_work_vec4s, u32 gpu_work_iters)
{
    // Layout inside host_ctrl (each region 64-byte aligned, separate cache lines):
    //   0x0000: flag (u32)
    //   0x0040: bell (u32)
    //   0x0080: res  (u32)
    //   0x0100: spin[64] (u32)
    //   0x0200: out[64]  (u32)
    //   0x1000: gd[n_layers][256] floats (1 KB per layer)
    //   0x10000: yc[n_layers][768] floats (3 KB per layer)
    u8* base = (u8*)host_ctrl.host;
    u64 base_d = host_ctrl.addr;

    volatile u32* flag_h = (volatile u32*)(base + 0x0000);
    volatile u32* bell_h = (volatile u32*)(base + 0x0040);
    volatile u32* res_h  = (volatile u32*)(base + 0x0080);
    volatile u32* spin_h = (volatile u32*)(base + 0x0100);
    volatile u32* out_h  = (volatile u32*)(base + 0x0200);
    f32* gd_h = (f32*)(base + 0x1000);
    f32* yc_h = (f32*)(base + 0x10000);

    u64 flag_d = base_d + 0x0000;
    u64 bell_d = base_d + 0x0040;
    u64 res_d  = base_d + 0x0080;
    u64 spin_d = base_d + 0x0100;
    u64 out_d  = base_d + 0x0200;
    u64 gd_d   = base_d + 0x1000;
    u64 yc_d   = base_d + 0x10000;

    const u32 gd_n = 256;
    const u32 yc_n = 768;
    const u32 limit_ticks = (u32)(limit_us * gpu_mhz);

    std::vector<double> iter_us;
    iter_us.reserve(n_iters);
    double sum_spin_us = 0.0;
    int spin_samples = 0;

    RunResult rr{};
    rr.ok = true;

    u32 seq_base = 100;
    std::vector<u32> expected_hashes(n_layers);

    for (int it = 0; it < warmup + n_iters; ++it) {
        *flag_h = 0;
        *bell_h = 0;
        *res_h  = 0;
        for (int l = 0; l < n_layers; ++l) {
            spin_h[l] = 0;
            out_h[l] = 0;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // Record ONE command buffer for ALL 28 layers!
        pfn_vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{};
        VK_CK(pfn_vkBeginCommandBuffer(cb, &bi));

        for (int l = 0; l < n_layers; ++l) {
            u32 seq = seq_base + (u32)it * 100u + (u32)l + 1u;
            u32 want = seq;

            // 1) GPU->CPU signal + 1 KB router payload
            pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_signal);
            PushSignal ps{};
            ps.dst_addr    = gd_d + (u64)l * gd_n * sizeof(f32);
            ps.flag_addr   = flag_d;
            ps.run_if_addr = 0;
            ps.n           = gd_n;
            ps.seq         = seq;
            ps.layer_idx   = (u32)l;
            ps.use_vmm     = use_vmm ? 1u : 0u;
            pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
            pfn_vkCmdDispatch(cb, 1, 1, 1);

            // 2) Optional GPU VRAM work overlapping with CPU expert eval (NO barrier needed before signal completes,
            //    or barrier before gate so GPU finishes VRAM experts before gate checks bell)
            if (gpu_work_vec4s > 0 && gpu_work_iters > 0) {
                pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_work);
                PushWork pw{vram_work.addr, dev_run.addr + 64, gpu_work_vec4s, gpu_work_iters, 0u, 0};
                pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
                pfn_vkCmdDispatch(cb, 240, 1, 1);
            }

            vk.barrier_compute(cb);

            // 3) GPU doorbell gate: wait for bell == want, then read 3 KB CPU payload & hash it
            pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_gate);
            PushGate pg{};
            pg.yc_addr     = yc_d + (u64)l * yc_n * sizeof(f32);
            pg.bell_addr   = bell_d;
            pg.res_addr    = res_d;
            pg.spin_addr   = spin_d;
            pg.run_addr    = dev_run.addr;
            pg.out_addr    = out_d;
            pg.n           = yc_n;
            pg.want        = want;
            pg.layer_idx   = (u32)l;
            pg.limit_ticks = limit_ticks;
            pg.use_vmm     = use_vmm ? 1u : 0u;
            pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pg), &pg);
            pfn_vkCmdDispatch(cb, 1, 1, 1);

            vk.barrier_compute(cb);
        }
        VK_CK(pfn_vkEndCommandBuffer(cb));

        VK_CK(pfn_vkResetFences(vk.dev, 1, &fence));
        VkSubmitInfo si{};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;

        double t_start = now_us();
        VK_CK(pfn_vkQueueSubmit(vk.queue, 1, &si, fence));

        // Host loop across all 28 layers while single CB executes on GPU!
        bool iter_failed = false;
        for (int l = 0; l < n_layers; ++l) {
            u32 seq = seq_base + (u32)it * 100u + (u32)l + 1u;
            u32 want = seq;

            // Wait for GPU->CPU flag
            double tw0 = now_us();
            while (*flag_h != seq) {
                _mm_pause();
                if (now_us() - tw0 > 500000.0) { // 500 ms host guard
                    iter_failed = true;
                    break;
                }
            }
            if (iter_failed) break;
            std::atomic_thread_fence(std::memory_order_acquire);

            // Verify GPU->CPU 1 KB router payload (bit-exact across all 256 floats / 4 waves)
            const u32* gd_row = (const u32*)(gd_h + (size_t)l * gd_n);
            for (u32 i = 0; i < gd_n; ++i) {
                u32 exp_b = expected_gd_bits(seq, (u32)l, i);
                if (gd_row[i] != exp_b) {
                    if (rr.gd_errors == 0) {
                        fprintf(stderr, "  [gd mismatch] it=%d l=%d i=%u got=0x%08x exp=0x%08x\n",
                                it, l, i, gd_row[i], exp_b);
                    }
                    rr.gd_errors++;
                    break;
                }
            }

            // Simulate CPU AVX-512 expert work
            if (cpu_work_us > 0.0) spin_busy_us(cpu_work_us);

            // Write 3 KB CPU expert payload yc
            f32* yc_row = yc_h + (size_t)l * yc_n;
            expected_hashes[l] = fill_yc_and_hash(yc_row, yc_n, want, (u32)l);

            // Release fence + ring doorbell!
            std::atomic_thread_fence(std::memory_order_release);
            *bell_h = want;
            _mm_sfence();
        }

        VK_CK(pfn_vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, 10000000000ull));
        double dt_us = now_us() - t_start;

        if (iter_failed) {
            rr.ok = false;
            rr.timeouts += n_layers;
            return rr;
        }

        // Verify all 28 layers' GPU-computed checksums & check for timeouts
        for (int l = 0; l < n_layers; ++l) {
            if (out_h[l] != expected_hashes[l]) {
                // Check if GPU timed out (spin_h >= limit_ticks) or actually read stale data
                if (spin_h[l] >= limit_ticks) rr.timeouts++;
                else rr.yc_errors++;
            }
            if (it >= warmup) {
                sum_spin_us += (double)spin_h[l] / gpu_mhz;
                spin_samples++;
            }
        }

        if (it >= warmup) {
            iter_us.push_back(dt_us);
        }
    }

    if (rr.timeouts > 0 || rr.gd_errors > 0 || rr.yc_errors > 0) rr.ok = false;
    std::sort(iter_us.begin(), iter_us.end());
    rr.median_total_us = iter_us[iter_us.size() / 2];
    rr.p95_total_us    = iter_us[(size_t)(iter_us.size() * 0.95)];
    rr.median_layer_us = rr.median_total_us / (double)n_layers;
    rr.mean_gpu_spin_us = spin_samples ? (sum_spin_us / spin_samples) : 0.0;
    return rr;
}

static RunResult run_per_layer_submit_baseline(
    VkCtx& vk, VkCommandBuffer cb, VkFence fence,
    Buf& host_ctrl, Buf& dev_run, Buf& vram_work,
    int n_layers, int n_iters, int warmup,
    double cpu_work_us, u32 gpu_work_vec4s, u32 gpu_work_iters)
{
    // Baseline: 28 separate vkQueueSubmit + vkWaitForFences per token (two submits per layer:
    //   submit A: signal router -> wait fence -> CPU computes experts ->
    //   submit B: GPU work + read CPU payload -> wait fence, OR 1 submit per layer where
    //   GPU work runs while CPU computes, then fence wait -> 28 submits total per token).
    // Here we model the optimistic 1-submit-per-layer pattern (28 submits/token):
    //   submit(signal + gpu_work) -> fence wait -> CPU computes -> next layer reads yc!
    // Even better: 2 submits/layer is what you need without doorbell when CPU needs router output
    // BEFORE GPU finishes the layer! Let's measure BOTH 28 submits/tok and 56 submits/tok!
    u8* base = (u8*)host_ctrl.host;
    u64 base_d = host_ctrl.addr;
    f32* gd_h = (f32*)(base + 0x1000);
    f32* yc_h = (f32*)(base + 0x10000);
    u64 flag_d = base_d + 0x0000;
    u64 gd_d   = base_d + 0x1000;
    const u32 gd_n = 256;
    const u32 yc_n = 768;

    std::vector<double> iter_us;
    iter_us.reserve(n_iters);
    RunResult rr{};
    rr.ok = true;

    for (int it = 0; it < warmup + n_iters; ++it) {
        double t_start = now_us();
        for (int l = 0; l < n_layers; ++l) {
            u32 seq = (u32)(it * 100 + l + 1);
            pfn_vkResetCommandBuffer(cb, 0);
            VkCommandBufferBeginInfo bi{};
            VK_CK(pfn_vkBeginCommandBuffer(cb, &bi));
            pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_signal);
            PushSignal ps{gd_d + (u64)l * gd_n * sizeof(f32), flag_d, 0, gd_n, seq, (u32)l, 1u};
            pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
            pfn_vkCmdDispatch(cb, 1, 1, 1);
            if (gpu_work_vec4s > 0 && gpu_work_iters > 0) {
                pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_work);
                PushWork pw{vram_work.addr, dev_run.addr + 64, gpu_work_vec4s, gpu_work_iters, 0u, 0};
                pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
                pfn_vkCmdDispatch(cb, 240, 1, 1);
            }
            VK_CK(pfn_vkEndCommandBuffer(cb));

            VK_CK(pfn_vkResetFences(vk.dev, 1, &fence));
            VkSubmitInfo si{};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            VK_CK(pfn_vkQueueSubmit(vk.queue, 1, &si, fence));
            if (cpu_work_us > 0.0) spin_busy_us(cpu_work_us);
            VK_CK(pfn_vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, 10000000000ull));

            volatile f32 x = gd_h[(size_t)l * gd_n];
            (void)x;
            fill_yc_and_hash(yc_h + (size_t)l * yc_n, yc_n, seq, (u32)l);
        }
        double dt_us = now_us() - t_start;
        if (it >= warmup) iter_us.push_back(dt_us);
    }

    std::sort(iter_us.begin(), iter_us.end());
    rr.median_total_us = iter_us[iter_us.size() / 2];
    rr.p95_total_us    = iter_us[(size_t)(iter_us.size() * 0.95)];
    rr.median_layer_us = rr.median_total_us / (double)n_layers;
    return rr;
}

static bool run_timeout_safety_test(VkCtx& vk, VkCommandBuffer cb, VkFence fence, Buf& host_ctrl, Buf& dev_run, double gpu_mhz) {
    u8* base = (u8*)host_ctrl.host;
    u64 base_d = host_ctrl.addr;
    volatile u32* bell_h = (volatile u32*)(base + 0x0040);
    volatile u32* res_h  = (volatile u32*)(base + 0x0080);
    volatile u32* spin_h = (volatile u32*)(base + 0x0100);
    volatile u32* out_h  = (volatile u32*)(base + 0x0200);
    volatile u32* flag_h = (volatile u32*)(base + 0x0000);

    *bell_h = 0; // Intentionally NEVER ring bell == 42!
    *res_h  = 0;
    *flag_h = 0;
    spin_h[0] = 0;
    out_h[0] = 0x12345678u;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const u32 limit_us = 2000; // 2 ms bounded timeout
    const u32 limit_ticks = (u32)(limit_us * gpu_mhz);

    pfn_vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{};
    VK_CK(pfn_vkBeginCommandBuffer(cb, &bi));

    // Gate waiting for want=42 (will never arrive -> must time out in ~2 ms and set run=0, res=85)
    pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_gate);
    PushGate pg{};
    pg.yc_addr     = base_d + 0x10000;
    pg.bell_addr   = base_d + 0x0040;
    pg.res_addr    = base_d + 0x0080;
    pg.spin_addr   = base_d + 0x0100;
    pg.run_addr    = dev_run.addr;
    pg.out_addr    = base_d + 0x0200;
    pg.n           = 768;
    pg.want        = 42u;
    pg.layer_idx   = 0;
    pg.limit_ticks = limit_ticks;
    pg.use_vmm     = 1u;
    pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pg), &pg);
    pfn_vkCmdDispatch(cb, 1, 1, 1);

    vk.barrier_compute(cb);

    // Conditional downstream kernel gated by run_if: MUST NOT execute when gate timed out!
    pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_signal);
    PushSignal ps{base_d + 0x1000, base_d + 0x0000, dev_run.addr, 256, 999u, 0, 1u};
    pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
    pfn_vkCmdDispatch(cb, 1, 1, 1);

    VK_CK(pfn_vkEndCommandBuffer(cb));

    VK_CK(pfn_vkResetFences(vk.dev, 1, &fence));
    VkSubmitInfo si{};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    double t0 = now_us();
    VK_CK(pfn_vkQueueSubmit(vk.queue, 1, &si, fence));
    VK_CK(pfn_vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, 5000000000ull));
    double dt_us = now_us() - t0;

    u32 res = *res_h;
    double spin_us = (double)spin_h[0] / gpu_mhz;
    bool pass = (res == 2u * 42u + 1u) && (out_h[0] == 0x12345678u) && (*flag_h == 0u);
    printf("[Timeout Safety] limit=%u us | wall=%.1f us | gpu_spin=%.1f us | res=%u (exp %u) | gated_downstream_skipped=%s => %s\n",
           limit_us, dt_us, spin_us, res, 2u * 42u + 1u, (*flag_h == 0u ? "YES" : "NO"), pass ? "PASS" : "FAIL");
    return pass;
}

static double calibrate_vram_work(VkCtx& vk, VkCommandBuffer cb, VkFence fence, Buf& vram_work, Buf& dev_run, u32 vec4_count, u32 iters) {
    pfn_vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{};
    VK_CK(pfn_vkBeginCommandBuffer(cb, &bi));
    pfn_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipe_work);
    PushWork pw{vram_work.addr, dev_run.addr + 64, vec4_count, iters, 0u, 0};
    pfn_vkCmdPushConstants(cb, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
    pfn_vkCmdDispatch(cb, 240, 1, 1);
    VK_CK(pfn_vkEndCommandBuffer(cb));

    double best = 1e9;
    for (int i = 0; i < 10; ++i) {
        VK_CK(pfn_vkResetFences(vk.dev, 1, &fence));
        VkSubmitInfo si{};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        double t0 = now_us();
        VK_CK(pfn_vkQueueSubmit(vk.queue, 1, &si, fence));
        VK_CK(pfn_vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, 5000000000ull));
        double dt = now_us() - t0;
        if (i >= 2 && dt < best) best = dt;
    }
    return best;
}

int main(int argc, char** argv) {
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    g_qpc_inv_us = 1e6 / (double)freq.QuadPart;

    const char* spv_dir = (argc > 1) ? argv[1] : ".";
    bool dedicated_compute = (argc > 2 && strcmp(argv[2], "--compute-queue") == 0);

    // Pin benchmark thread to a physical core (core 2) for clean low-jitter measurements
    SetThreadAffinityMask(GetCurrentThread(), 1ull << 2);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);

    VkCtx vk;
    vk.init(spv_dir, dedicated_compute);

    VkCommandBuffer cb = nullptr;
    VkCommandBufferAllocateInfo cbai{};
    cbai.commandPool = vk.pool;
    cbai.commandBufferCount = 1;
    VK_CK(pfn_vkAllocateCommandBuffers(vk.dev, &cbai, &cb));

    VkFence fence = VK_NULL_H;
    VkFenceCreateInfo fci{};
    VK_CK(pfn_vkCreateFence(vk.dev, &fci, nullptr, &fence));

    // Device-local scratch (run_if + work sink) + 64 MB VRAM read buffer (simulates hot VRAM experts)
    Buf dev_run = vk.alloc_buf(4096, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
    const size_t vram_bytes = 64ull << 20;
    Buf vram_work = vk.alloc_buf(vram_bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
    Buf calib_sink = vk.alloc_buf(4096, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);

    double gpu_mhz = calibrate_gpu_clock_mhz(vk, cb, fence, calib_sink);

    // Calibrate a ~150 us GPU VRAM read pass (64 MB at ~530 GB/s = ~120 us)
    u32 work_vec4s = (u32)(vram_bytes / 16);
    double work1_us = calibrate_vram_work(vk, cb, fence, vram_work, dev_run, work_vec4s, 1);
    printf("[VRAM Work Calib] 64 MiB single read pass = %.1f us (%.1f GB/s incl. submit+fence)\n\n",
           work1_us, (double)vram_bytes / (work1_us * 1e3));

    const int N_LAYERS = 28;
    const int WARMUP = 5;
    const int ITERS = 40;

    // Test all candidate host-visible Vulkan memory types on RX 7800 XT
    const MemPreset presets[] = {
        {"SYS_WC (HOST_COHERENT)",
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD},
        {"SYS_WB (HOST_COHERENT|HOST_CACHED)",
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD},
        {"SYS_WC_AMD_COH (HOST_COH|DEV_COH|DEV_UNCACHED)",
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_AMD,
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT},
        {"SYS_WB_AMD_COH (HOST_COH|CACHED|DEV_COH|UNCACHED)",
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_AMD,
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT},
        {"REBAR_VRAM (DEV_LOCAL|HOST_COH)",
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD},
        {"REBAR_VRAM_AMD_COH (DEV_LOCAL|HOST_COH|DEV_COH|UNC)",
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_AMD,
         0},
    };

    printf("=== 1. SINGLE-CB 28-LAYER DOORBELL MATRIX (0 CPU work, 0 GPU work, 1 KB GPU->CPU + 3 KB CPU->GPU per layer) ===\n");
    printf("%-52s | %-4s | %-4s | %8s | %8s | %8s | %8s | %s\n",
           "Memory Type", "VMM", "MT#", "28L med", "28L p95", "Per-L", "GPUspin", "Status");
    printf("---------------------------------------------------------------------------------------------------------------------\n");

    int best_preset = -1;
    bool best_vmm = true;
    double best_med = 1e18;

    for (int pi = 0; pi < (int)(sizeof(presets) / sizeof(presets[0])); ++pi) {
        Buf ctrl = vk.alloc_buf(256 * 1024, presets[pi].req, presets[pi].forbid, true);
        if (!ctrl.buf) {
            printf("%-52s | N/A  |  --  |       -- |       -- |       -- |       -- | UNSUPPORTED\n", presets[pi].name);
            continue;
        }
        for (int vmm = 1; vmm >= 0; --vmm) {
            RunResult rr = run_single_cb_doorbell(vk, cb, fence, ctrl, dev_run, vram_work,
                                                  N_LAYERS, ITERS, WARMUP, gpu_mhz, 4000, vmm != 0,
                                                  0.0, 0, 0);
            printf("%-52s | %-4s | %4u | %6.1f us | %6.1f us | %5.2f us | %5.2f us | %s (to=%d gd=%d yc=%d)\n",
                   presets[pi].name, vmm ? "VMM" : "RAW", ctrl.mem_type,
                   rr.median_total_us, rr.p95_total_us, rr.median_layer_us, rr.mean_gpu_spin_us,
                   rr.ok ? "PASS" : "FAIL", rr.timeouts, rr.gd_errors, rr.yc_errors);
            if (rr.ok && rr.median_total_us < best_med) {
                best_med = rr.median_total_us;
                best_preset = pi;
                best_vmm = (vmm != 0);
            }
        }
        vk.free_buf(ctrl);
    }

    if (best_preset < 0) {
        printf("\nNO-GO: No Vulkan memory type passed coherent doorbell verification!\n");
        return 2;
    }

    printf("\nBest coherent doorbell config: %s (%s) => %.1f us / 28 layers (%.2f us / layer)\n\n",
           presets[best_preset].name, best_vmm ? "VMM" : "RAW", best_med, best_med / N_LAYERS);

    Buf best_ctrl = vk.alloc_buf(256 * 1024, presets[best_preset].req, presets[best_preset].forbid, true);

    printf("=== 2. BASELINE: 28 SEPARATE vkQueueSubmit + vkWaitForFences PER TOKEN ===\n");
    RunResult base0 = run_per_layer_submit_baseline(vk, cb, fence, best_ctrl, dev_run, vram_work,
                                                    N_LAYERS, ITERS, WARMUP, 0.0, 0, 0);
    printf("28x vkQueueSubmit+Fence (0 work):   28L med = %7.1f us (%.2f ms) | p95 = %7.1f us | per-layer = %.2f us\n",
           base0.median_total_us, base0.median_total_us / 1000.0, base0.p95_total_us, base0.median_layer_us);
    printf("Doorbell speedup (0 work):          %.2fx faster (saves %.2f ms/tok!)\n\n",
           base0.median_total_us / best_med, (base0.median_total_us - best_med) / 1000.0);

    printf("=== 3. REALISTIC OVERLAP: 28 LAYERS x (64 MiB VRAM read ~120 us || 120 us CPU expert work) ===\n");
    RunResult ov_bell = run_single_cb_doorbell(vk, cb, fence, best_ctrl, dev_run, vram_work,
                                               N_LAYERS, ITERS, WARMUP, gpu_mhz, 4000, best_vmm,
                                               120.0, work_vec4s, 1);
    RunResult ov_sub  = run_per_layer_submit_baseline(vk, cb, fence, best_ctrl, dev_run, vram_work,
                                                      N_LAYERS, ITERS, WARMUP, 120.0, work_vec4s, 1);
    RunResult gpu_only = run_single_cb_doorbell(vk, cb, fence, best_ctrl, dev_run, vram_work,
                                                N_LAYERS, ITERS, WARMUP, gpu_mhz, 4000, best_vmm,
                                                0.0, work_vec4s, 1);
    printf("Single-CB Doorbell (GPU 64MB only, 0us CPU):   28L med = %7.1f us (%.2f ms) | per-L = %.1f us | GPUspin=%.1f us | %s\n",
           gpu_only.median_total_us, gpu_only.median_total_us / 1000.0, gpu_only.median_layer_us, gpu_only.mean_gpu_spin_us,
           gpu_only.ok ? "PASS" : "FAIL");
    printf("Single-CB Doorbell (GPU 64MB || 120us CPU):    28L med = %7.1f us (%.2f ms) | per-L = %.1f us | GPUspin=%.1f us | %s\n",
           ov_bell.median_total_us, ov_bell.median_total_us / 1000.0, ov_bell.median_layer_us, ov_bell.mean_gpu_spin_us,
           ov_bell.ok ? "PASS" : "FAIL");
    printf("28x Submit+Fence   (GPU 64MB || 120us CPU):    28L med = %7.1f us (%.2f ms) | per-L = %.1f us\n",
           ov_sub.median_total_us, ov_sub.median_total_us / 1000.0, ov_sub.median_layer_us);
    printf("Overlap savings vs 28x submit:                 %.2f ms/tok saved!\n\n",
           (ov_sub.median_total_us - ov_bell.median_total_us) / 1000.0);

    printf("=== 4. BOUNDED TIMEOUT SAFETY TEST (NO WINDOWS TDR) ===\n");
    bool to_ok = run_timeout_safety_test(vk, cb, fence, best_ctrl, dev_run, gpu_mhz);

    vk.free_buf(best_ctrl);
    vk.free_buf(calib_sink);
    vk.free_buf(vram_work);
    vk.free_buf(dev_run);
    pfn_vkDestroyFence(vk.dev, fence, nullptr);
    pfn_vkDestroyCommandPool(vk.dev, vk.pool, nullptr);
    pfn_vkDestroyPipeline(vk.dev, vk.pipe_signal, nullptr);
    pfn_vkDestroyPipeline(vk.dev, vk.pipe_gate, nullptr);
    pfn_vkDestroyPipeline(vk.dev, vk.pipe_work, nullptr);
    pfn_vkDestroyPipelineLayout(vk.dev, vk.layout, nullptr);
    pfn_vkDestroyDevice(vk.dev, nullptr);
    pfn_vkDestroyInstance(vk.inst, nullptr);
    return to_ok ? 0 : 1;
}
