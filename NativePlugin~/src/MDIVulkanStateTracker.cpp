#include "MDIVulkanStateTracker.h"
#include "MDILog.h"

#include <atomic>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>

// -----------------------------------------------------------------------
// Per-command-buffer state tracking
// -----------------------------------------------------------------------

namespace
{
    struct CmdBufState
    {
        VkPipeline pipeline    = VK_NULL_HANDLE; // last graphics pipeline
        VkBuffer   indexBuffer = VK_NULL_HANDLE; // last bound index buffer
        VkBuffer   lastIndirectArgs   = VK_NULL_HANDLE; // args buffer of the last indexed indirect draw
        VkDeviceSize lastIndirectOffset = 0;            // its byte offset
    };

    // Binds are hot-path (thousands per frame, recorded from multiple threads
    // with graphics jobs) — shard the map so concurrent recorders rarely
    // contend on the same mutex.
    struct Shard
    {
        std::mutex mutex;
        std::unordered_map<VkCommandBuffer, CmdBufState> state;
    };

    constexpr size_t kShardCount = 16; // power of two
    Shard s_shards[kShardCount];

    std::atomic<bool> s_seenBegin{false};

    Shard& ShardFor(VkCommandBuffer cb)
    {
        size_t h = std::hash<const void*>{}(reinterpret_cast<const void*>(cb));
        return s_shards[(h >> 4) & (kShardCount - 1)];
    }

    MDIVulkanDeviceInfo s_deviceInfo;

    PFN_vkGetInstanceProcAddr s_loaderGipa = nullptr;
    PFN_vkGetDeviceProcAddr   s_loaderGdpa = nullptr;

    // Last instance Unity resolved a function for (vkCreateDevice is resolved
    // through it), needed to query the physical device's features.
    std::atomic<VkInstance>   s_instance{VK_NULL_HANDLE};

    PFN_vkCreateDevice        s_origCreateDevice       = nullptr;
    PFN_vkBeginCommandBuffer  s_origBeginCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline     s_origCmdBindPipeline    = nullptr;
    PFN_vkCmdBindIndexBuffer  s_origCmdBindIndexBuffer = nullptr;
    PFN_vkFreeCommandBuffers  s_origFreeCommandBuffers = nullptr;
    PFN_vkCmdDrawIndexedIndirect s_origCmdDrawIndexedIndirect = nullptr;

#ifdef MDI_DEBUG_LOG
    // Debug builds: render passes begun per presented frame. Tile GPUs pay a
    // full framebuffer store + load for every extra render pass.
    // The bundled vulkan.h is minimal: pass-through signatures with opaque
    // pointers (enums are 32-bit).
    typedef void     (VKAPI_PTR *PFN_BeginRenderPass)(VkCommandBuffer, const void*, uint32_t);
    typedef void     (VKAPI_PTR *PFN_BeginRenderPass2)(VkCommandBuffer, const void*, const void*);
    typedef void     (VKAPI_PTR *PFN_BeginRendering)(VkCommandBuffer, const void*);
    typedef VkResult (VKAPI_PTR *PFN_QueuePresent)(VkQueue, const void*);
    PFN_BeginRenderPass  s_origCmdBeginRenderPass  = nullptr;
    PFN_BeginRenderPass2 s_origCmdBeginRenderPass2 = nullptr;
    PFN_BeginRendering   s_origCmdBeginRendering   = nullptr;
    PFN_QueuePresent     s_origQueuePresentKHR     = nullptr;
    std::atomic<uint32_t> s_passesThisFrame{0};
    std::atomic<uint32_t> s_passesTotal{0};
    std::atomic<uint32_t> s_framesCounted{0};
    std::atomic<uint32_t> s_maxPasses{0};

    void CountPass()
    {
        s_passesThisFrame.fetch_add(1, std::memory_order_relaxed);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkCmdBeginRenderPass(VkCommandBuffer cb, const void* info, uint32_t contents)
    {
        CountPass();
        s_origCmdBeginRenderPass(cb, info, contents);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkCmdBeginRenderPass2(VkCommandBuffer cb, const void* info, const void* sub)
    {
        CountPass();
        s_origCmdBeginRenderPass2(cb, info, sub);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkCmdBeginRendering(VkCommandBuffer cb, const void* info)
    {
        CountPass();
        s_origCmdBeginRendering(cb, info);
    }

    VKAPI_ATTR VkResult VKAPI_CALL Hook_vkQueuePresentKHR(VkQueue queue, const void* info)
    {
        const uint32_t passes = s_passesThisFrame.exchange(0, std::memory_order_relaxed);
        s_passesTotal.fetch_add(passes, std::memory_order_relaxed);
        uint32_t prevMax = s_maxPasses.load(std::memory_order_relaxed);
        while (passes > prevMax && !s_maxPasses.compare_exchange_weak(prevMax, passes)) {}
        const uint32_t frames = s_framesCounted.fetch_add(1, std::memory_order_relaxed) + 1;
        if (frames == 120)
        {
            DebugLog("[MDI] render passes per frame: avg %.1f, max %u (120 frames)\n",
                     s_passesTotal.exchange(0) / 120.0, s_maxPasses.exchange(0));
            s_framesCounted.store(0);
        }
        return s_origQueuePresentKHR(queue, info);
    }
#endif

    VKAPI_ATTR VkResult VKAPI_CALL Hook_vkBeginCommandBuffer(
        VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo* pBeginInfo)
    {
        s_seenBegin.store(true, std::memory_order_relaxed);
        {
            Shard& shard = ShardFor(commandBuffer);
            std::lock_guard<std::mutex> lock(shard.mutex);
            shard.state[commandBuffer] = CmdBufState{};
        }
        return s_origBeginCommandBuffer(commandBuffer, pBeginInfo);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkCmdBindPipeline(
        VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline)
    {
        if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
        {
            Shard& shard = ShardFor(commandBuffer);
            std::lock_guard<std::mutex> lock(shard.mutex);
            shard.state[commandBuffer].pipeline = pipeline;
        }
        s_origCmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkCmdBindIndexBuffer(
        VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkIndexType indexType)
    {
        {
            Shard& shard = ShardFor(commandBuffer);
            std::lock_guard<std::mutex> lock(shard.mutex);
            shard.state[commandBuffer].indexBuffer = buffer;
        }
        s_origCmdBindIndexBuffer(commandBuffer, buffer, offset, indexType);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkCmdDrawIndexedIndirect(
        VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
    {
        {
            Shard& shard = ShardFor(commandBuffer);
            std::lock_guard<std::mutex> lock(shard.mutex);
            CmdBufState& st = shard.state[commandBuffer];
            st.lastIndirectArgs = buffer;
            st.lastIndirectOffset = offset;
        }
        s_origCmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride);
    }

    VKAPI_ATTR void VKAPI_CALL Hook_vkFreeCommandBuffers(
        VkDevice device, VkCommandPool commandPool,
        uint32_t commandBufferCount, const VkCommandBuffer* pCommandBuffers)
    {
        for (uint32_t i = 0; i < commandBufferCount; ++i)
        {
            VkCommandBuffer cb = pCommandBuffers[i];
            Shard& shard = ShardFor(cb);
            std::lock_guard<std::mutex> lock(shard.mutex);
            shard.state.erase(cb);
        }
        s_origFreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
    }

    // -------------------------------------------------------------------
    // vkCreateDevice — records what Unity enabled and switches on the two
    // indirect-draw features the MDI path needs when the GPU has them but
    // Unity didn't ask for them (Unity 6000.7 never enables multiDrawIndirect,
    // so every drawCount > 1 was a spec violation that only worked by driver
    // goodwill). Safety net: if the patched create call fails, the device is
    // created again from Unity's untouched create info and the backend falls
    // back to its loop.
    // -------------------------------------------------------------------

    // The features Unity asked for: pEnabledFeatures or a VkPhysicalDeviceFeatures2
    // in the pNext chain (never both). Null when neither is given.
    VkPhysicalDeviceFeatures* RequestedFeatures(const VkDeviceCreateInfo* pCreateInfo)
    {
        if (pCreateInfo->pEnabledFeatures)
            return const_cast<VkPhysicalDeviceFeatures*>(pCreateInfo->pEnabledFeatures);
        for (const VkBaseInStructure* node = static_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
             node != nullptr;
             node = node->pNext)
        {
            if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
                return &const_cast<VkPhysicalDeviceFeatures2*>(reinterpret_cast<const VkPhysicalDeviceFeatures2*>(node))->features;
        }
        return nullptr;
    }

    bool QuerySupportedFeatures(VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* outFeatures)
    {
        VkInstance instance = s_instance.load();
        if (!s_loaderGipa || instance == VK_NULL_HANDLE)
            return false;
        auto getFeatures = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(
            s_loaderGipa(instance, "vkGetPhysicalDeviceFeatures"));
        if (!getFeatures)
            return false;
        *outFeatures = {};
        getFeatures(physicalDevice, outFeatures);
        return true;
    }

    VKAPI_ATTR VkResult VKAPI_CALL Hook_vkCreateDevice(
        VkPhysicalDevice physicalDevice,
        const VkDeviceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkDevice* pDevice)
    {
        s_deviceInfo.observed = true;

        VkPhysicalDeviceFeatures supported = {};
        const bool knowSupport = QuerySupportedFeatures(physicalDevice, &supported);
        VkPhysicalDeviceFeatures* requested = RequestedFeatures(pCreateInfo);
        const bool wantMulti = knowSupport && supported.multiDrawIndirect == VK_TRUE &&
                               !(requested && requested->multiDrawIndirect == VK_TRUE);
        const bool wantFirst = knowSupport && supported.drawIndirectFirstInstance == VK_TRUE &&
                               !(requested && requested->drawIndirectFirstInstance == VK_TRUE);

        VkResult result = VK_SUCCESS;
        bool patched = false;
        if (wantMulti || wantFirst)
        {
            // Unity's features struct is patched in place for the call and put
            // back afterwards, so Unity's own view of what it enabled stays as
            // it was. Without any features struct, a copy of the create info
            // gets one of its own.
            VkDeviceCreateInfo info = *pCreateInfo;
            VkPhysicalDeviceFeatures own = {};
            VkPhysicalDeviceFeatures* target = requested;
            if (!target)
            {
                target = &own;
                info.pEnabledFeatures = &own;
            }

            const VkBool32 oldMulti = target->multiDrawIndirect;
            const VkBool32 oldFirst = target->drawIndirectFirstInstance;
            if (wantMulti)
                target->multiDrawIndirect = VK_TRUE;
            if (wantFirst)
                target->drawIndirectFirstInstance = VK_TRUE;

            result = s_origCreateDevice(physicalDevice, &info, pAllocator, pDevice);
            target->multiDrawIndirect = oldMulti;
            target->drawIndirectFirstInstance = oldFirst;
            patched = result == VK_SUCCESS;
            DebugLog("[MDI] vkCreateDevice with multiDrawIndirect=%d drawIndirectFirstInstance=%d added: %s\n",
                     wantMulti ? 1 : 0, wantFirst ? 1 : 0, patched ? "ok" : "FAILED, retrying unpatched");
        }

        if (!patched)
            result = s_origCreateDevice(physicalDevice, pCreateInfo, pAllocator, pDevice);

        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i)
        {
            const char* name = pCreateInfo->ppEnabledExtensionNames[i];
            if (strcmp(name, "VK_KHR_draw_indirect_count") == 0 ||
                strcmp(name, "VK_AMD_draw_indirect_count") == 0)
                s_deviceInfo.drawIndirectCountExt = true;
        }

        // Core features arrive either through pEnabledFeatures or through a
        // VkPhysicalDeviceFeatures2 in the pNext chain (never both).
        const VkPhysicalDeviceFeatures* features = pCreateInfo->pEnabledFeatures;
        for (const VkBaseInStructure* node = static_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
             node != nullptr;
             node = node->pNext)
        {
            if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 && !features)
                features = &reinterpret_cast<const VkPhysicalDeviceFeatures2*>(node)->features;
            else if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
                s_deviceInfo.drawIndirectCountCore =
                    reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(node)->drawIndirectCount == VK_TRUE;
        }
        if (features)
        {
            s_deviceInfo.multiDrawIndirect = features->multiDrawIndirect == VK_TRUE;
            s_deviceInfo.drawIndirectFirstInstance = features->drawIndirectFirstInstance == VK_TRUE;
        }
        if (patched)
        {
            // What the device was really created with, not what Unity asked for.
            s_deviceInfo.multiDrawIndirect = s_deviceInfo.multiDrawIndirect || wantMulti;
            s_deviceInfo.drawIndirectFirstInstance = s_deviceInfo.drawIndirectFirstInstance || wantFirst;
        }

        DebugLog("[MDI] vkCreateDevice observed: multiDrawIndirect=%d firstInstance=%d countExt=%d countCore=%d\n",
                 s_deviceInfo.multiDrawIndirect ? 1 : 0,
                 s_deviceInfo.drawIndirectFirstInstance ? 1 : 0,
                 s_deviceInfo.drawIndirectCountExt ? 1 : 0,
                 s_deviceInfo.drawIndirectCountCore ? 1 : 0);

        return result;
    }

    // -------------------------------------------------------------------
    // Loader interception — Unity resolves every Vulkan function through the
    // wrapped vkGetInstanceProcAddr / vkGetDeviceProcAddr once registered.
    // -------------------------------------------------------------------

    PFN_vkVoidFunction RouteFunction(const char* name, PFN_vkVoidFunction orig)
    {
        // Unity may resolve the same name more than once (instance
        // trampoline, then device-direct) — always keep the latest original.
        if (strcmp(name, "vkBeginCommandBuffer") == 0)
        {
            s_origBeginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkBeginCommandBuffer);
        }
        if (strcmp(name, "vkCmdBindPipeline") == 0)
        {
            s_origCmdBindPipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCmdBindPipeline);
        }
        if (strcmp(name, "vkCmdBindIndexBuffer") == 0)
        {
            s_origCmdBindIndexBuffer = reinterpret_cast<PFN_vkCmdBindIndexBuffer>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCmdBindIndexBuffer);
        }
#ifdef MDI_DEBUG_LOG
        if (strcmp(name, "vkCmdBeginRenderPass") == 0)
        {
            s_origCmdBeginRenderPass = reinterpret_cast<PFN_BeginRenderPass>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCmdBeginRenderPass);
        }
        if (strcmp(name, "vkCmdBeginRenderPass2") == 0 || strcmp(name, "vkCmdBeginRenderPass2KHR") == 0)
        {
            s_origCmdBeginRenderPass2 = reinterpret_cast<PFN_BeginRenderPass2>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCmdBeginRenderPass2);
        }
        if (strcmp(name, "vkCmdBeginRendering") == 0 || strcmp(name, "vkCmdBeginRenderingKHR") == 0)
        {
            s_origCmdBeginRendering = reinterpret_cast<PFN_BeginRendering>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCmdBeginRendering);
        }
        if (strcmp(name, "vkQueuePresentKHR") == 0)
        {
            s_origQueuePresentKHR = reinterpret_cast<PFN_QueuePresent>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkQueuePresentKHR);
        }
#endif
        if (strcmp(name, "vkCmdDrawIndexedIndirect") == 0)
        {
            s_origCmdDrawIndexedIndirect = reinterpret_cast<PFN_vkCmdDrawIndexedIndirect>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCmdDrawIndexedIndirect);
        }
        if (strcmp(name, "vkFreeCommandBuffers") == 0)
        {
            s_origFreeCommandBuffers = reinterpret_cast<PFN_vkFreeCommandBuffers>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkFreeCommandBuffers);
        }
        if (strcmp(name, "vkCreateDevice") == 0)
        {
            s_origCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_vkCreateDevice);
        }
        return orig;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Hook_GetDeviceProcAddr(VkDevice device, const char* pName)
    {
        PFN_vkVoidFunction orig = s_loaderGdpa ? s_loaderGdpa(device, pName) : nullptr;
        if (!orig || !pName)
            return orig;
        return RouteFunction(pName, orig);
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Hook_GetInstanceProcAddr(VkInstance instance, const char* pName)
    {
        if (instance != VK_NULL_HANDLE)
            s_instance.store(instance);

        PFN_vkVoidFunction orig = s_loaderGipa(instance, pName);
        if (!orig || !pName)
            return orig;

        if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
        {
            s_loaderGdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(orig);
            return reinterpret_cast<PFN_vkVoidFunction>(&Hook_GetDeviceProcAddr);
        }

        // Device-level functions can also come back from the loader's gipa as
        // instance-dispatch trampolines — route those too (vkCreateDevice is
        // an instance-level function and always arrives here).
        return RouteFunction(pName, orig);
    }

    PFN_vkGetInstanceProcAddr UNITY_INTERFACE_API InitCallback(PFN_vkGetInstanceProcAddr getInstanceProcAddr, void* /*userdata*/)
    {
        s_loaderGipa = getInstanceProcAddr;
        DebugLog("[MDI] Vulkan init interception active\n");
        return &Hook_GetInstanceProcAddr;
    }
} // namespace

bool MDIVulkanInterceptRegister(IUnityInterfaces* unityInterfaces)
{
    // V2 preferred: AddInterceptInitialization composes with other plugins'
    // callbacks (e.g. GfxPluginUGE) instead of claiming the single
    // max-priority slot V1 uses.
    if (auto* v2 = unityInterfaces->Get<IUnityGraphicsVulkanV2>())
    {
        if (v2->AddInterceptInitialization(InitCallback, nullptr, 0))
        {
            DebugLog("[MDI] Vulkan interception registered (V2)\n");
            return true;
        }
        DebugLog("[MDI] AddInterceptInitialization failed — device already initialized?\n");
        return false;
    }

    if (auto* v1 = unityInterfaces->Get<IUnityGraphicsVulkan>())
    {
        if (v1->InterceptInitialization(InitCallback, nullptr))
        {
            DebugLog("[MDI] Vulkan interception registered (V1)\n");
            return true;
        }
        DebugLog("[MDI] InterceptInitialization failed — device already initialized?\n");
        return false;
    }

    return false;
}

bool MDIVulkanStateTrackingActive()
{
    return s_seenBegin.load(std::memory_order_relaxed);
}

bool MDIVulkanStateQuery(VkCommandBuffer cb, VkPipeline* outPipeline, VkBuffer* outIndexBuffer)
{
    Shard& shard = ShardFor(cb);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.state.find(cb);
    if (it == shard.state.end())
    {
        if (outPipeline)    *outPipeline = VK_NULL_HANDLE;
        if (outIndexBuffer) *outIndexBuffer = VK_NULL_HANDLE;
        return false;
    }
    if (outPipeline)    *outPipeline = it->second.pipeline;
    if (outIndexBuffer) *outIndexBuffer = it->second.indexBuffer;
    return true;
}

bool MDIVulkanLastIndirectDraw(VkCommandBuffer cb, VkBuffer* outArgsBuffer, VkDeviceSize* outOffset)
{
    Shard& shard = ShardFor(cb);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.state.find(cb);
    const bool found = it != shard.state.end();
    if (outArgsBuffer) *outArgsBuffer = found ? it->second.lastIndirectArgs : VK_NULL_HANDLE;
    if (outOffset)     *outOffset     = found ? it->second.lastIndirectOffset : 0;
    return found;
}

const MDIVulkanDeviceInfo& MDIVulkanObservedDevice()
{
    return s_deviceInfo;
}
