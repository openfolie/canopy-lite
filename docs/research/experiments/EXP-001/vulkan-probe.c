#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static void checked(VkResult result, const char *operation) {
    if (result != VK_SUCCESS) {
        fprintf(stderr, "%s: %d\n", operation, result);
        exit(1);
    }
}

static int extension(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; ++i)
        if (!strcmp(exts[i].extensionName, name)) return 1;
    return 0;
}

static void inspect(VkInstance instance, VkPhysicalDevice gpu) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    printf("device=%s vendor=%04x id=%04x type=%d api=%u.%u.%u\n",
           props.deviceName, props.vendorID, props.deviceID, props.deviceType,
           VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
           VK_API_VERSION_PATCH(props.apiVersion));
    if (props.apiVersion < VK_API_VERSION_1_3) return;
    uint32_t count = 0;
    checked(vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL), "count extensions");
    VkExtensionProperties *exts = calloc(count, sizeof(*exts));
    checked(vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, exts), "get extensions");
    int has_budget = extension(exts, count, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    int has_coop = extension(exts, count, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    int has_push = extension(exts, count, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    free(exts);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
    };
    VkPhysicalDeviceVulkan13Features v13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = has_coop ? &coop : NULL
    };
    VkPhysicalDeviceVulkan12Features v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &v13
    };
    VkPhysicalDeviceVulkan11Features v11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12
    };
    VkPhysicalDeviceFeatures2 features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11
    };
    vkGetPhysicalDeviceFeatures2(gpu, &features);
    VkPhysicalDeviceVulkan13Properties p13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES
    };
    VkPhysicalDeviceDriverProperties driver = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, .pNext = &p13
    };
    VkPhysicalDeviceSubgroupProperties subgroup = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, .pNext = &driver
    };
    VkPhysicalDeviceProperties2 properties = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup
    };
    vkGetPhysicalDeviceProperties2(gpu, &properties);
    printf("driver=%s info=%s subgroup=%u range=%u..%u operations=0x%x "
           "maxStorageBufferRange=%u maxComputeInvocations=%u\n",
           driver.driverName, driver.driverInfo, subgroup.subgroupSize, p13.minSubgroupSize,
           p13.maxSubgroupSize, subgroup.supportedOperations, props.limits.maxStorageBufferRange,
           props.limits.maxComputeWorkGroupInvocations);
    printf("f16=%u storage16=%u uniform_storage16=%u storage8=%u dot=%u packed_dot_accel=%u "
           "vulkan_memory_model=%u device_scope=%u cooperative_matrix=%u push_descriptors=%d\n",
           v12.shaderFloat16, v11.storageBuffer16BitAccess, v11.uniformAndStorageBuffer16BitAccess,
           v12.storageBuffer8BitAccess, v13.shaderIntegerDotProduct,
           p13.integerDotProduct4x8BitPackedSignedAccelerated, v12.vulkanMemoryModel,
           v12.vulkanMemoryModelDeviceScope, coop.cooperativeMatrix, has_push);

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
    };
    VkPhysicalDeviceMemoryProperties2 memory = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        .pNext = has_budget ? &budget : NULL
    };
    vkGetPhysicalDeviceMemoryProperties2(gpu, &memory);
    for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i) {
        VkMemoryHeap heap = memory.memoryProperties.memoryHeaps[i];
        printf("heap=%u bytes=%llu flags=0x%x budget_available=%d budget=%llu usage=%llu\n", i,
               (unsigned long long)heap.size, heap.flags, has_budget,
               (unsigned long long)budget.heapBudget[i], (unsigned long long)budget.heapUsage[i]);
    }
    for (uint32_t i = 0; i < memory.memoryProperties.memoryTypeCount; ++i) {
        VkMemoryType type = memory.memoryProperties.memoryTypes[i];
        printf("memory_type=%u heap=%u flags=0x%x\n", i, type.heapIndex, type.propertyFlags);
    }
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, NULL);
    VkQueueFamilyProperties *queues = calloc(count, sizeof(*queues));
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues);
    for (uint32_t i = 0; i < count; ++i)
        printf("queue_family=%u flags=0x%x queues=%u timestamp_bits=%u\n", i,
               queues[i].queueFlags, queues[i].queueCount, queues[i].timestampValidBits);
    free(queues);

    if (coop.cooperativeMatrix) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get_shapes;
        get_shapes = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (!get_shapes) return;
        checked(get_shapes(gpu, &count, NULL), "count cooperative matrix shapes");
        VkCooperativeMatrixPropertiesKHR *shapes = calloc(count, sizeof(*shapes));
        for (uint32_t i = 0; i < count; ++i)
            shapes[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        checked(get_shapes(gpu, &count, shapes), "get cooperative matrix shapes");
        for (uint32_t i = 0; i < count; ++i) {
            VkCooperativeMatrixPropertiesKHR s = shapes[i];
            printf("cooperative_shape=%ux%ux%u A=%d B=%d C=%d result=%d scope=%d sat=%u\n",
                   s.MSize, s.NSize, s.KSize, s.AType, s.BType, s.CType, s.ResultType,
                   s.scope, s.saturatingAccumulation);
        }
        free(shapes);
    }
}

int main(void) {
    VkApplicationInfo application = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &application
    };
    VkInstance instance;
    checked(vkCreateInstance(&info, NULL, &instance), "create instance");
    uint32_t count = 0;
    checked(vkEnumeratePhysicalDevices(instance, &count, NULL), "count devices");
    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    checked(vkEnumeratePhysicalDevices(instance, &count, devices), "enumerate devices");
    for (uint32_t i = 0; i < count; ++i) inspect(instance, devices[i]);
    free(devices);
    vkDestroyInstance(instance, NULL);
    return count == 0;
}
