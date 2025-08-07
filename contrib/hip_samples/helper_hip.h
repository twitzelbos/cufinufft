// ROCm/HIP helper functions - equivalent to CUDA helper functions

#ifndef HELPER_HIP_H
#define HELPER_HIP_H

#include <hip/hip_runtime.h>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

// Error checking macros for HIP calls
#define checkHipErrors(call)                                                 \
  do {                                                                       \
    hipError_t hipStatus = call;                                            \
    if (hipStatus != hipSuccess) {                                          \
      printf("HIP error at %s:%d code=%d(%s) \"%s\" \n", __FILE__, __LINE__, \
             static_cast<unsigned int>(hipStatus), hipGetErrorString(hipStatus), #call); \
      exit(EXIT_FAILURE);                                                   \
    }                                                                       \
  } while (0)

// Get device properties helper function
inline void getDeviceProperties(int device = 0)
{
    hipDeviceProp_t deviceProp;
    checkHipErrors(hipGetDeviceProperties(&deviceProp, device));
    
    printf("Device %d: \"%s\"\n", device, deviceProp.name);
    printf("  Total amount of global memory:     %zu bytes\n", deviceProp.totalGlobalMem);
    printf("  Number of multiprocessors:         %d\n", deviceProp.multiProcessorCount);
    printf("  Compute capability:                %d.%d\n", deviceProp.major, deviceProp.minor);
}

// Find optimal GPU device
inline int findBestDevice()
{
    int deviceCount;
    checkHipErrors(hipGetDeviceCount(&deviceCount));
    
    if (deviceCount == 0) {
        printf("No HIP-capable devices found.\n");
        exit(EXIT_FAILURE);
    }
    
    int bestDevice = 0;
    size_t maxMem = 0;
    
    for (int device = 0; device < deviceCount; device++) {
        hipDeviceProp_t deviceProp;
        checkHipErrors(hipGetDeviceProperties(&deviceProp, device));
        
        if (deviceProp.totalGlobalMem > maxMem) {
            maxMem = deviceProp.totalGlobalMem;
            bestDevice = device;
        }
    }
    
    return bestDevice;
}

#endif // HELPER_HIP_H