# cuFINUFFT to ROCFINUFFT Porting Notes

This document outlines the technical details of porting cuFINUFFT to ROCm/HIP/rocFFT.

## Key Component Mappings

### CUDA → HIP Mappings

| CUDA                    | HIP                     | Notes |
|------------------------|-------------------------|-------|
| `#include <cuda_runtime.h>` | `#include <hip/hip_runtime.h>` | Core runtime |
| `cudaError_t`          | `hipError_t`            | Error types |
| `cudaMalloc`           | `hipMalloc`             | Memory allocation |
| `cudaMemcpy`           | `hipMemcpy`             | Memory transfer |
| `cudaDeviceSynchronize` | `hipDeviceSynchronize`  | Device sync |
| `cudaEvent_t`          | `hipEvent_t`            | Events for timing |
| `cudaStream_t`         | `hipStream_t`           | Streams |
| `__global__`           | `__global__`            | Kernel launch specifier |
| `__device__`           | `__device__`            | Device function specifier |
| `__host__`             | `__host__`              | Host function specifier |

### cuFFT → rocFFT Mappings

| cuFFT                  | rocFFT                  | Notes |
|------------------------|-------------------------|-------|
| `#include <cufft.h>`   | `#include <rocfft/rocfft.h>` | Header file |
| `cufftHandle`          | `rocfft_plan`           | Plan handle |
| `cufftPlan1d`          | `rocfft_plan_create`    | 1D plan creation |
| `cufftPlanMany`        | `rocfft_plan_create`    | Batched plan creation |
| `cufftExecC2C`         | `rocfft_execute`        | Complex-to-complex |
| `cufftExecZ2Z`         | `rocfft_execute`        | Double complex transform |
| `cufftDestroy`         | `rocfft_plan_destroy`   | Plan cleanup |
| `CUFFT_C2C`            | `rocfft_transform_type_complex_*` | Transform type |
| `cuDoubleComplex`      | `hipDoubleComplex`      | Double precision complex |
| `cuFloatComplex`       | `hipFloatComplex`       | Single precision complex |

### Data Type Mappings

| cuFINUFFT Type    | ROCFINUFFT Type      | Description |
|------------------|---------------------|-------------|
| `CUCPX`          | `HIPCPX`            | Complex type (precision-dependent) |
| `cuDoubleComplex` | `hipDoubleComplex`  | Double precision complex |
| `cuFloatComplex`  | `hipFloatComplex`   | Single precision complex |
| `cufftHandle`     | `rocfft_plan`       | FFT plan handle |
| `cudaStream_t`    | `hipStream_t`       | GPU stream |

## File Structure Changes

### New Files Created
```
include/
├── rocfinufft.h                  # Main API header
├── rocfinufft_eitherprec.h      # Precision-switching template
├── rocfinufft_opts.h            # Options struct
└── rocfinufft_errors.h          # Error codes

src/
├── rocfinufft.hip               # Main implementation (ported from cufinufft.cu)
├── hipspreadinterp.h           # HIP spreading/interp headers
└── hipdeconvolve.h             # HIP deconvolution headers

contrib/hip_samples/
└── helper_hip.h                # HIP helper functions

examples/
└── example2d1many_rocm.hip     # ROCm example

Makefile.rocm                   # ROCm-specific build system
README-ROCM.md                  # ROCm-specific documentation
```

### Modified File Patterns
- `*.cu` → `*.hip` (CUDA source to HIP source)
- CUDA-specific includes replaced with HIP equivalents
- cuFFT calls replaced with rocFFT calls

## Key Porting Challenges and Solutions

### 1. FFT Library Differences

**Challenge:** cuFFT and rocFFT have different APIs and initialization patterns.

**Solution:**
- cuFFT uses `cufftPlanMany()` for batched transforms
- rocFFT uses `rocfft_plan_create()` with explicit dimension arrays
- Added rocFFT initialization/cleanup calls (`rocfft_setup()`/`rocfft_cleanup()`)

### 2. Complex Number Handling

**Challenge:** Different complex number representations.

**Solution:**
- Mapped `cuDoubleComplex` → `hipDoubleComplex`
- Mapped `cuFloatComplex` → `hipFloatComplex`
- Updated precision-switching macros in `rocfinufft_eitherprec.h`

### 3. Kernel Launch Syntax

**Challenge:** Slightly different kernel launch patterns.

**Solution:**
- HIP maintains CUDA-compatible `<<<>>>` syntax
- Updated error checking macros for HIP equivalents
- Replaced `cudaGetLastError()` with `hipGetLastError()`

### 4. Architecture Targeting

**Challenge:** Different GPU architecture specification.

**Solution:**
- CUDA: `-arch=sm_XX` → HIP: `--amdgpu-target=gfxXXX`
- Updated Makefile with AMD GPU architecture targets
- Added support for multiple GFX targets in single build

## Performance Considerations

### Memory Access Patterns
- AMD GPUs have different memory hierarchy characteristics
- May require different optimal bin sizes and kernel parameters
- Consider RDNA vs GCN architectural differences

### FFT Performance
- rocFFT performance characteristics may differ from cuFFT
- Different optimal sizes for transforms
- Batch size tuning may be necessary

### Compiler Optimizations
- hipcc may have different optimization flags than nvcc
- Consider ROCm-specific optimization flags

## Testing Strategy

### Verification Approach
1. **Functional Testing**: Ensure identical mathematical results
2. **Performance Testing**: Compare timing with cuFINUFFT
3. **Memory Testing**: Verify no memory leaks with ROCm tools
4. **Multi-GPU Testing**: Test on different AMD GPU architectures

### Known Test Cases
- All existing cuFINUFFT test cases should pass with equivalent accuracy
- Performance may vary based on GPU architecture

## Incomplete/Future Work

### Not Yet Ported
1. **Complete kernel implementations**: Only header structure created
2. **Memory management functions**: Need full implementation
3. **All spreading/interpolation kernels**: Complex GPU kernels need detailed porting
4. **Python bindings**: Need to create rocFFT-compatible Python wrappers
5. **Advanced GPU methods**: Methods 3, 4 for 3D transforms
6. **Optimization for specific AMD architectures**

### Areas Needing Attention
1. **Kernel optimization**: HIP kernels may need tuning for AMD GPUs
2. **Memory layout optimization**: AMD GPU memory access patterns
3. **rocFFT-specific tuning**: Optimal parameters for rocFFT
4. **Error handling**: Complete HIP error checking

## Build System Details

### Compiler Flags
```makefile
HIPCCFLAGS = -std=c++14 -O3 $(HIPARCH) -fgpu-rdc -Xcompiler "$(CXXFLAGS)"
HIPARCH = --amdgpu-target=gfx900 --amdgpu-target=gfx906 --amdgpu-target=gfx908
```

### Library Linking
```makefile
LIBS = -lm -lhip -lrocfft
```

### Include Paths
```makefile
INC += -I$(ROCM_ROOT)/include -I$(ROCM_ROOT)/include/hip -I$(ROCM_ROOT)/include/rocfft
```

## Debugging and Development

### Useful Tools
- `rocminfo`: Check GPU capabilities
- `rocm-smi`: Monitor GPU utilization
- `rocprof`: Profile GPU kernels
- `hipconfig --check`: Verify HIP installation

### Common Debug Flags
```makefile
HIPCCFLAGS += -g -O0  # Debug builds
HIPCCFLAGS += -DDEBUG -DTIME  # Enable internal debugging
```

This porting effort provides a foundation for running FINUFFT-style transforms on AMD GPUs, with the potential for significant performance on modern RDNA and CDNA architectures.