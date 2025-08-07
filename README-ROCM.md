# ROCFINUFFT - ROCm/HIP Port of cuFINUFFT

This is a port of cuFINUFFT to AMD's ROCm platform using HIP (Heterogeneous-compute Interface for Portability) and rocFFT.

## Overview

ROCFINUFFT provides the same functionality as cuFINUFFT but runs on AMD GPUs using the ROCm stack:
- **HIP**: Replaces CUDA for GPU kernel execution
- **rocFFT**: Replaces cuFFT for fast Fourier transforms
- **Same API**: Maintains compatibility with cuFINUFFT interface patterns

## Prerequisites

### System Requirements
- AMD GPU with ROCm support (GCN 1.2+ architecture)
- Linux operating system (ROCm officially supports Ubuntu, CentOS/RHEL, SLES)

### Software Dependencies
- ROCm 4.0+ (including HIP and rocFFT)
- C++ compiler with C++14 support
- CMake 3.5+ (optional, for advanced builds)

## Installation

### 1. Install ROCm

Follow the official ROCm installation guide for your distribution:
```bash
# Example for Ubuntu 20.04
wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | sudo apt-key add -
echo 'deb [arch=amd64] https://repo.radeon.com/rocm/apt/debian/ ubuntu main' | sudo tee /etc/apt/sources.list.d/rocm.list
sudo apt update
sudo apt install rocm-dev rocfft-dev hip-dev
```

### 2. Set Environment Variables
```bash
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
```

### 3. Build ROCFINUFFT

Clone and build:
```bash
git clone https://github.com/flatironinstitute/cufinufft.git
cd cufinufft

# Use the ROCm-specific Makefile
make -f Makefile.rocm all -j
```

### 4. Run Tests
```bash
make -f Makefile.rocm check
```

## Key Differences from cuFINUFFT

### API Changes
- Header: `#include <rocfinufft.h>` instead of `#include <cufinufft.h>`
- Functions: `rocfinufft_*` instead of `cufinufft_*`
- Data types: `hipDoubleComplex`/`hipFloatComplex` instead of `cuDoubleComplex`/`cuFloatComplex`

### Build System
- Compiler: `hipcc` instead of `nvcc`
- Architecture flags: `--amdgpu-target=gfx*` instead of `-arch=sm_*`
- Libraries: `-lhip -lrocfft` instead of `-lcudart -lcufft`

### Example Code Migration

**cuFINUFFT:**
```cpp
#include <cufinufft.h>
#include <cuda_runtime.h>

cufinufft_plan plan;
cuDoubleComplex *data;
cudaMalloc(&data, size);
cufinufft_makeplan(1, 2, n_modes, 1, 1, tol, 1, &plan, nullptr);
```

**ROCFINUFFT:**
```cpp
#include <rocfinufft.h>
#include <hip/hip_runtime.h>

rocfinufft_plan plan;
hipDoubleComplex *data;
hipMalloc(&data, size);
rocfinufft_makeplan(1, 2, n_modes, 1, 1, tol, 1, &plan, nullptr);
```

## Performance Considerations

### GPU Architecture Support
ROCFINUFFT supports the following AMD GPU architectures:
- **GFX900** (Vega 10): RX Vega 56/64, Radeon VII
- **GFX906** (Vega 20): Radeon Instinct MI50/60
- **GFX908** (CDNA): Radeon Instinct MI100
- **GFX90A** (CDNA2): Radeon Instinct MI200 series
- **GFX1030** (RDNA2): RX 6000 series
- **GFX1100** (RDNA3): RX 7000 series

### Optimization Notes
- RDNA/RDNA2 architectures may show different performance characteristics compared to GCN/CDNA
- Large problem sizes generally perform better due to higher memory bandwidth utilization
- Consider tuning `gpu_method` and bin size parameters for your specific GPU

## Examples

See the `examples/` directory for sample code:
- `example2d1many_rocm.hip`: 2D type-1 transforms with multiple vectors
- Build examples: `make -f Makefile.rocm examples`

## Troubleshooting

### Common Issues

1. **"No ROCm-capable devices found"**
   - Verify GPU is supported: `rocminfo`
   - Check ROCm installation: `hipconfig`

2. **rocFFT plan creation fails**
   - Ensure sufficient GPU memory
   - Try reducing batch size or problem dimensions

3. **Compilation errors with hipcc**
   - Verify ROCm PATH variables are set
   - Check GCC compatibility (ROCm requires specific GCC versions)

### Environment Debugging
```bash
# Check ROCm installation
rocminfo
hipconfig

# Verify GPU visibility
rocm-smi

# Test basic HIP functionality
hipconfig --check
```

## Current Limitations

This port is currently **experimental** and has the following limitations:
- Not all cuFINUFFT features are implemented yet
- Limited testing on all GPU architectures
- Performance may not be fully optimized
- Python bindings are not yet available

## Contributing

Contributions are welcome! Areas of particular interest:
- Performance optimization for different GPU architectures
- Testing on various ROCm/GPU combinations
- Python wrapper development
- Additional example codes

## References

- [ROCm Documentation](https://docs.amd.com/en/latest/)
- [HIP Programming Guide](https://docs.amd.com/projects/HIP/en/latest/)
- [rocFFT Documentation](https://docs.amd.com/projects/rocFFT/en/latest/)
- [Original cuFINUFFT](https://github.com/flatironinstitute/cufinufft)

## License

Same as cuFINUFFT - see LICENSE file.