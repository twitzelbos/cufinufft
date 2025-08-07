# ROCFINUFFT Test Suite

This directory contains the HIP-ported test suite for ROCFINUFFT, designed to verify correctness and measure performance of the AMD ROCm port of cuFINUFFT.

## Overview

The test suite includes:
- **End-to-end NUFFT tests** (1D/2D/3D, Type-1/Type-2)
- **Kernel-specific tests** (spreading, interpolation, deconvolution)
- **Performance benchmarks** 
- **Multi-transform batch tests**
- **Accuracy validation tests**

## Test Files

### Core NUFFT Tests
- `rocfinufft1d1_test.hip` - 1D Type-1 NUFFT (nonuniform to uniform)
- `rocfinufft1d2_test.hip` - 1D Type-2 NUFFT (uniform to nonuniform)
- `rocfinufft2d1_test.hip` - 2D Type-1 NUFFT
- `rocfinufft2d2_test.hip` - 2D Type-2 NUFFT
- `rocfinufft3d1_test.hip` - 3D Type-1 NUFFT

### Batch and Performance Tests
- `rocfinufft2d1many_test.hip` - Multiple 2D transforms simultaneously

### Kernel Tests
- `spread1d_test.hip` - Direct 1D spreading kernel test

## Building Tests

### Prerequisites
- ROCm installation (tested with ROCm 5.0+)
- AMD GPU with gfx900+ architecture
- rocFFT library
- rocPRIM library

### Quick Start
```bash
# Build all tests
make -f Makefile.rocm all

# Run quick validation
make -f Makefile.rocm quicktest

# Run performance benchmarks
make -f Makefile.rocm perftest
```

### Build Options
- `PREC=SINGLE|DOUBLE` - Precision (default: SINGLE)
- `ROCM_PATH=/path/to/rocm` - ROCm installation path (default: /opt/rocm)
- `HIPARCH='--amdgpu-target=gfx1100'` - Target specific GPU architecture

### Examples
```bash
# Build for double precision
make -f Makefile.rocm all PREC=DOUBLE

# Build for specific GPU architecture
make -f Makefile.rocm all HIPARCH='--amdgpu-target=gfx1100'

# Build and run 1D tests only
make -f Makefile.rocm test1d
```

## Running Tests

### Basic Correctness Tests
```bash
# 1D Type-1: 1024 points, method 1 (NUptsdriven)
./rocfinufft1d1_test 1 1024

# 2D Type-1: 64x64 grid, method 1
./rocfinufft2d1_test 1 64 64

# 3D Type-1: 32x32x32 grid, method 1
./rocfinufft3d1_test 1 32 32 32
```

### Method Comparison
Test different algorithmic methods:
- **Method 1**: NUptsdriven (good for moderate densities)
- **Method 2**: Subproblem (good for high densities)
- **Method 4**: BlockGather (3D only, good for very high densities)

```bash
# Compare methods for 1D
./rocfinufft1d1_test 1 4096  # NUptsdriven
./rocfinufft1d1_test 2 4096  # Subproblem

# Compare methods for 2D
./rocfinufft2d1_test 1 256 256  # NUptsdriven
./rocfinufft2d1_test 2 256 256  # Subproblem
```

### Performance Benchmarking
```bash
# Large-scale 1D performance test
./rocfinufft1d1_test 1 1048576

# Large-scale 2D performance test  
./rocfinufft2d1_test 1 1024 1024

# Batch processing performance
./rocfinufft2d1many_test 1 128 128 64  # 64 simultaneous transforms
```

### Tolerance Testing
```bash
# Test different precisions
./rocfinufft1d1_test 1 4096 4096 1e-3   # Low precision
./rocfinufft1d1_test 1 4096 4096 1e-6   # Medium precision  
./rocfinufft1d1_test 1 4096 4096 1e-12  # High precision (double only)
```

## Expected Results

### Performance Targets
On modern AMD GPUs (e.g., MI250, RX 6900 XT), expect:
- **1D**: 100M+ NU points/second for large problems
- **2D**: 50M+ NU points/second for large problems
- **3D**: 20M+ NU points/second for large problems

### Accuracy Validation
- Relative errors should be O(tolerance) for well-conditioned problems
- Single precision: typically 1e-6 to 1e-7 relative error
- Double precision: typically 1e-12 to 1e-14 relative error

## Troubleshooting

### Common Issues

1. **ROCm Not Found**
   ```
   Error: cannot find hip/hip_runtime.h
   ```
   Solution: Set `ROCM_PATH` correctly or install ROCm

2. **Architecture Mismatch** 
   ```
   Error: No device code available for this target
   ```
   Solution: Specify correct `HIPARCH` for your GPU

3. **Memory Errors**
   ```
   Error: hipMalloc failed
   ```
   Solution: Reduce problem size or check GPU memory

4. **Performance Issues**
   - Ensure GPU clocks are not throttled
   - Use appropriate method for problem density
   - Check CPU-GPU transfer times

### GPU Information
Check your AMD GPU details:
```bash
rocm-smi
rocminfo | grep gfx
```

### Debug Building
Enable debug mode for troubleshooting:
```bash
make -f Makefile.rocm all HIPFLAGS="-g -O0 -DDEBUG"
```

## Validation Against cuFINUFFT

To validate mathematical correctness against the original cuFINUFFT:

1. Run equivalent test with cuFINUFFT
2. Compare output arrays element-wise
3. Verify relative errors are within tolerance
4. Check performance is comparable

## Architecture-Specific Notes

### RDNA (RX 6000/7000 series)
- Optimized for gaming workloads
- May require tuning for compute-heavy operations
- Good bandwidth for 1D/2D transforms

### CDNA (MI100/MI200 series)
- Optimized for HPC workloads  
- Excellent double precision performance
- High memory bandwidth for large 3D transforms

### Performance Tuning
- Adjust `gpu_binsizex/y/z` parameters for different architectures
- Consider `gpu_maxsubprobsize` tuning for memory hierarchy
- Test different `gpu_method` choices for your specific use case

## Contributing

When adding new tests:
1. Follow existing naming convention: `rocfinufft{dim}{type}_test.hip`
2. Add targets to `Makefile.rocm`
3. Include accuracy validation against direct computation
4. Document expected performance ranges
5. Test on multiple GPU architectures if possible