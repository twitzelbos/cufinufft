# ROCFINUFFT Python Wrapper

Python bindings for ROCFINUFFT, the AMD ROCm port of cuFINUFFT for nonuniform Fast Fourier Transforms on AMD GPUs.

## Installation

First, ensure you have ROCm and ROCFINUFFT installed:

```bash
# Build the ROCFINUFFT library
cd /path/to/cufinufft
make -f Makefile.rocm lib

# Install the Python wrapper
pip install -e python/
```

## Basic Usage

```python
import numpy as np
import rocfinufft

# Create random nonuniform points
M = 100000
x = np.pi * (2 * np.random.random(M) - 1)  # Points in [-π, π)

# Create random data at those points
c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)

# Set up the transform (1D, type 1, single precision)
N = 200000  # Number of Fourier modes
plan = rocfinufft.rocfinufft(1, (N,), eps=1e-6, dtype=np.float32)

# Set the nonuniform points
plan.set_pts(x)

# Allocate output array
fk = np.zeros(N, dtype=np.complex64)

# Execute the transform
plan.execute(c, fk)

# fk now contains the nonuniform FFT of c
```

## Examples

### 1D Transform
```python
import numpy as np
import rocfinufft

M = 50000  # Number of nonuniform points
N = 100000  # Number of modes

# Random points in [-π, π)
x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)

# Type 1: nonuniform to uniform
plan1 = rocfinufft.rocfinufft(1, (N,), eps=1e-6, dtype=np.float32)
plan1.set_pts(x)
fk = np.zeros(N, dtype=np.complex64)
plan1.execute(c, fk)

# Type 2: uniform to nonuniform  
plan2 = rocfinufft.rocfinufft(2, (N,), eps=1e-6, dtype=np.float32)
plan2.set_pts(x)
fk_in = (np.random.random(N) + 1j * np.random.random(N)).astype(np.complex64)
c_out = np.zeros(M, dtype=np.complex64)
plan2.execute(c_out, fk_in)
```

### 2D Transform
```python
import numpy as np
import rocfinufft

M = 100000  # Number of nonuniform points
N1, N2 = 256, 256  # Grid size

# Random points in [-π, π) × [-π, π)
x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
y = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)

# 2D Type 1 transform
plan = rocfinufft.rocfinufft(1, (N1, N2), eps=1e-6, dtype=np.float32)
plan.set_pts(x, y)
fk = np.zeros((N2, N1), dtype=np.complex64)  # Note: NumPy order is (N2, N1)
plan.execute(c, fk)
```

### 3D Transform with Double Precision
```python
import numpy as np
import rocfinufft

M = 50000  # Number of nonuniform points
N1, N2, N3 = 64, 64, 64  # Grid size

# Random points in [-π, π)³
x = np.pi * (2 * np.random.random(M) - 1).astype(np.float64)
y = np.pi * (2 * np.random.random(M) - 1).astype(np.float64)
z = np.pi * (2 * np.random.random(M) - 1).astype(np.float64)
c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex128)

# 3D Type 1 transform with double precision
plan = rocfinufft.rocfinufft(1, (N1, N2, N3), eps=1e-12, dtype=np.float64)
plan.set_pts(x, y, z)
fk = np.zeros((N3, N2, N1), dtype=np.complex128)  # Note: NumPy order
plan.execute(c, fk)
```

### Advanced Options
```python
import numpy as np
import rocfinufft

# Use custom GPU method and device
plan = rocfinufft.rocfinufft(
    1, (100000,),
    eps=1e-6, 
    dtype=np.float32,
    gpu_method=2,        # Use subproblem method
    gpu_device_id=0,     # Use specific GPU
    gpu_maxsubprobsize=1024  # Tune subproblem size
)
```

## API Reference

### rocfinufft.rocfinufft(nufft_type, modes, n_trans=1, eps=1e-6, isign=None, dtype=np.float32, **kwargs)

Create a ROCFINUFFT plan.

**Parameters:**
- `nufft_type`: Transform type (1 or 2)
- `modes`: Tuple specifying number of modes in each dimension
- `n_trans`: Number of simultaneous transforms (default: 1)
- `eps`: Tolerance (default: 1e-6)
- `isign`: Sign of exponent (+1 or -1, auto-detected if None)
- `dtype`: Precision (np.float32 or np.float64, default: np.float32)
- `**kwargs`: Additional options (gpu_method, gpu_device_id, etc.)

**Methods:**
- `set_pts(kx, ky=None, kz=None)`: Set nonuniform point locations
- `execute(c, fk)`: Execute the transform

## Performance Tips

1. **Use single precision** when possible for better performance on gaming GPUs
2. **Batch multiple transforms** using `n_trans` parameter
3. **Choose appropriate method** via `gpu_method` option:
   - Method 1: NUptsdriven (good for moderate densities)
   - Method 2: Subproblem (good for high densities)
4. **Tune memory parameters** for your specific GPU architecture
5. **Keep arrays on GPU** between operations when possible

## Requirements

- ROCm 5.0+
- AMD GPU with gfx900+ architecture
- NumPy 1.10+
- ROCFINUFFT library compiled and installed

## Troubleshooting

### Library Not Found
```python
RuntimeError: Failed to find a suitable rocfinufft library
```
Ensure `librocfinufft.so` is in your library path or set `LD_LIBRARY_PATH`.

### GPU Memory Errors
Reduce problem size or use smaller batch sizes. Check available GPU memory with `rocm-smi`.

### Performance Issues
- Try different `gpu_method` values
- Tune `gpu_maxsubprobsize` for your architecture
- Ensure GPU is not throttled (`rocm-smi` to check clocks)