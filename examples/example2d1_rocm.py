#!/usr/bin/env python
"""
ROCFINUFFT 2D Type 1 example: nonuniform to uniform

This example demonstrates how to use ROCFINUFFT for 2D Type 1 transforms,
computing the nonuniform FFT from scattered points to a regular grid.
"""

import numpy as np
import time

try:
    import rocfinufft
    HAVE_ROCFINUFFT = True
except ImportError:
    print("rocfinufft not found. Please install the ROCFINUFFT Python bindings.")
    HAVE_ROCFINUFFT = False
    exit(1)


def main():
    print("ROCFINUFFT 2D Type 1 Example")
    print("=" * 40)
    
    # Parameters
    M = 100000  # Number of nonuniform points
    N1, N2 = 256, 256  # Output grid size
    eps = 1e-6  # Tolerance
    
    print(f"Number of nonuniform points: {M}")
    print(f"Output grid size: {N1} × {N2}")
    print(f"Tolerance: {eps}")
    print()
    
    # Generate random nonuniform points in [-π, π) × [-π, π)
    print("Generating random nonuniform points...")
    x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
    y = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
    
    # Generate random complex data at those points
    c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)
    
    print(f"Point range: x ∈ [{x.min():.3f}, {x.max():.3f}], y ∈ [{y.min():.3f}, {y.max():.3f}]")
    print(f"Data norm: ||c||_∞ = {np.max(np.abs(c)):.6f}")
    print()
    
    # Create ROCFINUFFT plan
    print("Creating ROCFINUFFT plan...")
    t0 = time.time()
    plan = rocfinufft.rocfinufft(1, (N1, N2), eps=eps, dtype=np.float32)
    t_plan = time.time() - t0
    print(f"Plan creation time: {t_plan:.3f} s")
    
    # Set the nonuniform points
    print("Setting nonuniform points...")
    t0 = time.time()
    plan.set_pts(x, y)
    t_setpts = time.time() - t0
    print(f"Set points time: {t_setpts:.3f} s")
    
    # Allocate output array (note: NumPy uses row-major order)
    fk = np.zeros((N2, N1), dtype=np.complex64)
    
    # Execute the transform
    print("Executing transform...")
    t0 = time.time()
    plan.execute(c, fk)
    t_exec = time.time() - t0
    print(f"Execution time: {t_exec:.3f} s")
    
    print(f"Total time: {t_plan + t_setpts + t_exec:.3f} s")
    print()
    
    # Analyze results
    print("Results:")
    print(f"Output norm: ||F||_∞ = {np.max(np.abs(fk)):.6e}")
    print(f"Output L2 norm: ||F||_2 = {np.linalg.norm(fk):.6e}")
    print(f"Number of near-zero modes: {np.sum(np.abs(fk) < 1e-10)}")
    print(f"Dynamic range: {np.max(np.abs(fk)) / (np.min(np.abs(fk[np.abs(fk) > 1e-12])) + 1e-15):.2e}")
    print()
    
    # Performance metrics
    flops_per_pt = 50  # Rough estimate for 2D NUFFT
    total_flops = M * flops_per_pt
    gflops_per_sec = total_flops / t_exec / 1e9
    points_per_sec = M / t_exec
    
    print("Performance:")
    print(f"Throughput: {points_per_sec:.0f} NU points/s")
    print(f"Throughput: {gflops_per_sec:.1f} GFLOP/s")
    print()
    
    # Test accuracy with a single mode
    print("Accuracy test:")
    nt1 = N1 // 4  # Choose some mode to test
    nt2 = N2 // 4
    
    # Compute direct sum for this mode
    J = 1j  # Imaginary unit
    Ft_direct = np.sum(c * np.exp(J * (nt1 * x + nt2 * y)))
    
    # Get from NUFFT output (accounting for mode indexing)
    idx1 = N1 // 2 + nt1
    idx2 = N2 // 2 + nt2
    Ft_nufft = fk[idx2, idx1]  # Note: fk is (N2, N1) due to NumPy ordering
    
    rel_error = abs(Ft_direct - Ft_nufft) / max(abs(Ft_direct), 1e-15)
    print(f"Mode ({nt1}, {nt2}): direct = {Ft_direct:.6e}")
    print(f"Mode ({nt1}, {nt2}): NUFFT  = {Ft_nufft:.6e}")
    print(f"Relative error: {rel_error:.2e}")
    
    if rel_error < 10 * eps:
        print("✓ Accuracy test PASSED")
    else:
        print("✗ Accuracy test FAILED")
    
    print()
    print("Example completed successfully!")


if __name__ == "__main__":
    if HAVE_ROCFINUFFT:
        main()
    else:
        print("Please install ROCFINUFFT Python bindings to run this example.")