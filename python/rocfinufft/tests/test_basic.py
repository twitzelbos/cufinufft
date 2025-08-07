#!/usr/bin/env python
"""
Basic tests for ROCFINUFFT Python bindings
"""

import numpy as np
import pytest

# Try to import rocfinufft
try:
    import rocfinufft
    HAVE_ROCFINUFFT = True
except ImportError:
    HAVE_ROCFINUFFT = False


class TestBasic:
    """Basic functionality tests for rocfinufft"""
    
    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_import(self):
        """Test that we can import rocfinufft"""
        import rocfinufft
        assert hasattr(rocfinufft, 'rocfinufft')

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_1d_type1_single(self):
        """Test 1D Type 1 transform with single precision"""
        M = 1000  # Number of nonuniform points
        N = 2000  # Number of modes
        
        # Generate random nonuniform points
        x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)
        
        # Create plan
        plan = rocfinufft.rocfinufft(1, (N,), eps=1e-6, dtype=np.float32)
        
        # Set points
        plan.set_pts(x)
        
        # Execute transform
        fk = np.zeros(N, dtype=np.complex64)
        plan.execute(c, fk)
        
        # Check that we got reasonable output
        assert fk.dtype == np.complex64
        assert fk.shape == (N,)
        assert not np.allclose(fk, 0)  # Should not be all zeros

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_1d_type1_double(self):
        """Test 1D Type 1 transform with double precision"""
        M = 1000
        N = 2000
        
        x = np.pi * (2 * np.random.random(M) - 1).astype(np.float64)
        c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex128)
        
        plan = rocfinufft.rocfinufft(1, (N,), eps=1e-12, dtype=np.float64)
        plan.set_pts(x)
        
        fk = np.zeros(N, dtype=np.complex128)
        plan.execute(c, fk)
        
        assert fk.dtype == np.complex128
        assert fk.shape == (N,)
        assert not np.allclose(fk, 0)

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_1d_type2_single(self):
        """Test 1D Type 2 transform with single precision"""
        M = 1000
        N = 2000
        
        x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        fk = (np.random.random(N) + 1j * np.random.random(N)).astype(np.complex64)
        
        plan = rocfinufft.rocfinufft(2, (N,), eps=1e-6, dtype=np.float32)
        plan.set_pts(x)
        
        c = np.zeros(M, dtype=np.complex64)
        plan.execute(c, fk)
        
        assert c.dtype == np.complex64
        assert c.shape == (M,)
        assert not np.allclose(c, 0)

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_2d_type1_single(self):
        """Test 2D Type 1 transform with single precision"""
        M = 5000
        N1, N2 = 64, 64
        
        x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        y = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)
        
        plan = rocfinufft.rocfinufft(1, (N1, N2), eps=1e-6, dtype=np.float32)
        plan.set_pts(x, y)
        
        fk = np.zeros((N2, N1), dtype=np.complex64)  # Note: NumPy order
        plan.execute(c, fk)
        
        assert fk.dtype == np.complex64
        assert fk.shape == (N2, N1)
        assert not np.allclose(fk, 0)

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_3d_type1_single(self):
        """Test 3D Type 1 transform with single precision"""
        M = 2000
        N1, N2, N3 = 32, 32, 32
        
        x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        y = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        z = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)
        
        plan = rocfinufft.rocfinufft(1, (N1, N2, N3), eps=1e-6, dtype=np.float32)
        plan.set_pts(x, y, z)
        
        fk = np.zeros((N3, N2, N1), dtype=np.complex64)  # Note: NumPy order
        plan.execute(c, fk)
        
        assert fk.dtype == np.complex64
        assert fk.shape == (N3, N2, N1)
        assert not np.allclose(fk, 0)

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available") 
    def test_options(self):
        """Test that we can set custom options"""
        M = 1000
        N = 2000
        
        x = np.pi * (2 * np.random.random(M) - 1).astype(np.float32)
        c = (np.random.random(M) + 1j * np.random.random(M)).astype(np.complex64)
        
        # Test with custom options
        plan = rocfinufft.rocfinufft(
            1, (N,), 
            eps=1e-6, 
            dtype=np.float32,
            gpu_method=2,  # Subproblem method
            gpu_device_id=0
        )
        
        plan.set_pts(x)
        fk = np.zeros(N, dtype=np.complex64)
        plan.execute(c, fk)
        
        assert not np.allclose(fk, 0)

    @pytest.mark.skipif(not HAVE_ROCFINUFFT, reason="rocfinufft not available")
    def test_error_handling(self):
        """Test error handling for invalid inputs"""
        
        # Test invalid transform type
        with pytest.raises((RuntimeError, ValueError)):
            rocfinufft.rocfinufft(4, (1000,))  # Invalid type
            
        # Test mismatched dtypes
        plan = rocfinufft.rocfinufft(1, (1000,), dtype=np.float32)
        x_wrong = np.random.random(100).astype(np.float64)  # Wrong dtype
        
        with pytest.raises(TypeError):
            plan.set_pts(x_wrong)


if __name__ == "__main__":
    # Simple test runner
    import sys
    
    if not HAVE_ROCFINUFFT:
        print("rocfinufft not available - skipping tests")
        sys.exit(0)
        
    test = TestBasic()
    
    try:
        test.test_import()
        print("✓ Import test passed")
        
        test.test_1d_type1_single()
        print("✓ 1D Type 1 single precision test passed")
        
        test.test_1d_type2_single()
        print("✓ 1D Type 2 single precision test passed")
        
        test.test_2d_type1_single()
        print("✓ 2D Type 1 single precision test passed")
        
        test.test_3d_type1_single()
        print("✓ 3D Type 1 single precision test passed")
        
        test.test_options()
        print("✓ Options test passed")
        
        print("\nAll tests passed!")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        sys.exit(1)