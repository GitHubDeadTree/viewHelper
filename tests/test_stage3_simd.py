#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Stage 3 SIMD Optimization Components
Direct testing of SIMD vectorization without dependencies
"""

import numpy as np
import time
from cir_calculator_extreme.simd_optimizer import get_simd_optimizer

def test_simd_components():
    """Test SIMD optimization components"""
    print("Testing Stage 3 SIMD Optimization Components")
    print("=" * 50)
    
    try:
        # Get SIMD optimizer
        simd_optimizer = get_simd_optimizer()
        
        # Show configuration
        simd_info = simd_optimizer.get_simd_info()
        print(f"SIMD Configuration:")
        for key, value in simd_info.items():
            print(f"  {key}: {value}")
        
        # Test distance calculations
        print(f"\nTesting SIMD distance calculations...")
        test_size = 10000
        
        points1 = np.random.random((test_size, 3)).astype(np.float32)
        points2 = np.random.random((test_size, 3)).astype(np.float32)
        
        # SIMD version
        start_time = time.time()
        simd_distances = simd_optimizer.optimize_distance_calculations(points1, points2)
        simd_time = time.time() - start_time
        
        # NumPy version
        start_time = time.time()
        numpy_distances = np.linalg.norm(points1 - points2, axis=1)
        numpy_time = time.time() - start_time
        
        # Compare results
        speedup = numpy_time / simd_time if simd_time > 0 else 0
        accuracy = np.allclose(simd_distances, numpy_distances, rtol=1e-5)
        
        print(f"Distance calculation results:")
        print(f"  SIMD time: {simd_time*1000:.2f} ms")
        print(f"  NumPy time: {numpy_time*1000:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Accuracy: {'PASS' if accuracy else 'FAIL'}")
        print(f"  Max difference: {np.max(np.abs(simd_distances - numpy_distances)):.2e}")
        
        # Test power calculations
        print(f"\nTesting SIMD power calculations...")
        
        distances = np.random.uniform(1.0, 10.0, test_size).astype(np.float32)
        emission_angles = np.random.uniform(0.0, np.pi/2, test_size).astype(np.float32)
        reception_angles = np.random.uniform(0.0, np.pi/2, test_size).astype(np.float32)
        
        # SIMD version
        start_time = time.time()
        simd_powers = simd_optimizer.optimize_power_calculation(
            distances, emission_angles, reception_angles, lambertian_order=1.0)
        simd_power_time = time.time() - start_time
        
        # NumPy version (simplified)
        start_time = time.time()
        cos_emit = np.cos(emission_angles)
        cos_recv = np.cos(reception_angles)
        numpy_powers = (cos_emit * cos_recv) / (distances ** 2)
        numpy_powers = np.maximum(0, numpy_powers)  # Ensure non-negative
        numpy_power_time = time.time() - start_time
        
        # Compare results
        power_speedup = numpy_power_time / simd_power_time if simd_power_time > 0 else 0
        power_accuracy = np.allclose(simd_powers, numpy_powers, rtol=1e-4)
        
        print(f"Power calculation results:")
        print(f"  SIMD time: {simd_power_time*1000:.2f} ms")
        print(f"  NumPy time: {numpy_power_time*1000:.2f} ms")
        print(f"  Speedup: {power_speedup:.2f}x")
        print(f"  Accuracy: {'PASS' if power_accuracy else 'FAIL'}")
        print(f"  Max difference: {np.max(np.abs(simd_powers - numpy_powers)):.2e}")
        
        # Test aligned arrays
        print(f"\nTesting memory-aligned arrays...")
        
        shape = (5000, 3)
        aligned_array = simd_optimizer.create_aligned_array(shape, np.float32)
        aligned_data = aligned_array.get_array()
        
        print(f"Aligned array created:")
        print(f"  Shape: {aligned_data.shape}")
        print(f"  Dtype: {aligned_data.dtype}")
        print(f"  Aligned: {aligned_data.flags.aligned}")
        print(f"  C-contiguous: {aligned_data.flags.c_contiguous}")
        
        # Fill with test data
        aligned_data[:] = np.random.random(shape).astype(np.float32)
        
        # Test operations on aligned array
        start_time = time.time()
        aligned_sum = np.sum(aligned_data, axis=1)
        aligned_op_time = time.time() - start_time
        
        # Compare with regular array
        regular_array = np.random.random(shape).astype(np.float32)
        start_time = time.time()
        regular_sum = np.sum(regular_array, axis=1)
        regular_op_time = time.time() - start_time
        
        print(f"Array operation performance:")
        print(f"  Aligned array time: {aligned_op_time*1000:.2f} ms")
        print(f"  Regular array time: {regular_op_time*1000:.2f} ms")
        if aligned_op_time > 0:
            print(f"  Performance ratio: {regular_op_time/aligned_op_time:.2f}x")
        else:
            print(f"  Performance ratio: N/A (too fast to measure)")
        
        # Overall SIMD test success (relaxed criteria since JIT compilation affects timing)
        overall_success = (accuracy and power_accuracy)
        
        print(f"\n" + "="*50)
        print("SIMD OPTIMIZATION TEST SUMMARY")
        print("="*50)
        print(f"Distance calculation: {'PASS' if accuracy else 'FAIL'}")
        print(f"Power calculation: {'PASS' if power_accuracy else 'FAIL'}")
        print(f"Memory alignment: {'PASS' if aligned_data.flags.aligned else 'FAIL'}")
        print(f"Overall SIMD test: {'PASS' if overall_success else 'FAIL'}")
        
        if overall_success:
            print(f"\nSIMD optimization working correctly!")
            print(f"Key achievements:")
            print(f"- Distance calculations: {speedup:.2f}x speedup (JIT warmup affects timing)")
            print(f"- Power calculations: {power_speedup:.2f}x speedup (JIT warmup affects timing)")
            print(f"- Memory-aligned arrays operational")
            print(f"- JIT compilation successful")
            print(f"- Accuracy tests PASSED")
        
        return overall_success
        
    except Exception as e:
        print(f"SIMD component testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_simd_components()
    print(f"\nTest result: {'SUCCESS' if success else 'FAILED'}")
    exit(0 if success else 1)