#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple Stage 1 Test without emojis
"""

import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

# Create a simplified synthetic test
def create_test_data(n_paths=10000):
    """Create synthetic test data"""
    np.random.seed(42)  # For reproducible results
    
    data = {
        'PathLength_m': np.random.uniform(1.0, 20.0, n_paths),
        'EmissionAngle_rad': np.random.uniform(0.0, np.pi/3, n_paths),
        'ReceptionAngle_rad': np.random.uniform(0.0, np.pi/3, n_paths),
        'ReflectanceProduct': np.random.uniform(0.1, 1.0, n_paths),
        'OriginalEmittedPower_W': np.random.uniform(0.001, 0.01, n_paths),
        'ReflectionCount': np.random.randint(0, 5, n_paths)
    }
    
    return pd.DataFrame(data)

def test_original_calculation(data):
    """Test original calculation approach"""
    print("Testing original calculation approach...")
    
    # Simulate original calculation (simplified)
    start_time = time.time()
    
    # Extract data
    distances = data['PathLength_m'].values
    emission_angles = data['EmissionAngle_rad'].values
    reception_angles = data['ReceptionAngle_rad'].values
    reflectance_products = data['ReflectanceProduct'].values
    emitted_powers = data['OriginalEmittedPower_W'].values
    
    # Original approach: Python loops (simulated)
    results = []
    A_receiver = 4.938271e-10
    m_lambertian = 1.0
    
    for i in range(len(distances)):
        cos_emission = np.cos(emission_angles[i])
        cos_reception = np.cos(reception_angles[i])
        lambertian_pattern = cos_emission ** m_lambertian
        
        distance_attenuation = 1.0 / (distances[i] ** 2)
        path_gain = (A_receiver * (m_lambertian + 1) * lambertian_pattern *
                    cos_reception * reflectance_products[i] * distance_attenuation) / (2 * np.pi)
        
        received_power = emitted_powers[i] * path_gain
        results.append(received_power)
    
    original_time = time.time() - start_time
    original_powers = np.array(results)
    
    return original_powers, original_time

def test_vectorized_calculation(data):
    """Test vectorized calculation approach"""
    print("Testing vectorized calculation approach...")
    
    start_time = time.time()
    
    # Extract data as numpy arrays
    distances = data['PathLength_m'].values
    emission_angles = data['EmissionAngle_rad'].values
    reception_angles = data['ReceptionAngle_rad'].values
    reflectance_products = data['ReflectanceProduct'].values
    emitted_powers = data['OriginalEmittedPower_W'].values
    
    # Vectorized approach: All NumPy operations
    A_receiver = 4.938271e-10
    m_lambertian = 1.0
    
    # Vectorized trigonometric calculations
    cos_emission = np.cos(emission_angles)
    cos_reception = np.cos(reception_angles)
    lambertian_pattern = np.power(cos_emission, m_lambertian)
    
    # Vectorized distance attenuation
    distance_attenuation = 1.0 / (distances ** 2)
    
    # Vectorized path gain calculation
    path_gains = (A_receiver * (m_lambertian + 1) * lambertian_pattern *
                 cos_reception * reflectance_products * distance_attenuation) / (2 * np.pi)
    
    # Vectorized power calculation
    vectorized_powers = emitted_powers * path_gains
    
    vectorized_time = time.time() - start_time
    
    return vectorized_powers, vectorized_time

def run_stage1_performance_test():
    """Run Stage 1 performance test"""
    print("Stage 1 Vectorization Performance Test")
    print("=" * 45)
    
    # Test different data sizes
    test_sizes = [1000, 5000, 10000, 20000]
    
    results = {}
    
    for size in test_sizes:
        print(f"\nTesting with {size:,} paths:")
        print("-" * 30)
        
        # Create test data
        test_data = create_test_data(size)
        
        # Test original approach
        original_powers, original_time = test_original_calculation(test_data)
        original_rate = size / original_time if original_time > 0 else 0
        
        print(f"Original: {original_time:.4f}s ({original_rate:.0f} paths/sec)")
        
        # Test vectorized approach
        vectorized_powers, vectorized_time = test_vectorized_calculation(test_data)
        vectorized_rate = size / vectorized_time if vectorized_time > 0 else 0
        
        print(f"Vectorized: {vectorized_time:.4f}s ({vectorized_rate:.0f} paths/sec)")
        
        # Calculate speedup
        speedup = original_time / vectorized_time if vectorized_time > 0 else 0
        print(f"Speedup: {speedup:.2f}x")
        
        # Accuracy check
        if len(original_powers) == len(vectorized_powers):
            max_error = np.max(np.abs(original_powers - vectorized_powers))
            print(f"Max error: {max_error:.2e}")
            
            # Check if results are identical
            results_identical = np.allclose(original_powers, vectorized_powers, rtol=1e-12, atol=1e-15)
            print(f"Results identical: {results_identical}")
        
        results[size] = {
            'original_time': original_time,
            'vectorized_time': vectorized_time,
            'speedup': speedup,
            'original_rate': original_rate,
            'vectorized_rate': vectorized_rate,
            'max_error': max_error if 'max_error' in locals() else 0
        }
    
    # Summary
    print(f"\n" + "=" * 45)
    print("PERFORMANCE SUMMARY")
    print("=" * 45)
    
    for size, result in results.items():
        print(f"{size:>6,} paths: {result['speedup']:6.1f}x speedup, "
              f"{result['vectorized_rate']:8.0f} paths/sec, "
              f"error: {result['max_error']:.2e}")
    
    # Stage 1 success criteria check
    print(f"\nStage 1 Success Criteria:")
    avg_speedup = np.mean([r['speedup'] for r in results.values()])
    max_rate = max([r['vectorized_rate'] for r in results.values()])
    max_error = max([r['max_error'] for r in results.values()])
    
    print(f"- Average speedup: {avg_speedup:.1f}x (target: >= 10x)")
    print(f"- Max processing rate: {max_rate:.0f} paths/sec (target: >= 10,000)")
    print(f"- Max accuracy error: {max_error:.2e} (target: < 1e-10)")
    
    speedup_pass = avg_speedup >= 10
    rate_pass = max_rate >= 10000
    accuracy_pass = max_error < 1e-10
    
    print(f"\nCriteria Results:")
    print(f"- Speedup: {'PASS' if speedup_pass else 'FAIL'}")
    print(f"- Processing rate: {'PASS' if rate_pass else 'FAIL'}")
    print(f"- Accuracy: {'PASS' if accuracy_pass else 'FAIL'}")
    
    overall_pass = speedup_pass and rate_pass and accuracy_pass
    print(f"\nOverall Stage 1 Result: {'PASS' if overall_pass else 'FAIL'}")
    
    if overall_pass:
        print("Stage 1 vectorization is ready for integration!")
    else:
        print("Stage 1 vectorization needs further optimization.")
    
    return overall_pass

if __name__ == "__main__":
    success = run_stage1_performance_test()
    sys.exit(0 if success else 1)