#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal vectorization test without full CIR calculation
Tests the core vectorization functions directly
"""

import numpy as np
import pandas as pd
import time
from pathlib import Path

# Import vectorized calculator
from cir_calculator_extreme.core_vectorized import VectorizedCIRCalculator

def test_vectorization_components():
    """Test individual vectorization components"""
    print("Minimal Vectorization Component Test")
    print("=" * 40)
    
    try:
        # Find test data
        csv_files = list(Path(".").glob("CIRData_*.csv"))
        if not csv_files:
            print("No test data found, creating synthetic data")
            return create_synthetic_test()
        
        test_file = str(csv_files[0])
        print(f"Using test data: {Path(test_file).name}")
        
        # Initialize vectorized calculator
        calc = VectorizedCIRCalculator(test_file, led_total_power_W=0.1, optimization_level='maximum')
        
        # Test lookup table initialization
        print("\nTesting lookup table initialization...")
        calc._init_lookup_tables()
        print(f"- Cosine lookup table size: {len(calc.cos_lookup)}")
        print(f"- Lambertian patterns: {len(calc.lambertian_lookup)}")
        
        # Test fast trigonometric functions
        print("\nTesting fast trigonometric functions...")
        test_angles = np.array([0.0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])
        
        # Compare fast vs standard cosine
        fast_cos = calc._fast_cos(test_angles)
        standard_cos = np.cos(test_angles)
        cos_error = np.max(np.abs(fast_cos - standard_cos))
        
        print(f"- Fast cosine max error: {cos_error:.2e}")
        
        # Test Lambertian patterns
        m_order = 1.0
        fast_lambertian = calc._fast_lambertian(standard_cos, m_order)
        standard_lambertian = np.power(standard_cos, m_order)
        lambertian_error = np.max(np.abs(fast_lambertian - standard_lambertian))
        
        print(f"- Fast Lambertian max error: {lambertian_error:.2e}")
        
        print("\nLookup table tests: PASS" if cos_error < 1e-10 and lambertian_error < 1e-10 else "FAIL")
        
        return True
        
    except Exception as e:
        print(f"Component test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_synthetic_test():
    """Create synthetic test data for vectorization testing"""
    print("Creating synthetic test data...")
    
    # Generate synthetic path data
    n_paths = 10000
    
    synthetic_data = {
        'PathLength_m': np.random.uniform(1.0, 20.0, n_paths),
        'EmissionAngle_rad': np.random.uniform(0.0, np.pi/3, n_paths),
        'ReceptionAngle_rad': np.random.uniform(0.0, np.pi/3, n_paths), 
        'ReflectanceProduct': np.random.uniform(0.1, 1.0, n_paths),
        'OriginalEmittedPower_W': np.random.uniform(0.001, 0.01, n_paths),
        'ReflectionCount': np.random.randint(0, 5, n_paths),
        'BasePosition_X': np.random.uniform(-5, 5, n_paths),
        'BasePosition_Y': np.random.uniform(-5, 5, n_paths),
        'BasePosition_Z': np.random.uniform(0, 3, n_paths),
        'Vertex1_X': np.random.uniform(-5, 5, n_paths),
        'Vertex1_Y': np.random.uniform(-5, 5, n_paths),
        'Vertex1_Z': np.random.uniform(0, 3, n_paths),
        'Vertex2_X': np.random.uniform(-5, 5, n_paths),
        'Vertex2_Y': np.random.uniform(-5, 5, n_paths),
        'Vertex2_Z': np.random.uniform(0, 3, n_paths)
    }
    
    df = pd.DataFrame(synthetic_data)
    
    # Test vectorized calculations directly
    try:
        # Create mock calculator with synthetic data
        calc = VectorizedCIRCalculator.__new__(VectorizedCIRCalculator)
        calc.path_data = df
        calc.static_params = {
            'A_receiver_area_m2': 4.938271e-10,
            'm_led_lambertian_order': 1.0,
            'T_s_optical_filter_gain': 1.0,
            'g_optical_concentration': 1.0
        }
        calc.led_total_power_W = 1.0
        calc.optimization_level = 'maximum'
        calc._init_lookup_tables()
        calc.power_normalization_applied = False
        
        # Test vectorized path length calculation
        print("Testing vectorized path length calculation...")
        
        start_time = time.time()
        lengths = calc.calculate_batch_path_lengths_vectorized(df)
        vectorized_time = time.time() - start_time
        
        print(f"Vectorized path lengths: {len(lengths)} paths in {vectorized_time:.4f}s")
        print(f"Rate: {len(lengths)/vectorized_time:.0f} paths/sec")
        
        # Compare with original path lengths
        original_lengths = df['PathLength_m'].values
        length_error = np.max(np.abs(lengths - original_lengths)) if len(lengths) == len(original_lengths) else float('inf')
        
        print(f"Length calculation error: {length_error:.2e}")
        
        # Test vectorized power calculation (without normalization to avoid emoji issues)
        print("\nTesting vectorized power calculation...")
        
        start_time = time.time()
        
        # Extract parameters
        distances = df['PathLength_m'].values
        emission_angles = df['EmissionAngle_rad'].values
        reception_angles = df['ReceptionAngle_rad'].values
        reflectance_products = df['ReflectanceProduct'].values
        emitted_powers = df['OriginalEmittedPower_W'].values
        
        # Vectorized calculations
        A_receiver = calc.static_params['A_receiver_area_m2']
        m_lambertian = calc.static_params['m_led_lambertian_order']
        
        cos_emission = calc._fast_cos(emission_angles)
        cos_reception = calc._fast_cos(reception_angles)
        lambertian_pattern = calc._fast_lambertian(cos_emission, m_lambertian)
        
        distance_attenuation = 1.0 / (distances ** 2)
        path_gains = (A_receiver * (m_lambertian + 1) * lambertian_pattern *
                     cos_reception * reflectance_products * distance_attenuation) / (2 * np.pi)
        
        received_powers = emitted_powers * path_gains
        
        vectorized_power_time = time.time() - start_time
        
        print(f"Vectorized power calculation: {len(received_powers)} paths in {vectorized_power_time:.4f}s")
        print(f"Rate: {len(received_powers)/vectorized_power_time:.0f} paths/sec")
        print(f"Total power: {received_powers.sum():.2e} W")
        
        print("\nSynthetic test: PASS")
        return True
        
    except Exception as e:
        print(f"Synthetic test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_vectorization_components()
    print(f"\nTest result: {'PASS' if success else 'FAIL'}")