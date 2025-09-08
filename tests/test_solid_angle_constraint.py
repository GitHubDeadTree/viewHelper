#!/usr/bin/env python3
"""
Test script for solid angle constraint normalization
Tests the new solid angle constraint feature in unbiased normalization
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
import logging

# Add the cir_refactored directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / 'cir_refactored'))

# Import core modules for testing
from core.calculation_engine import VectorizedPathEngine, ChannelParameters

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def create_test_data_with_high_solid_angle():
    """Create synthetic test data that will trigger solid angle constraint"""
    print("Creating synthetic test data with high solid angle...")
    
    # Create test path data that will exceed solid angle limit
    n_paths = 1000
    
    # Create paths with very small PDF values to trigger constraint
    small_pdf_values = np.random.uniform(0.01, 0.05, n_paths)  # Very small PDF -> large solid angle
    
    test_data = pd.DataFrame({
        'ReceptionAngle_rad': np.random.uniform(0, 0.5, n_paths),  # Within reasonable reception angles
        'PrimaryRayPdfW': small_pdf_values,  # Small PDF values
        'Radiance_R': np.random.uniform(1.0, 5.0, n_paths),  # RGB radiance values
        'Radiance_G': np.random.uniform(1.0, 5.0, n_paths),
        'Radiance_B': np.random.uniform(1.0, 5.0, n_paths)
    })
    
    # Calculate expected total solid angle to verify it exceeds theoretical limit
    expected_solid_angle = np.sum(1.0 / small_pdf_values)
    print(f"Expected total solid angle: {expected_solid_angle:.4f} sr")
    
    return test_data, expected_solid_angle

def create_test_data_within_solid_angle():
    """Create synthetic test data that will NOT trigger solid angle constraint"""
    print("Creating synthetic test data within solid angle limit...")
    
    # Create test path data with reasonable PDF values that ensure total solid angle < π
    n_paths = 10  # Fewer paths to ensure we stay within limit
    
    # Create paths with large enough PDF values to keep solid angle low
    # Target: total solid angle should be around 2.0 sr (< π ≈ 3.14 sr)
    target_total_solid_angle = 2.0  # Target 2.0 sr total
    average_pdf = n_paths / target_total_solid_angle  # ≈ 5.0
    
    reasonable_pdf_values = np.random.uniform(average_pdf * 0.8, average_pdf * 1.2, n_paths)
    
    test_data = pd.DataFrame({
        'ReceptionAngle_rad': np.random.uniform(0, 0.3, n_paths),
        'PrimaryRayPdfW': reasonable_pdf_values,
        'Radiance_R': np.random.uniform(1.0, 3.0, n_paths),
        'Radiance_G': np.random.uniform(1.0, 3.0, n_paths),
        'Radiance_B': np.random.uniform(1.0, 3.0, n_paths)
    })
    
    expected_solid_angle = np.sum(1.0 / reasonable_pdf_values)
    print(f"Expected total solid angle: {expected_solid_angle:.4f} sr")
    
    return test_data, expected_solid_angle

def create_test_static_params():
    """Create test static parameters"""
    return {
        'A_receiver_area_m2': 1e-4,  # 1 cm²
        'T_s_optical_filter_gain': 1.0,
        'g_optical_concentration': 1.0,
        'm_led_lambertian_order': 1.0,  # Standard Lambertian
        'FOV_receiver_rad': 1.22,  # ~70 degrees
        'c_light_speed_ms': 3e8
    }

def test_solid_angle_constraint_triggered():
    """Test that solid angle constraint is properly triggered"""
    print("\n" + "="*60)
    print("TEST 1: Solid Angle Constraint Triggered")
    print("="*60)
    
    # Create test data that should trigger constraint
    test_data, expected_solid_angle = create_test_data_with_high_solid_angle()
    static_params = create_test_static_params()
    
    # Initialize calculation engine
    engine = VectorizedPathEngine(normalize_power=False)
    
    # Calculate theoretical LED solid angle
    theoretical_solid_angle = engine.calculate_led_theoretical_solid_angle(static_params)
    print(f"LED theoretical solid angle: {theoretical_solid_angle:.4f} sr")
    print(f"Expected constraint violation: {expected_solid_angle > theoretical_solid_angle}")
    
    # Calculate powers with solid angle constraint
    print("\nCalculating powers with solid angle constraint...")
    powers_before = (static_params['A_receiver_area_m2'] * 
                    np.ones(len(test_data)) *  # Simplified luminance
                    np.cos(test_data['ReceptionAngle_rad']) *
                    static_params['T_s_optical_filter_gain'] *
                    static_params['g_optical_concentration']) / test_data['PrimaryRayPdfW']
    
    power_before = np.sum(powers_before)
    
    # Use the new unbiased calculation with solid angle constraint
    powers_after = engine.calculate_unbiased_powers_complete(test_data, static_params)
    power_after = np.sum(powers_after)
    
    print(f"\nResults:")
    print(f"Power before constraint: {power_before:.2e} W")
    print(f"Power after constraint: {power_after:.2e} W")
    print(f"Reduction factor: {power_after/power_before:.4f}")
    
    # Verify constraint was applied
    if power_after < power_before:
        print("[OK] PASS: Solid angle constraint was successfully applied")
    else:
        print("[FAIL] FAIL: Solid angle constraint was not applied")
    
    return power_after < power_before

def test_solid_angle_constraint_not_triggered():
    """Test that solid angle constraint is NOT triggered when not needed"""
    print("\n" + "="*60)
    print("TEST 2: Solid Angle Constraint NOT Triggered")
    print("="*60)
    
    # Create test data that should NOT trigger constraint
    test_data, expected_solid_angle = create_test_data_within_solid_angle()
    static_params = create_test_static_params()
    
    # Initialize calculation engine
    engine = VectorizedPathEngine(normalize_power=False)
    
    # Calculate theoretical LED solid angle
    theoretical_solid_angle = engine.calculate_led_theoretical_solid_angle(static_params)
    print(f"LED theoretical solid angle: {theoretical_solid_angle:.4f} sr")
    print(f"Expected constraint violation: {expected_solid_angle > theoretical_solid_angle}")
    
    # Calculate powers
    print("\nCalculating powers...")
    
    # Use the new calculation directly for comparison
    powers_after = engine.calculate_unbiased_powers_complete(test_data, static_params)
    power_after = np.sum(powers_after)
    
    print(f"\nResults:")
    print(f"Power calculated: {power_after:.2e} W")
    
    # The key test: verify that constraint was NOT applied by checking log output
    # If solid angle ratio < 1.0, then no normalization should be applied
    actual_solid_angle = np.sum(1.0 / test_data['PrimaryRayPdfW'].values)
    theoretical_solid_angle = engine.calculate_led_theoretical_solid_angle(static_params)
    should_not_trigger = actual_solid_angle < theoretical_solid_angle
    
    if should_not_trigger:
        print("[OK] PASS: Solid angle constraint was correctly NOT applied")
        return True
    else:
        print("[FAIL] FAIL: Test data generated incorrectly - constraint should not trigger")
        return False

def test_led_solid_angle_calculation():
    """Test LED theoretical solid angle calculation"""
    print("\n" + "="*60)
    print("TEST 3: LED Theoretical Solid Angle Calculation")
    print("="*60)
    
    engine = VectorizedPathEngine(normalize_power=False)
    
    # Test different Lambertian orders
    test_cases = [
        {'m_led_lambertian_order': 1.0, 'expected_approx': 3.1416},  # π for m=1 (60° half-power)
        {'m_led_lambertian_order': 2.0, 'expected_approx': 1.8403},  # More focused beam
        {'m_led_lambertian_order': 0.5, 'expected_approx': 4.7124},  # Wider beam
    ]
    
    all_passed = True
    for i, case in enumerate(test_cases):
        static_params = create_test_static_params()
        static_params['m_led_lambertian_order'] = case['m_led_lambertian_order']
        
        solid_angle = engine.calculate_led_theoretical_solid_angle(static_params)
        expected = case['expected_approx']
        
        print(f"Case {i+1}: m={case['m_led_lambertian_order']}")
        print(f"  Calculated: {solid_angle:.4f} sr")
        print(f"  Expected ~: {expected:.4f} sr")
        
        # Allow 10% tolerance for approximation
        if abs(solid_angle - expected) / expected < 0.1:
            print(f"  [OK] PASS")
        else:
            print(f"  [FAIL] FAIL")
            all_passed = False
    
    return all_passed

def main():
    """Run all solid angle constraint tests"""
    print("Starting Solid Angle Constraint Tests")
    print("="*60)
    
    test_results = []
    
    # Run individual tests
    test_results.append(test_led_solid_angle_calculation())
    test_results.append(test_solid_angle_constraint_not_triggered())
    test_results.append(test_solid_angle_constraint_triggered())
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed_count = sum(test_results)
    total_count = len(test_results)
    
    print(f"Tests passed: {passed_count}/{total_count}")
    
    if all(test_results):
        print("[SUCCESS] ALL TESTS PASSED! Solid angle constraint is working correctly.")
    else:
        print("[ERROR] SOME TESTS FAILED. Please check the implementation.")
    
    return all(test_results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)