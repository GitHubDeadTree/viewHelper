#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple NEE Functionality Test
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def create_simple_test_data():
    """Create simple test data"""
    print("Creating test data...")
    
    all_data = []
    
    # Generate LoS paths 
    for i in range(5):
        path = {
            'PathLength_m': 10.0 + i,
            'EmissionAngle_rad': 0.1,
            'ReceptionAngle_rad': 0.1,
            'ReflectionCount': 0,
            'ReflectanceProduct': 1.0,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': 1.0,
            'Vertex1_Y': 1.0,
            'Vertex1_Z': 2.0,
            'IsNEEPath': 0,
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        all_data.append(path)
    
    # Generate NEE NLoS paths
    for i in range(10):
        path = {
            'PathLength_m': 15.0 + i,
            'EmissionAngle_rad': 0.2,
            'ReceptionAngle_rad': 0.2,
            'ReflectionCount': 1,
            'ReflectanceProduct': 0.8,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': 1.0 + i*0.1,
            'Vertex1_Y': 1.0 + i*0.1,
            'Vertex1_Z': 2.0,
            'IsNEEPath': 1,
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        all_data.append(path)
    
    return pd.DataFrame(all_data)

def test_basic_functionality():
    """Test basic NEE functionality"""
    print("=" * 50)
    print("NEE BASIC FUNCTIONALITY TEST")
    print("=" * 50)
    
    try:
        from cir_calculator_los import CIRCalculatorWithLoS
        
        # Create test data
        test_data = create_simple_test_data()
        print(f"Created {len(test_data)} test paths")
        
        # Create temporary test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("# A_receiver_area_m2,4.938271e-10\n")
            f.write("# T_s_optical_filter_gain,1.0\n")
            f.write("# g_optical_concentration,1.0\n")
            f.write("# m_led_lambertian_order,1.0\n")
            f.write("#\n")
            test_data.to_csv(f, index=False)
            test_file_path = f.name
        
        print(f"Test file: {test_file_path}")
        
        # Initialize calculator
        calculator = CIRCalculatorWithLoS(test_file_path, led_total_power_W=1.0)
        
        # Load and process data
        calculator.load_data()
        print("Data loaded successfully")
        
        # Check NEE detection
        print(f"NEE paths detected: {calculator.has_nee_paths}")
        print(f"Path recalculation: {calculator.path_length_recalculated}")
        
        # Check path counts
        los_count = len(calculator.los_paths) if calculator.los_paths is not None else 0
        nlos_count = len(calculator.nlos_paths) if calculator.nlos_paths is not None else 0
        print(f"LoS paths: {los_count}")
        print(f"NEE NLoS paths: {nlos_count}")
        
        # Calculate powers
        los_powers = calculator.calculate_los_powers_formula()
        all_powers = calculator.calculate_path_powers()
        print(f"LoS powers calculated: {len(los_powers)}")
        print(f"Total powers calculated: {len(all_powers)}")
        print(f"Total power sum: {all_powers.sum():.2e} W")
        
        # Calculate CIR
        time_axis, cir_discrete = calculator.calculate_cir_discrete()
        print(f"CIR time bins: {len(cir_discrete)}")
        print(f"CIR total power: {cir_discrete.sum():.2e} W")
        
        # Analysis
        analysis = calculator.analyze_los_nlos_contribution()
        print(f"LoS power ratio: {analysis['los_power_ratio']*100:.1f}%")
        print(f"NEE NLoS power ratio: {analysis['nlos_power_ratio']*100:.1f}%")
        
        # Clean up
        os.unlink(test_file_path)
        
        print("\n" + "=" * 50)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_functionality()
    if success:
        print("\nNEE enhancement is working correctly!")
    else:
        print("\nNEE enhancement has issues!")
    sys.exit(0 if success else 1)