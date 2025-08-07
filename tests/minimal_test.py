#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal NEE Test - Skip configuration creation
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def create_minimal_configs():
    """Create minimal configuration files"""
    
    # Create light source config
    light_config = {
        "light_sources": [
            {
                "id": "LED_1",
                "position": [0.0, 0.3, 10.0],
                "normal_vector": [0.0, 0.0, -1.0],
                "power_W": 100.0,
                "half_power_angle_deg": 60.0,
                "lambertian_order": 1.0
            }
        ],
        "system_parameters": {
            "refractive_index": 1.0,
            "environment_factor": 1.0
        }
    }
    
    # Create PD config
    pd_config = {
        "photodetectors": [
            {
                "id": "PD_1",
                "position": [0.0, 0.0, 0.0],
                "normal_vector": [0.0, 0.0, 1.0],
                "area_m2": 4.938271e-10,
                "fov_deg": 180.0,
                "optical_filter_gain": 1.0,
                "optical_concentration": 1.0,
                "responsivity_A_per_W": 0.4
            }
        ],
        "system_parameters": {
            "refractive_index": 1.0,
            "environment_factor": 1.0
        }
    }
    
    # Save configs
    with open("light_source_config.json", "w") as f:
        json.dump(light_config, f, indent=2)
    
    with open("pd_config.json", "w") as f:
        json.dump(pd_config, f, indent=2)
    
    print("Created configuration files")

def create_test_data():
    """Create simple test data with NEE support"""
    data = []
    
    # Add a few simple paths
    for i in range(3):
        path = {
            'PathLength_m': 10.0 + i,
            'EmissionAngle_rad': 0.1,
            'ReceptionAngle_rad': 0.1,
            'ReflectionCount': 0 if i == 0 else 1,
            'ReflectanceProduct': 1.0 if i == 0 else 0.8,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.0,
            'Vertex1_X': 1.0,
            'Vertex1_Y': 1.0,
            'Vertex1_Z': 2.0,
            'IsNEEPath': 0 if i == 0 else 1,
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        data.append(path)
    
    return pd.DataFrame(data)

def main():
    """Run minimal test"""
    print("MINIMAL NEE TEST")
    print("=" * 30)
    
    try:
        # Create configs
        create_minimal_configs()
        
        # Create test data
        test_data = create_test_data()
        print(f"Created {len(test_data)} test paths")
        
        # Save to CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("# Test data\n")
            test_data.to_csv(f, index=False)
            test_file = f.name
        
        print(f"Test file: {test_file}")
        
        # Import and test
        from cir_calculator_los import CIRCalculatorWithLoS
        
        # Initialize (this should work now)
        calc = CIRCalculatorWithLoS(test_file, led_total_power_W=1.0)
        
        # Load data (test NEE processing)
        calc.load_data()
        print("Data loaded successfully")
        
        print(f"NEE detected: {calc.has_nee_paths}")
        print(f"Path recalculated: {calc.path_length_recalculated}")
        
        # Simple calculations
        los_powers = calc.calculate_los_powers_formula()
        print(f"LoS powers: {len(los_powers)}")
        
        # Clean up
        os.unlink(test_file)
        os.unlink("light_source_config.json")
        os.unlink("pd_config.json")
        
        print("\nTEST PASSED!")
        return True
        
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)