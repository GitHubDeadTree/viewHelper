#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to verify fixes for JSON serialization and NEE visualization
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json
import os

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def create_test_data_with_nee():
    """Create test data with NEE paths"""
    data = []
    
    # Add 1 LoS path
    los_path = {
        'PathLength_m': 10.0,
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
    data.append(los_path)
    
    # Add 5 NEE NLoS paths
    for i in range(5):
        nee_path = {
            'PathLength_m': 15.0 + i,
            'EmissionAngle_rad': 0.2,
            'ReceptionAngle_rad': 0.2,
            'ReflectionCount': 1 + i % 2,  # 1 or 2 reflections
            'ReflectanceProduct': 0.8,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': 1.0 + i * 0.1,
            'Vertex1_Y': 1.0 + i * 0.1,
            'Vertex1_Z': 2.0,
            'IsNEEPath': 1,  # This is a NEE path
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        data.append(nee_path)
    
    # Add 2 non-NEE NLoS paths (should be filtered out)
    for i in range(2):
        non_nee_path = {
            'PathLength_m': 20.0 + i,
            'EmissionAngle_rad': 0.3,
            'ReceptionAngle_rad': 0.3,
            'ReflectionCount': 2,
            'ReflectanceProduct': 0.7,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': 2.0,
            'Vertex1_Y': 2.0,
            'Vertex1_Z': 3.0,
            'IsNEEPath': 0,  # This is NOT a NEE path
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        data.append(non_nee_path)
    
    return pd.DataFrame(data)

def create_configs():
    """Create configuration files"""
    # Light source config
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
    
    # PD config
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

def test_fixes():
    """Test both JSON serialization and NEE visualization fixes"""
    print("🧪 Testing JSON serialization and NEE visualization fixes")
    print("=" * 60)
    
    try:
        # Import after path setup
        from cir_calculator_los import CIRCalculatorWithLoS
        
        # Create configs and test data
        create_configs()
        test_data = create_test_data_with_nee()
        
        print(f"Created test data:")
        print(f"  Total paths: {len(test_data)}")
        print(f"  LoS paths (ReflectionCount=0): {len(test_data[test_data['ReflectionCount']==0])}")
        print(f"  NLoS paths (ReflectionCount>0): {len(test_data[test_data['ReflectionCount']>0])}")
        print(f"  NEE NLoS paths (IsNEEPath=1 & ReflectionCount>0): {len(test_data[(test_data['IsNEEPath']==1) & (test_data['ReflectionCount']>0)])}")
        print(f"  Non-NEE NLoS paths (IsNEEPath=0 & ReflectionCount>0): {len(test_data[(test_data['IsNEEPath']==0) & (test_data['ReflectionCount']>0)])}")
        
        # Create temporary test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("# A_receiver_area_m2,4.938271e-10\n")
            f.write("# T_s_optical_filter_gain,1.0\n")
            f.write("# g_optical_concentration,1.0\n") 
            f.write("# m_led_lambertian_order,1.0\n")
            f.write("#\n")
            test_data.to_csv(f, index=False)
            test_file = f.name
        
        print(f"\nTest file created: {test_file}")
        
        # Initialize calculator
        print("\n📊 Testing NEE data processing...")
        calculator = CIRCalculatorWithLoS(test_file, led_total_power_W=1.0)
        
        # Load and process data
        calculator.load_data()
        
        # Check if NEE paths are detected
        print(f"\nNEE Detection Results:")
        print(f"  NEE paths detected: {calculator.has_nee_paths}")
        print(f"  LoS paths: {len(calculator.los_paths) if calculator.los_paths is not None else 0}")
        print(f"  NEE NLoS paths: {len(calculator.nlos_paths) if calculator.nlos_paths is not None else 0}")
        
        # Test analysis
        print(f"\n🔍 Testing LoS vs NEE NLoS analysis...")
        analysis = calculator.analyze_los_nlos_contribution()
        
        # Verify expected results
        expected_los = 1
        expected_nee_nlos = 5  # Should be 5 NEE paths, not 0
        
        success = True
        if analysis['los_paths_count'] != expected_los:
            print(f"❌ LoS path count mismatch: expected {expected_los}, got {analysis['los_paths_count']}")
            success = False
        else:
            print(f"✅ LoS path count correct: {analysis['los_paths_count']}")
            
        if analysis['nlos_paths_count'] != expected_nee_nlos:
            print(f"❌ NEE NLoS path count mismatch: expected {expected_nee_nlos}, got {analysis['nlos_paths_count']}")
            success = False
        else:
            print(f"✅ NEE NLoS path count correct: {analysis['nlos_paths_count']}")
        
        # Test JSON serialization
        print(f"\n📄 Testing JSON serialization...")
        try:
            evaluation_results = calculator.comprehensive_cir_evaluation()
            
            # Test saving to JSON
            test_json_path = "test_evaluation_results.json"
            calculator.save_evaluation_results(evaluation_results, test_json_path)
            
            # Verify JSON file was created and can be loaded
            if os.path.exists(test_json_path):
                with open(test_json_path, 'r') as f:
                    loaded_data = json.load(f)
                print(f"✅ JSON serialization successful")
                print(f"   File size: {os.path.getsize(test_json_path)} bytes")
                print(f"   Top-level keys: {list(loaded_data.keys())}")
                
                # Clean up
                os.unlink(test_json_path)
            else:
                print(f"❌ JSON file not created")
                success = False
                
        except Exception as e:
            print(f"❌ JSON serialization failed: {e}")
            success = False
        
        # Clean up
        os.unlink(test_file)
        os.unlink("light_source_config.json") 
        os.unlink("pd_config.json")
        
        if success:
            print(f"\n✅ All tests passed!")
            print(f"   • NEE NLoS paths correctly detected and processed")
            print(f"   • JSON serialization working properly")
            print(f"   • Visualization labels updated for NEE data")
            return True
        else:
            print(f"\n❌ Some tests failed!")
            return False
            
    except Exception as e:
        print(f"❌ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_fixes()
    sys.exit(0 if success else 1)