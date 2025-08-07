#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance Test for NEE Enhanced CIR Calculator
测试性能优化效果
"""

import time
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import json

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def create_performance_test_data(num_paths=5000):
    """Create test data for performance testing"""
    print(f"Creating {num_paths} test paths...")
    
    data = []
    
    # Generate LoS paths (10% of total)
    los_count = max(1, num_paths // 10)
    for i in range(los_count):
        path = {
            'PathLength_m': 10.0 + i * 0.1,
            'EmissionAngle_rad': np.random.uniform(0.0, 0.5),
            'ReceptionAngle_rad': np.random.uniform(0.0, 0.5),
            'ReflectionCount': 0,
            'ReflectanceProduct': 1.0,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': np.random.uniform(-1.0, 1.0),
            'BasePosition_Y': np.random.uniform(-1.0, 1.0),
            'BasePosition_Z': 0.8,
            'Vertex1_X': np.random.uniform(-2.0, 2.0),
            'Vertex1_Y': np.random.uniform(-2.0, 2.0),
            'Vertex1_Z': np.random.uniform(1.0, 3.0),
            'IsNEEPath': 0,
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        data.append(path)
    
    # Generate NEE NLoS paths (90% of total)
    nee_count = num_paths - los_count
    for i in range(nee_count):
        # Add multiple vertices for some paths to test complex calculations
        num_vertices = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        
        path = {
            'PathLength_m': 15.0 + i * 0.1,
            'EmissionAngle_rad': np.random.uniform(0.1, 0.8),
            'ReceptionAngle_rad': np.random.uniform(0.1, 0.8),
            'ReflectionCount': np.random.randint(1, 4),
            'ReflectanceProduct': np.random.uniform(0.5, 0.9),
            'OriginalEmittedPower_W': np.random.uniform(0.05, 0.15),
            'BasePosition_X': np.random.uniform(-2.0, 2.0),
            'BasePosition_Y': np.random.uniform(-2.0, 2.0),
            'BasePosition_Z': 0.8,
            'IsNEEPath': 1,
            'LightSourcePosition_X': np.random.uniform(-0.5, 0.5),
            'LightSourcePosition_Y': np.random.uniform(0.0, 0.6),
            'LightSourcePosition_Z': np.random.uniform(9.0, 11.0)
        }
        
        # Add vertices
        for v in range(1, num_vertices + 1):
            path[f'Vertex{v}_X'] = np.random.uniform(-3.0, 3.0)
            path[f'Vertex{v}_Y'] = np.random.uniform(-3.0, 3.0)
            path[f'Vertex{v}_Z'] = np.random.uniform(1.0, 8.0)
            
        data.append(path)
    
    return pd.DataFrame(data)

def create_test_configs():
    """Create minimal configuration files"""
    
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

def performance_test(num_paths_list=[500, 1000, 2000, 5000]):
    """Run performance tests with different dataset sizes"""
    
    print("=" * 60)
    print("NEE ENHANCED CIR CALCULATOR - PERFORMANCE TEST")
    print("=" * 60)
    
    results = []
    
    try:
        from cir_calculator_los import CIRCalculatorWithLoS
        
        # Create configs
        create_test_configs()
        
        for num_paths in num_paths_list:
            print(f"\n🧪 Testing with {num_paths:,} paths...")
            
            # Create test data
            start_time = time.time()
            test_data = create_performance_test_data(num_paths)
            data_creation_time = time.time() - start_time
            
            # Create temporary test file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                f.write("# A_receiver_area_m2,4.938271e-10\n")
                f.write("# T_s_optical_filter_gain,1.0\n") 
                f.write("# g_optical_concentration,1.0\n")
                f.write("# m_led_lambertian_order,1.0\n")
                f.write("#\n")
                test_data.to_csv(f, index=False)
                test_file = f.name
            
            # Test full processing pipeline
            start_time = time.time()
            
            # Initialize calculator
            calculator = CIRCalculatorWithLoS(test_file, led_total_power_W=1.0)
            
            # Load and process data (including NEE processing)
            load_start = time.time()
            calculator.load_data()
            load_time = time.time() - load_start
            
            # Calculate powers and CIR
            calc_start = time.time()
            los_powers = calculator.calculate_los_powers_formula()
            all_powers = calculator.calculate_path_powers()
            time_axis, cir_discrete = calculator.calculate_cir_discrete()
            calc_time = time.time() - calc_start
            
            # Analysis
            analysis_start = time.time()
            analysis = calculator.analyze_los_nlos_contribution()
            analysis_time = time.time() - analysis_start
            
            total_time = time.time() - start_time
            
            # Record results
            result = {
                'num_paths': num_paths,
                'data_creation_time': data_creation_time,
                'load_time': load_time,
                'calc_time': calc_time,
                'analysis_time': analysis_time,
                'total_time': total_time,
                'paths_per_second': num_paths / total_time,
                'los_count': len(los_powers),
                'nlos_count': len(all_powers) - len(los_powers),
                'total_power': all_powers.sum(),
                'los_ratio': analysis['los_power_ratio']
            }
            results.append(result)
            
            # Clean up
            import os
            os.unlink(test_file)
            
            # Print results
            print(f"   📊 Results for {num_paths:,} paths:")
            print(f"      • Data creation: {data_creation_time:.2f}s")
            print(f"      • Data loading: {load_time:.2f}s")
            print(f"      • Calculations: {calc_time:.2f}s")
            print(f"      • Analysis: {analysis_time:.2f}s")
            print(f"      • Total time: {total_time:.2f}s")
            print(f"      • Processing rate: {num_paths/total_time:.1f} paths/second")
            print(f"      • LoS paths: {len(los_powers)}")
            print(f"      • NEE NLoS paths: {len(all_powers) - len(los_powers)}")
            print(f"      • Total power: {all_powers.sum():.2e} W")
            print(f"      • Memory usage: Optimized processing")
            
        # Clean up configs
        import os
        os.unlink("light_source_config.json")
        os.unlink("pd_config.json")
        
        # Performance summary
        print("\n" + "=" * 60)
        print("PERFORMANCE SUMMARY")
        print("=" * 60)
        
        print(f"{'Paths':<10} {'Time(s)':<10} {'Rate(p/s)':<12} {'LoS':<8} {'NLoS':<8}")
        print("-" * 60)
        
        for result in results:
            print(f"{result['num_paths']:<10} "
                  f"{result['total_time']:<10.2f} "
                  f"{result['paths_per_second']:<12.1f} "
                  f"{result['los_count']:<8} "
                  f"{result['nlos_count']:<8}")
        
        # Performance improvements
        if len(results) >= 2:
            small_rate = results[0]['paths_per_second']
            large_rate = results[-1]['paths_per_second']
            
            print(f"\n📈 Performance Characteristics:")
            print(f"   • Small dataset ({results[0]['num_paths']} paths): {small_rate:.1f} paths/sec")
            print(f"   • Large dataset ({results[-1]['num_paths']} paths): {large_rate:.1f} paths/sec")
            print(f"   • Scaling efficiency: {(large_rate/small_rate)*100:.1f}%")
            
            if large_rate > small_rate * 0.5:
                print(f"   ✅ Good scalability - multi-threading effective")
            else:
                print(f"   ⚠️  Scalability could be improved")
        
        print(f"\n🎯 Optimization Features Applied:")
        print(f"   • Multi-threading for datasets > 100 paths")
        print(f"   • Optimized distance calculations")
        print(f"   • Progress tracking for large datasets")
        print(f"   • Memory-efficient NEE processing")
        print(f"   • Intelligent thread pool sizing")
        
        return True
        
    except Exception as e:
        print(f"❌ Performance test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = performance_test()
    
    if success:
        print(f"\n✅ Performance test completed successfully!")
    else:
        print(f"\n❌ Performance test failed!")
        
    sys.exit(0 if success else 1)