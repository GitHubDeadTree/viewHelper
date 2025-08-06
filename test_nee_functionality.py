#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NEE Functionality Test Script
Test script to verify all NEE enhancement features work correctly
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def create_test_nee_data():
    """Create test NEE data with realistic VLC parameters"""
    print("Creating test NEE data...")
    
    # Test data parameters
    n_los_paths = 10
    n_nee_nlos_paths = 50
    n_non_nee_nlos_paths = 30
    
    all_data = []
    
    # Generate LoS paths (ReflectionCount = 0)
    for i in range(n_los_paths):
        path = {
            'PathLength_m': np.random.uniform(8.0, 12.0),
            'EmissionAngle_rad': np.random.uniform(0, np.pi/6),  # 0-30 degrees
            'ReceptionAngle_rad': np.random.uniform(0, np.pi/6),
            'ReflectionCount': 0,
            'ReflectanceProduct': 1.0,  # LoS paths
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': np.random.uniform(-1, 1),
            'Vertex1_Y': np.random.uniform(-1, 1),
            'Vertex1_Z': np.random.uniform(2, 3),
            'IsNEEPath': 0,  # LoS not considered NEE
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        all_data.append(path)
    
    # Generate NEE NLoS paths (ReflectionCount > 0, IsNEEPath = 1)
    for i in range(n_nee_nlos_paths):
        reflection_count = np.random.randint(1, 4)
        path = {
            'PathLength_m': np.random.uniform(15.0, 25.0),  # Longer paths
            'EmissionAngle_rad': np.random.uniform(0, np.pi/3),
            'ReceptionAngle_rad': np.random.uniform(0, np.pi/3),
            'ReflectionCount': reflection_count,
            'ReflectanceProduct': (0.8 ** reflection_count),  # Decreasing with reflections
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': np.random.uniform(-2, 2),
            'Vertex1_Y': np.random.uniform(-2, 2),
            'Vertex1_Z': np.random.uniform(1, 2),
            'Vertex2_X': np.random.uniform(-2, 2),
            'Vertex2_Y': np.random.uniform(-2, 2),
            'Vertex2_Z': np.random.uniform(3, 5),
            'IsNEEPath': 1,  # NEE path
            'LightSourcePosition_X': 0.0,
            'LightSourcePosition_Y': 0.3,
            'LightSourcePosition_Z': 10.0
        }
        all_data.append(path)
    
    # Generate non-NEE NLoS paths (ReflectionCount > 0, IsNEEPath = 0)
    for i in range(n_non_nee_nlos_paths):
        reflection_count = np.random.randint(1, 4)
        path = {
            'PathLength_m': np.random.uniform(20.0, 30.0),
            'EmissionAngle_rad': np.random.uniform(0, np.pi/2),
            'ReceptionAngle_rad': np.random.uniform(0, np.pi/2),
            'ReflectionCount': reflection_count,
            'ReflectanceProduct': (0.8 ** reflection_count),
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            'Vertex1_X': np.random.uniform(-3, 3),
            'Vertex1_Y': np.random.uniform(-3, 3),
            'Vertex1_Z': np.random.uniform(1, 2),
            'IsNEEPath': 0,  # Non-NEE path
            # No light source position for non-NEE paths
        }
        all_data.append(path)
    
    # Create DataFrame
    df = pd.DataFrame(all_data)
    
    print(f"   Created {len(df)} test paths:")
    print(f"   - LoS paths: {n_los_paths}")
    print(f"   - NEE NLoS paths: {n_nee_nlos_paths}")
    print(f"   - Non-NEE NLoS paths: {n_non_nee_nlos_paths}")
    
    return df

def test_nee_calculator_functionality():
    """Test all NEE functionality"""
    print("\n" + "="*60)
    print("NEE FUNCTIONALITY TEST")
    print("="*60)
    
    # Import the calculator
    from cir_calculator_los import CIRCalculatorWithLoS
    
    # Create test data
    test_data = create_test_nee_data()
    
    # Create temporary test file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        # Add header comments with parameters
        f.write("# A_receiver_area_m2,4.938271e-10\n")
        f.write("# T_s_optical_filter_gain,1.0\n")
        f.write("# g_optical_concentration,1.0\n")
        f.write("# m_led_lambertian_order,1.0\n")
        f.write("#\n")
        
        # Write data
        test_data.to_csv(f, index=False)
        test_file_path = f.name
    
    try:
        print(f"\n📁 Test file created: {test_file_path}")
        
        # Test 1: Basic initialization and data loading
        print("\n🔬 Test 1: NEE Data Loading and Processing")
        calculator = CIRCalculatorWithLoS(test_file_path, led_total_power_W=1.0)
        calculator.load_data()
        
        # Verify NEE detection
        assert calculator.has_nee_paths, "NEE paths should be detected"
        assert calculator.path_length_recalculated, "Path lengths should be recalculated"
        print("   PASS NEE data detection and processing: PASSED")
        
        # Test 2: Path separation and NEE filtering
        print("\n🔬 Test 2: NEE Path Filtering")
        los_count = len(calculator.los_paths)
        nee_nlos_count = len(calculator.nlos_paths)
        
        # Should have LoS paths
        assert los_count > 0, "Should have LoS paths"
        
        # Should have NEE NLoS paths (filtered from original NLoS)
        assert nee_nlos_count > 0, "Should have NEE NLoS paths"
        
        # Verify filtering: all NLoS paths should be NEE paths (IsNEEPath = 1)
        if len(calculator.nlos_paths) > 0:
            nee_values = calculator.nlos_paths['IsNEEPath'].unique()
            assert len(nee_values) == 1 and nee_values[0] == 1, "All NLoS paths should be NEE paths"
        
        print(f"   PASS Path filtering: {los_count} LoS, {nee_nlos_count} NEE NLoS")
        
        # Test 3: Power calculations
        print("\n🔬 Test 3: Mixed-Mode Power Calculations")
        los_powers = calculator.calculate_los_powers_formula()
        all_powers = calculator.calculate_path_powers()
        
        assert len(los_powers) > 0, "Should calculate LoS powers"
        assert len(all_powers) > 0, "Should calculate combined powers"
        assert all_powers.sum() > 0, "Total power should be positive"
        
        print(f"   PASS Power calculations: LoS={len(los_powers)}, Total={len(all_powers)}")
        
        # Test 4: CIR calculation
        print("\n🔬 Test 4: CIR Calculation with NEE Data")
        time_axis, cir_discrete = calculator.calculate_cir_discrete(time_resolution=1e-9)
        
        assert len(time_axis) > 0, "Should generate time axis"
        assert len(cir_discrete) > 0, "Should generate CIR data"
        assert cir_discrete.sum() > 0, "CIR should have positive total power"
        
        print(f"   PASS CIR calculation: {len(cir_discrete)} time bins, {cir_discrete.sum():.2e} W total")
        
        # Test 5: Analysis and evaluation
        print("\n🔬 Test 5: NEE Analysis and Evaluation")
        analysis = calculator.analyze_los_nlos_contribution()
        evaluation = calculator.comprehensive_cir_evaluation()
        
        assert analysis['los_paths_count'] > 0, "Should analyze LoS contribution"
        assert analysis['nlos_paths_count'] > 0, "Should analyze NEE NLoS contribution"
        assert 'quality_score' in evaluation, "Should provide quality score"
        
        print(f"   PASS Analysis: LoS={analysis['los_paths_count']}, NEE NLoS={analysis['nlos_paths_count']}")
        print(f"   PASS Quality score: {evaluation['quality_score']}/100")
        
        # Test 6: Visualization (without display)
        print("\n🔬 Test 6: NEE-Enhanced Visualization")
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        
        # Create temporary output directory
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Test main CIR plots
            plot_file = temp_path / "test_cir_plots.png"
            calculator.plot_cir_results(save_path=str(plot_file))
            assert plot_file.exists(), "Should generate CIR plots"
            
            # Test LoS vs NEE NLoS comparison
            comp_file = temp_path / "test_comparison.png"
            calculator.plot_los_nlos_comparison(save_path=str(comp_file))
            assert comp_file.exists(), "Should generate comparison plots"
            
            # Test evaluation plots
            eval_file = temp_path / "test_evaluation.png"
            calculator.plot_evaluation_results(evaluation, save_path=str(eval_file))
            assert eval_file.exists(), "Should generate evaluation plots"
        
        print("   PASS NEE-enhanced visualization: PASSED")
        
        # Test 7: Data export
        print("\n🔬 Test 7: NEE Data Export")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Export CIR data
            cir_file = temp_path / "test_cir.csv"
            calculator.save_cir_data(str(cir_file))
            assert cir_file.exists(), "Should export CIR data"
            
            # Export evaluation results
            eval_json = temp_path / "test_evaluation.json"
            calculator.save_evaluation_results(evaluation, str(eval_json))
            assert eval_json.exists(), "Should export evaluation results"
        
        print("   PASS Data export: PASSED")
        
        print("\n" + "="*60)
        print("🎉 ALL NEE FUNCTIONALITY TESTS PASSED!")
        print("="*60)
        
        # Print NEE feature summary
        print("\n📊 NEE Feature Summary:")
        print(f"   • NEE Detection: {'PASS Active' if calculator.has_nee_paths else 'FAIL Inactive'}")
        print(f"   • Path Recalculation: {'PASS Applied' if calculator.path_length_recalculated else 'FAIL Not applied'}")
        print(f"   • LoS Paths: {analysis['los_paths_count']}")
        print(f"   • NEE NLoS Paths: {analysis['nlos_paths_count']}")
        print(f"   • Power Distribution: LoS {analysis['los_power_ratio']*100:.1f}%, NEE NLoS {analysis['nlos_power_ratio']*100:.1f}%")
        print(f"   • Quality Score: {evaluation['quality_score']}/100")
        
        return True
        
    except Exception as e:
        print(f"\nFAIL TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Clean up test file
        try:
            os.unlink(test_file_path)
        except:
            pass

def test_legacy_compatibility():
    """Test backward compatibility with non-NEE data"""
    print("\n" + "="*60)
    print("LEGACY COMPATIBILITY TEST")
    print("="*60)
    
    from cir_calculator_los import CIRCalculatorWithLoS
    
    # Create legacy test data (without NEE fields)
    print("🔧 Creating legacy test data...")
    legacy_data = []
    
    # Generate traditional VLC path data
    for i in range(20):
        reflection_count = np.random.randint(0, 3)
        path = {
            'PathLength_m': np.random.uniform(10.0, 20.0),
            'EmissionAngle_rad': np.random.uniform(0, np.pi/4),
            'ReceptionAngle_rad': np.random.uniform(0, np.pi/4),
            'ReflectionCount': reflection_count,
            'ReflectanceProduct': (0.8 ** reflection_count) if reflection_count > 0 else 1.0,
            'OriginalEmittedPower_W': 0.1,
            'BasePosition_X': 0.0,
            'BasePosition_Y': 0.0,
            'BasePosition_Z': 0.8,
            # Note: No NEE-specific fields
        }
        legacy_data.append(path)
    
    legacy_df = pd.DataFrame(legacy_data)
    
    # Create temporary legacy file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("# A_receiver_area_m2,4.938271e-10\n")
        f.write("# T_s_optical_filter_gain,1.0\n")
        f.write("# g_optical_concentration,1.0\n")
        f.write("# m_led_lambertian_order,1.0\n")
        f.write("#\n")
        legacy_df.to_csv(f, index=False)
        legacy_file_path = f.name
    
    try:
        print(f"📁 Legacy test file created: {legacy_file_path}")
        
        # Test legacy data processing
        calculator = CIRCalculatorWithLoS(legacy_file_path, led_total_power_W=1.0)
        calculator.load_data()
        
        # Should not detect NEE features
        assert not calculator.has_nee_paths, "Should not detect NEE in legacy data"
        assert not calculator.path_length_recalculated, "Should not recalculate paths for legacy data"
        
        # Should still work normally
        los_count = len(calculator.los_paths) if calculator.los_paths is not None else 0
        nlos_count = len(calculator.nlos_paths) if calculator.nlos_paths is not None else 0
        
        print(f"   PASS Legacy processing: {los_count + nlos_count} total paths processed")
        
        # Should calculate CIR normally
        time_axis, cir_discrete = calculator.calculate_cir_discrete()
        assert len(cir_discrete) > 0, "Should generate CIR for legacy data"
        
        print("   PASS Legacy CIR calculation: PASSED")
        
        print("\n🎉 LEGACY COMPATIBILITY TEST PASSED!")
        return True
        
    except Exception as e:
        print(f"\nFAIL LEGACY TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Clean up
        try:
            os.unlink(legacy_file_path)
        except:
            pass

def main():
    """Run all tests"""
    print("Starting NEE Functionality Verification")
    print("=" * 60)
    
    # Test NEE functionality
    nee_test_passed = test_nee_calculator_functionality()
    
    # Test legacy compatibility
    legacy_test_passed = test_legacy_compatibility()
    
    # Overall result
    print("\n" + "="*60)
    print("OVERALL TEST RESULTS")
    print("="*60)
    
    print(f"NEE Functionality Test: {'PASS PASSED' if nee_test_passed else 'FAIL FAILED'}")
    print(f"Legacy Compatibility Test: {'PASS PASSED' if legacy_test_passed else 'FAIL FAILED'}")
    
    if nee_test_passed and legacy_test_passed:
        print("\n🎉 ALL TESTS PASSED - NEE ENHANCEMENT IS READY FOR USE!")
        return True
    else:
        print("\nFAIL SOME TESTS FAILED - PLEASE CHECK THE IMPLEMENTATION")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)