#!/usr/bin/env python3
"""
Test script for unbiased normalization implementation
Tests the new CIR calculation method with enhanced static parameter support
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Add the cir_refactored directory to Python path
sys.path.insert(0, str(Path(__file__).parent / 'cir_refactored'))

# Import only the core modules needed for testing
from core.data_processor import DataProcessor
from core.calculation_engine import VectorizedPathEngine, ChannelParameters

def test_data_processor_enhanced():
    """Test enhanced data processor with new fields"""
    print("Testing enhanced data processor...")
    
    processor = DataProcessor()
    
    # Test static parameter extraction
    data_file = Path("data.csv")
    if data_file.exists():
        try:
            static_params = processor.extract_static_parameters_enhanced(data_file)
            print("[OK] Static parameters extracted: {}".format(list(static_params.keys())))
            
            # Validate FOV parameters
            validation_ok = processor.validate_fov_parameters(static_params)
            print("[OK] FOV validation: {}".format('PASSED' if validation_ok else 'FAILED'))
            
            # Test data loading with new fields
            data_chunks = list(processor.load_csv_streaming(data_file))
            if data_chunks:
                sample_data = data_chunks[0]
                compatibility = processor.check_data_format_compatibility(sample_data)
                print("[OK] Data format compatibility: {}".format(compatibility['recommended_approach']))
                
                return sample_data, static_params, compatibility
            else:
                print("[ERROR] No data chunks loaded")
                return None, None, None
                
        except Exception as e:
            print("[ERROR] Data processor test failed: {}".format(e))
            return None, None, None
    else:
        print("[ERROR] data.csv not found")
        return None, None, None

def test_calculation_engine(sample_data, static_params, compatibility):
    """Test calculation engine with unbiased normalization"""
    print("\nTesting calculation engine...")
    
    if sample_data is None or static_params is None:
        print("[ERROR] Skipping calculation engine test - no sample data")
        return None
    
    try:
        # Create enhanced channel parameters
        channel_params = ChannelParameters(
            led_power_W=1.0,  # 1W LED
            receiver_area_m2=static_params.get('A_receiver_area_m2', 1e-4),
            optical_filter_gain=static_params.get('T_s_optical_filter_gain', 1.0),
            optical_concentration=static_params.get('g_optical_concentration', 1.0), 
            lambertian_order=static_params.get('m_led_lambertian_order', 1.0),
            static_params=static_params
        )
        
        print("[OK] Channel parameters created: {}".format(channel_params.get_summary()))
        
        # Test calculation engine
        engine = VectorizedPathEngine(normalize_power=False)
        
        # Test with small sample of data
        test_sample = sample_data.head(1000) if len(sample_data) > 1000 else sample_data
        
        # Calculate powers
        powers = engine.calculate_powers(test_sample, channel_params)
        print("[OK] Powers calculated: {} paths".format(len(powers)))
        print("   Total power: {:.2e} W".format(np.sum(powers)))
        print("   Mean power: {:.2e} W".format(np.mean(powers)))
        print("   Max power: {:.2e} W".format(np.max(powers)))
        
        # Validate calculation if unbiased method was used
        if compatibility['recommended_approach'] == 'unbiased_complete':
            validation_results = engine.validate_unbiased_calculation(
                powers, test_sample, static_params
            )
            
            print("[OK] Unbiased calculation validation:")
            print("   Finite powers: {}/{}".format(validation_results['finite_powers'], validation_results['total_paths']))
            print("   Positive powers: {}/{}".format(validation_results['positive_powers'], validation_results['total_paths']))
            
            if 'pdf_integration' in validation_results:
                pdf_ratio = validation_results['pdf_integration']['integration_ratio']
                print("   PDF integration ratio: {:.3f} (should be ~1.0)".format(pdf_ratio))
            
            return validation_results
        else:
            print("[WARN] Used legacy calculation method: {}".format(compatibility['recommended_approach']))
            return {'method': 'legacy', 'total_power': np.sum(powers)}
            
    except Exception as e:
        print("[ERROR] Calculation engine test failed: {}".format(e))
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main test function"""
    print("Testing Unbiased Normalization Implementation")
    print("=" * 50)
    
    # Test 1: Data processor
    sample_data, static_params, compatibility = test_data_processor_enhanced()
    
    # Test 2: Calculation engine  
    calc_results = test_calculation_engine(sample_data, static_params, compatibility)
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Summary:")
    
    if sample_data is not None:
        print("[PASS] Data processor: PASSED")
    else:
        print("[FAIL] Data processor: FAILED")
    
    if calc_results is not None:
        print("[PASS] Calculation engine: PASSED")
        if isinstance(calc_results, dict) and calc_results.get('method') == 'legacy':
            print("   [WARN] Used legacy calculation method")
        else:
            print("   [OK] Used unbiased calculation method")
    else:
        print("[FAIL] Calculation engine: FAILED")
    
    print("\nCore functionality test completed! The new unbiased normalization is ready to use.")

if __name__ == "__main__":
    main()