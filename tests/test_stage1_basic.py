#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic Stage 1 Test
Simple test of vectorized implementation without emojis
"""

import sys
from pathlib import Path
import time
import numpy as np

# Add modules to path
sys.path.append(str(Path(__file__).parent))

from cir_core import CIRCalculator
from cir_calculator_extreme.core_vectorized import VectorizedCIRCalculator

def find_test_data():
    """Find test data file"""
    base_path = Path(__file__).parent
    
    # Look for CSV files
    csv_files = list(base_path.glob("CIRData_*.csv"))
    if csv_files:
        return str(csv_files[0])
    
    raise FileNotFoundError("No test data found")

def run_basic_test():
    """Run basic vectorization test"""
    print("Stage 1 Vectorization Basic Test")
    print("=" * 40)
    
    try:
        # Find test data
        test_file = find_test_data()
        print(f"Using test data: {Path(test_file).name}")
        
        # Test original calculator
        print("\nTesting original calculator...")
        original_calc = CIRCalculator(test_file, led_total_power_W=1.0)
        original_calc.load_data()
        
        start_time = time.time()
        original_powers = original_calc.calculate_path_powers()
        original_time = time.time() - start_time
        
        data_size = len(original_calc.path_data) if original_calc.path_data is not None else 0
        original_rate = data_size / original_time if original_time > 0 else 0
        
        print(f"Original: {data_size:,} paths in {original_time:.4f}s ({original_rate:.0f} paths/sec)")
        print(f"Original total power: {original_powers.sum():.2e} W")
        
        # Test vectorized calculator
        print("\nTesting vectorized calculator...")
        vectorized_calc = VectorizedCIRCalculator(test_file, led_total_power_W=1.0, 
                                                optimization_level='maximum')
        vectorized_calc.load_data()
        
        # Warmup
        _ = vectorized_calc.calculate_path_powers()
        
        # Benchmark
        start_time = time.time()
        vectorized_powers = vectorized_calc.calculate_path_powers()
        vectorized_time = time.time() - start_time
        
        vectorized_rate = data_size / vectorized_time if vectorized_time > 0 else 0
        speedup = original_time / vectorized_time if vectorized_time > 0 else 0
        
        print(f"Vectorized: {data_size:,} paths in {vectorized_time:.4f}s ({vectorized_rate:.0f} paths/sec)")
        print(f"Vectorized total power: {vectorized_powers.sum():.2e} W")
        print(f"Speedup: {speedup:.2f}x")
        
        # Accuracy check
        if len(original_powers) == len(vectorized_powers) and len(original_powers) > 0:
            max_error = np.max(np.abs(original_powers - vectorized_powers))
            print(f"Max error: {max_error:.2e}")
            print(f"Results match: {'Yes' if max_error < 1e-10 else 'No'}")
        
        # Success check
        print("\nStage 1 Success Criteria:")
        print(f"- Speedup >= 10x: {'PASS' if speedup >= 10 else 'FAIL'} ({speedup:.1f}x)")
        print(f"- Accuracy < 1e-10: {'PASS' if max_error < 1e-10 else 'FAIL'} ({max_error:.2e})")
        print(f"- Rate >= 10k paths/sec: {'PASS' if vectorized_rate >= 10000 else 'FAIL'} ({vectorized_rate:.0f})")
        
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_basic_test()
    sys.exit(0 if success else 1)