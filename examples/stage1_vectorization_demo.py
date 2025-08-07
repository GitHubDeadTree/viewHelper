#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 Vectorization Demo
Demonstrates the performance improvements from vectorized CIR calculation

This example shows:
1. Basic usage of VectorizedCIRCalculator
2. Performance comparison with original implementation  
3. Accuracy validation
4. Performance monitoring integration

Author: AI Assistant
Date: 2025-01-06
"""

import sys
from pathlib import Path
import time

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from cir_core import CIRCalculator
from cir_calculator_extreme.core_vectorized import VectorizedCIRCalculator
from cir_calculator_extreme.performance_monitor import PerformanceMonitor

def find_demo_data():
    """Find demo data file"""
    base_path = Path(__file__).parent.parent
    
    # Look for any CSV file in the main directory
    csv_files = list(base_path.glob("CIRData_*.csv"))
    if csv_files:
        return str(csv_files[0])
    
    # Look in CIRResult directories
    for result_dir in (base_path / "CIRResult").glob("*/"):
        csv_files = list(result_dir.glob("*.csv"))
        if csv_files:
            return str(csv_files[0])
    
    raise FileNotFoundError("No demo data found. Please run CIR calculation first to generate test data.")

def run_basic_demo():
    """Run basic vectorization demo"""
    print("🚀 Stage 1 Vectorization Demo")
    print("=" * 50)
    
    try:
        # Find demo data
        demo_file = find_demo_data()
        print(f"Using demo data: {Path(demo_file).name}")
        
        # Initialize performance monitor
        with PerformanceMonitor() as monitor:
            
            # 1. Original Calculator
            print("\n1️⃣ Testing Original Calculator:")
            print("-" * 30)
            
            original_calc = CIRCalculator(demo_file, led_total_power_W=1.0)
            original_calc.load_data()
            
            start_time = time.time()
            original_powers = original_calc.calculate_path_powers()
            original_time = time.time() - start_time
            
            data_size = len(original_calc.path_data) if original_calc.path_data is not None else 0
            original_rate = data_size / original_time if original_time > 0 else 0
            
            print(f"✅ Original calculation complete:")
            print(f"   • Paths processed: {data_size:,}")
            print(f"   • Time taken: {original_time:.4f} seconds")
            print(f"   • Processing rate: {original_rate:.0f} paths/second")
            print(f"   • Total power: {original_powers.sum():.2e} W")
            
            # Record performance
            monitor.record_operation("original_calculation", original_time, data_size)
            
            # 2. Vectorized Calculator
            print("\n2️⃣ Testing Vectorized Calculator:")
            print("-" * 35)
            
            vectorized_calc = VectorizedCIRCalculator(demo_file, led_total_power_W=1.0, 
                                                    optimization_level='maximum')
            vectorized_calc.load_data()
            
            # Warmup run
            _ = vectorized_calc.calculate_path_powers()
            
            # Actual benchmark
            start_time = time.time()
            vectorized_powers = vectorized_calc.calculate_path_powers()
            vectorized_time = time.time() - start_time
            
            vectorized_rate = data_size / vectorized_time if vectorized_time > 0 else 0
            speedup = original_time / vectorized_time if vectorized_time > 0 else 0
            
            print(f"✅ Vectorized calculation complete:")
            print(f"   • Paths processed: {data_size:,}")
            print(f"   • Time taken: {vectorized_time:.4f} seconds")
            print(f"   • Processing rate: {vectorized_rate:.0f} paths/second")
            print(f"   • Total power: {vectorized_powers.sum():.2e} W")
            print(f"   • Speedup: {speedup:.2f}x faster")
            
            # Record performance
            monitor.record_operation("vectorized_calculation", vectorized_time, data_size)
            
            # 3. Accuracy Validation
            print("\n3️⃣ Accuracy Validation:")
            print("-" * 25)
            
            if len(original_powers) == len(vectorized_powers) and len(original_powers) > 0:
                import numpy as np
                
                # Calculate accuracy metrics
                abs_diff = np.abs(original_powers - vectorized_powers)
                max_error = np.max(abs_diff)
                mean_error = np.mean(abs_diff)
                
                # Relative error
                nonzero_mask = original_powers != 0
                if np.any(nonzero_mask):
                    rel_error = np.max(np.abs((original_powers[nonzero_mask] - vectorized_powers[nonzero_mask]) / original_powers[nonzero_mask]))
                else:
                    rel_error = 0.0
                
                print(f"✅ Accuracy analysis:")
                print(f"   • Max absolute error: {max_error:.2e}")
                print(f"   • Mean absolute error: {mean_error:.2e}")
                print(f"   • Max relative error: {rel_error:.2e}")
                print(f"   • Results match: {'Yes' if max_error < 1e-10 else 'No'}")
                
                # Correlation
                correlation = np.corrcoef(original_powers, vectorized_powers)[0, 1]
                print(f"   • Correlation: {correlation:.6f}")
                
            else:
                print("❌ Cannot validate accuracy - result size mismatch")
            
            # 4. Performance Summary
            print("\n4️⃣ Performance Summary:")
            print("-" * 25)
            
            # Get detailed performance summary from vectorized calculator
            perf_summary = vectorized_calc.get_performance_summary()
            
            print(f"✅ Vectorization benefits:")
            print(f"   • Overall speedup: {speedup:.2f}x")
            print(f"   • Time savings: {original_time - vectorized_time:.4f} seconds")
            print(f"   • Efficiency gain: {(speedup - 1) * 100:.1f}%")
            
            if speedup >= 10:
                print(f"   • 🎉 Stage 1 target achieved (≥10x speedup)")
            else:
                print(f"   • ⚠️ Stage 1 target not yet achieved (<10x speedup)")
            
            # Show detailed timing breakdown if available
            if 'timing_breakdown' in perf_summary:
                print(f"\n   Detailed timing breakdown:")
                for operation, time_taken in perf_summary['timing_breakdown'].items():
                    rate = perf_summary.get('performance_metrics', {}).get(f"{operation}_rate_paths_per_sec", 0)
                    print(f"     • {operation}: {time_taken:.4f}s ({rate:.0f} paths/sec)")
            
            # 5. Performance Monitor Report
            print("\n5️⃣ Performance Monitor Report:")
            print("-" * 32)
            
            # Generate and display performance report
            report = monitor.generate_performance_report()
            
            print(f"✅ Monitoring summary:")
            print(f"   • Operations recorded: {report['monitoring_summary']['total_operations_recorded']}")
            print(f"   • Monitoring duration: {report['monitoring_summary']['monitoring_duration_sec']:.2f}s")
            
            # Show operation performance
            if 'operations' in report['operation_performance']:
                for op_name, stats in report['operation_performance']['operations'].items():
                    print(f"   • {op_name}:")
                    print(f"     - Average rate: {stats['avg_rate']:.0f} paths/sec")
                    print(f"     - Best rate: {stats['best_rate']:.0f} paths/sec")
            
            # Show optimization suggestions
            if report.get('optimization_suggestions'):
                print(f"\n   Optimization suggestions:")
                for suggestion in report['optimization_suggestions']:
                    print(f"     • {suggestion['suggestion']}")
            
            print(f"\n🏁 Demo Complete!")
            print(f"Vectorized implementation shows {speedup:.1f}x performance improvement")
            
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_basic_demo()