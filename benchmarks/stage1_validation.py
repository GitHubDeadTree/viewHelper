#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 Vectorization Validation Benchmark
Validates the vectorized implementation meets Stage 1 success criteria:

Success Criteria:
- 10K paths processing time reduced from 10s to <1s (10x speedup minimum)
- Memory usage increase <20%
- Calculation accuracy error <1e-10
- Results identical to original algorithm

Author: AI Assistant
Date: 2025-01-06
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import sys
from pathlib import Path
import psutil
import tracemalloc

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from cir_core import CIRCalculator
from cir_calculator_extreme.core_vectorized import VectorizedCIRCalculator
from cir_calculator_extreme.performance_monitor import PerformanceMonitor

class Stage1ValidationBenchmark:
    """
    Comprehensive validation benchmark for Stage 1 vectorization optimization
    """
    
    def __init__(self, test_data_path: str = None):
        """
        Initialize Stage 1 validation benchmark
        
        Args:
            test_data_path: Path to test data file (optional)
        """
        self.test_data_path = test_data_path
        self.results = {}
        self.success_criteria = {
            "min_speedup": 10.0,           # 10x minimum speedup
            "max_memory_increase": 0.2,    # <20% memory increase
            "max_accuracy_error": 1e-10,   # <1e-10 accuracy error
            "min_processing_rate": 10000   # 10K paths/second minimum
        }
        
    def find_test_data(self) -> str:
        """Find available test data file"""
        if self.test_data_path and Path(self.test_data_path).exists():
            return self.test_data_path
            
        # Look for test data in common locations
        base_path = Path(__file__).parent.parent
        
        # Check for recent test data
        test_files = list(base_path.glob("CIRData_*.csv"))
        if test_files:
            # Use the most recent file
            latest_file = max(test_files, key=lambda x: x.stat().st_mtime)
            return str(latest_file)
        
        # Check in CIRResult directory
        result_dirs = list((base_path / "CIRResult").glob("*/"))
        for result_dir in result_dirs:
            csv_files = list(result_dir.glob("*.csv"))
            if csv_files:
                return str(csv_files[0])
        
        raise FileNotFoundError("No test data found. Please specify test_data_path or ensure CSV files exist.")
    
    def run_memory_comparison(self, original_calc: CIRCalculator, 
                            vectorized_calc: VectorizedCIRCalculator) -> Dict[str, Any]:
        """
        Compare memory usage between original and vectorized implementations
        
        Returns:
            Memory comparison results
        """
        print("\n🧠 Memory Usage Comparison:")
        print("=" * 40)
        
        def measure_memory_usage(calculator, operation_name):
            # Start memory tracking
            tracemalloc.start()
            process = psutil.Process()
            initial_memory = process.memory_info().rss
            
            # Execute operation
            start_time = time.time()
            powers = calculator.calculate_path_powers()
            execution_time = time.time() - start_time
            
            # Get memory statistics  
            current, peak = tracemalloc.get_traced_memory()
            final_memory = process.memory_info().rss
            tracemalloc.stop()
            
            return {
                "execution_time_sec": execution_time,
                "initial_memory_mb": initial_memory / (1024**2),
                "final_memory_mb": final_memory / (1024**2),
                "peak_memory_tracked_mb": peak / (1024**2),
                "memory_increase_mb": (final_memory - initial_memory) / (1024**2),
                "result_size": len(powers)
            }
        
        # Test original implementation
        original_mem = measure_memory_usage(original_calc, "original")
        print(f"Original: {original_mem['execution_time_sec']:.3f}s, "
              f"Memory: {original_mem['memory_increase_mb']:.1f} MB increase")
        
        # Test vectorized implementation
        vectorized_mem = measure_memory_usage(vectorized_calc, "vectorized")
        print(f"Vectorized: {vectorized_mem['execution_time_sec']:.3f}s, "
              f"Memory: {vectorized_mem['memory_increase_mb']:.1f} MB increase")
        
        # Calculate memory efficiency
        if original_mem['memory_increase_mb'] > 0:
            memory_ratio = vectorized_mem['memory_increase_mb'] / original_mem['memory_increase_mb']
            memory_increase_percent = (memory_ratio - 1.0) * 100
        else:
            memory_ratio = 1.0
            memory_increase_percent = 0.0
        
        print(f"Memory Efficiency: {memory_increase_percent:+.1f}% change")
        
        return {
            "original_memory": original_mem,
            "vectorized_memory": vectorized_mem,
            "memory_ratio": memory_ratio,
            "memory_increase_percent": memory_increase_percent,
            "memory_criterion_met": memory_increase_percent < (self.success_criteria["max_memory_increase"] * 100)
        }
    
    def run_accuracy_validation(self, original_calc: CIRCalculator, 
                              vectorized_calc: VectorizedCIRCalculator) -> Dict[str, Any]:
        """
        Validate calculation accuracy between original and vectorized implementations
        
        Returns:
            Accuracy validation results
        """
        print("\n🎯 Accuracy Validation:")
        print("=" * 40)
        
        # Calculate results with both implementations
        original_powers = original_calc.calculate_path_powers()
        vectorized_powers = vectorized_calc.calculate_path_powers()
        
        # Validate array shapes match
        if len(original_powers) != len(vectorized_powers):
            return {
                "error": f"Result array size mismatch: original={len(original_powers)}, vectorized={len(vectorized_powers)}"
            }
        
        if len(original_powers) == 0:
            return {
                "error": "No valid paths found for accuracy validation"
            }
        
        # Calculate accuracy metrics
        absolute_diff = np.abs(original_powers - vectorized_powers)
        max_absolute_error = np.max(absolute_diff)
        mean_absolute_error = np.mean(absolute_diff)
        
        # Relative error (avoid division by zero)
        original_nonzero = original_powers[original_powers != 0]
        vectorized_nonzero = vectorized_powers[original_powers != 0]
        
        if len(original_nonzero) > 0:
            relative_diff = np.abs((original_nonzero - vectorized_nonzero) / original_nonzero)
            max_relative_error = np.max(relative_diff)
            mean_relative_error = np.mean(relative_diff)
        else:
            max_relative_error = 0.0
            mean_relative_error = 0.0
        
        # Check accuracy criterion
        accuracy_criterion_met = max_absolute_error < self.success_criteria["max_accuracy_error"]
        
        print(f"Max Absolute Error: {max_absolute_error:.2e}")
        print(f"Max Relative Error: {max_relative_error:.2e}")
        print(f"Mean Absolute Error: {mean_absolute_error:.2e}")
        print(f"Accuracy Criterion: {'✅ PASS' if accuracy_criterion_met else '❌ FAIL'}")
        
        # Additional statistics
        correlation_coeff = np.corrcoef(original_powers, vectorized_powers)[0, 1] if len(original_powers) > 1 else 1.0
        
        return {
            "total_paths_compared": len(original_powers),
            "max_absolute_error": float(max_absolute_error),
            "mean_absolute_error": float(mean_absolute_error),
            "max_relative_error": float(max_relative_error),
            "mean_relative_error": float(mean_relative_error),
            "correlation_coefficient": float(correlation_coeff),
            "accuracy_criterion_met": accuracy_criterion_met,
            "results_identical": bool(np.allclose(original_powers, vectorized_powers, rtol=1e-10, atol=1e-12))
        }
    
    def run_performance_benchmark(self, original_calc: CIRCalculator,
                                vectorized_calc: VectorizedCIRCalculator) -> Dict[str, Any]:
        """
        Run comprehensive performance benchmark
        
        Returns:
            Performance benchmark results
        """
        print("\n🚀 Performance Benchmark:")
        print("=" * 40)
        
        # Data size for testing
        data_size = len(vectorized_calc.path_data) if vectorized_calc.path_data is not None else 0
        print(f"Testing with {data_size:,} paths")
        
        # Benchmark original implementation
        print("\nTesting original implementation...")
        start_time = time.time()
        original_powers = original_calc.calculate_path_powers()
        original_time = time.time() - start_time
        original_rate = data_size / original_time if original_time > 0 else 0
        
        print(f"Original: {original_time:.4f}s ({original_rate:.0f} paths/sec)")
        
        # Benchmark vectorized implementation (with warmup)
        print("\nTesting vectorized implementation (with warmup)...")
        
        # Warmup run
        _ = vectorized_calc.calculate_path_powers()
        
        # Actual benchmark
        start_time = time.time()
        vectorized_powers = vectorized_calc.calculate_path_powers()
        vectorized_time = time.time() - start_time
        vectorized_rate = data_size / vectorized_time if vectorized_time > 0 else 0
        
        print(f"Vectorized: {vectorized_time:.4f}s ({vectorized_rate:.0f} paths/sec)")
        
        # Calculate speedup
        speedup = original_time / vectorized_time if vectorized_time > 0 else 0
        speedup_criterion_met = speedup >= self.success_criteria["min_speedup"]
        rate_criterion_met = vectorized_rate >= self.success_criteria["min_processing_rate"]
        
        print(f"Speedup: {speedup:.2f}x ({'✅ PASS' if speedup_criterion_met else '❌ FAIL'})")
        print(f"Processing Rate: {vectorized_rate:.0f} paths/sec ({'✅ PASS' if rate_criterion_met else '❌ FAIL'})")
        
        # Get detailed performance metrics from vectorized calculator
        performance_summary = vectorized_calc.get_performance_summary()
        
        return {
            "data_size": data_size,
            "original_time_sec": original_time,
            "vectorized_time_sec": vectorized_time,
            "original_rate_paths_per_sec": original_rate,
            "vectorized_rate_paths_per_sec": vectorized_rate,
            "speedup_factor": speedup,
            "speedup_criterion_met": speedup_criterion_met,
            "rate_criterion_met": rate_criterion_met,
            "vectorized_performance_details": performance_summary
        }
    
    def run_comprehensive_validation(self) -> Dict[str, Any]:
        """
        Run comprehensive Stage 1 validation benchmark
        
        Returns:
            Complete validation results
        """
        print("🧪 Stage 1 Vectorization Validation Benchmark")
        print("=" * 60)
        print("Testing vectorized implementation against success criteria:")
        print(f"• Minimum speedup: {self.success_criteria['min_speedup']}x")
        print(f"• Maximum memory increase: {self.success_criteria['max_memory_increase']*100}%")
        print(f"• Maximum accuracy error: {self.success_criteria['max_accuracy_error']:.0e}")
        print(f"• Minimum processing rate: {self.success_criteria['min_processing_rate']:,} paths/sec")
        
        try:
            # Find test data
            test_data_file = self.find_test_data()
            print(f"\nUsing test data: {Path(test_data_file).name}")
            
            # Initialize calculators
            print("\nInitializing calculators...")
            original_calc = CIRCalculator(test_data_file, led_total_power_W=1.0)
            vectorized_calc = VectorizedCIRCalculator(test_data_file, led_total_power_W=1.0, 
                                                    optimization_level='maximum')
            
            # Load data for both calculators
            print("Loading data...")
            original_calc.load_data()
            vectorized_calc.load_data()
            
            # Run validation tests
            results = {
                "test_file": test_data_file,
                "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "success_criteria": self.success_criteria.copy(),
            }
            
            # 1. Performance benchmark
            results["performance"] = self.run_performance_benchmark(original_calc, vectorized_calc)
            
            # 2. Memory comparison
            results["memory"] = self.run_memory_comparison(original_calc, vectorized_calc)
            
            # 3. Accuracy validation
            results["accuracy"] = self.run_accuracy_validation(original_calc, vectorized_calc)
            
            # Overall success evaluation
            success_checks = {
                "speedup": results["performance"]["speedup_criterion_met"],
                "processing_rate": results["performance"]["rate_criterion_met"],
                "memory_efficiency": results["memory"]["memory_criterion_met"],
                "accuracy": results["accuracy"]["accuracy_criterion_met"]
            }
            
            overall_success = all(success_checks.values())
            passed_criteria = sum(success_checks.values())
            total_criteria = len(success_checks)
            
            results["validation_summary"] = {
                "overall_success": overall_success,
                "passed_criteria": passed_criteria,
                "total_criteria": total_criteria,
                "success_rate": passed_criteria / total_criteria,
                "individual_results": success_checks
            }
            
            # Print summary
            print("\n" + "=" * 60)
            print("STAGE 1 VALIDATION SUMMARY")
            print("=" * 60)
            print(f"Overall Success: {'✅ PASS' if overall_success else '❌ FAIL'}")
            print(f"Criteria Passed: {passed_criteria}/{total_criteria} ({passed_criteria/total_criteria*100:.0f}%)")
            print("\nDetailed Results:")
            for criterion, passed in success_checks.items():
                status = "✅ PASS" if passed else "❌ FAIL"
                print(f"  {criterion.replace('_', ' ').title()}: {status}")
                
            if overall_success:
                print(f"\n🎉 Stage 1 vectorization successfully meets all criteria!")
                print(f"Ready to proceed to Stage 2: Memory Optimization")
            else:
                print(f"\n⚠️ Stage 1 vectorization needs improvements before proceeding")
                print(f"Focus on failed criteria for optimization")
            
            return results
            
        except Exception as e:
            error_result = {
                "error": str(e),
                "error_type": type(e).__name__,
                "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "success": False
            }
            print(f"\n❌ Validation benchmark failed: {e}")
            print(f"Error type: {type(e).__name__}")
            return error_result
    
    def save_results(self, results: Dict[str, Any], output_file: str):
        """Save validation results to JSON file"""
        import json
        
        # Convert numpy types for JSON serialization
        def convert_for_json(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_for_json(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        json_results = convert_for_json(results)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, indent=2, ensure_ascii=False)
        
        print(f"\nValidation results saved to: {output_file}")

if __name__ == "__main__":
    # Run Stage 1 validation benchmark
    benchmark = Stage1ValidationBenchmark()
    results = benchmark.run_comprehensive_validation()
    
    # Save results
    output_file = f"stage1_validation_results_{int(time.time())}.json"
    benchmark.save_results(results, output_file)