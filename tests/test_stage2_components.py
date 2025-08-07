#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2 Component Testing
Direct testing of Stage 2 memory optimization components
"""

import numpy as np
import pandas as pd
import time
from cir_calculator_extreme.memory_manager import DataTypeOptimizer, MemoryMonitor

def test_memory_optimization():
    """Test memory optimization effectiveness"""
    print("Testing Stage 2 Memory Optimization Components")
    print("=" * 50)
    
    # Create test dataset
    n_paths = 100000
    test_data = {
        'PathIndex': np.arange(n_paths, dtype=np.int64),
        'PixelX': np.random.randint(0, 1920, n_paths, dtype=np.int64),
        'PixelY': np.random.randint(0, 1080, n_paths, dtype=np.int64),
        'PathLength_m': np.random.uniform(1.0, 50.0, n_paths).astype(np.float64),
        'EmissionAngle_rad': np.random.uniform(0, np.pi/2, n_paths).astype(np.float64),
        'ReceptionAngle_rad': np.random.uniform(0, np.pi/2, n_paths).astype(np.float64),
        'ReflectanceProduct': np.random.uniform(0.1, 1.0, n_paths).astype(np.float64),
        'ReflectionCount': np.random.randint(0, 10, n_paths, dtype=np.int64),
        'IsNEEPath': np.random.choice([0, 1], n_paths).astype(np.int64),
        'OriginalEmittedPower_W': np.random.uniform(0.001, 0.01, n_paths).astype(np.float64)
    }
    
    original_df = pd.DataFrame(test_data)
    print(f"Test dataset: {len(original_df):,} paths")
    
    # Test data type optimization
    optimizer = DataTypeOptimizer()
    start_time = time.time()
    optimized_df, opt_stats = optimizer.optimize_dataframe(original_df, aggressive=True)
    optimization_time = time.time() - start_time
    
    print(f"\nMemory Optimization Results:")
    print(f"Original memory: {opt_stats['original_memory_mb']:.1f} MB")
    print(f"Optimized memory: {opt_stats['optimized_memory_mb']:.1f} MB")
    print(f"Memory saved: {opt_stats['memory_saved_mb']:.1f} MB")
    print(f"Reduction: {opt_stats['memory_reduction_percent']:.1f}%")
    print(f"Optimization time: {optimization_time*1000:.1f} ms")
    print(f"Columns optimized: {opt_stats['columns_optimized']}")
    
    # Test memory monitoring
    monitor = MemoryMonitor()
    memory_stats = monitor.get_memory_stats()
    
    print(f"\nMemory Monitoring:")
    print(f"System total memory: {memory_stats.total_memory_gb:.1f} GB")
    print(f"Available memory: {memory_stats.available_memory_gb:.1f} GB")
    print(f"Process memory: {memory_stats.process_memory_mb:.1f} MB")
    print(f"Memory usage: {memory_stats.memory_usage_percent*100:.1f}%")
    
    # Check memory pressure
    pressure = monitor.check_memory_pressure()
    print(f"Memory pressure status: {pressure['status']}")
    
    # Stage 2 success criteria
    print(f"\nStage 2 Success Criteria Check:")
    memory_reduction_ok = opt_stats['memory_reduction_percent'] >= 30.0
    optimization_speed_ok = optimization_time < 1.0  # Should be fast
    memory_monitoring_ok = memory_stats.process_memory_mb > 0
    
    print(f"Memory reduction >=30%: {'PASS' if memory_reduction_ok else 'FAIL'} ({opt_stats['memory_reduction_percent']:.1f}%)")
    print(f"Fast optimization: {'PASS' if optimization_speed_ok else 'FAIL'} ({optimization_time*1000:.1f}ms)")
    print(f"Memory monitoring: {'PASS' if memory_monitoring_ok else 'FAIL'}")
    
    overall_success = memory_reduction_ok and optimization_speed_ok and memory_monitoring_ok
    
    print(f"\nOverall Stage 2 Component Test: {'PASS' if overall_success else 'FAIL'}")
    
    return overall_success, opt_stats

def test_data_integrity():
    """Test that optimization preserves data integrity"""
    print(f"\nTesting Data Integrity:")
    print("-" * 25)
    
    # Create test data with known values
    n_test = 1000
    test_data = {
        'integers': np.arange(n_test, dtype=np.int64),
        'floats': np.linspace(0.0, 100.0, n_test).astype(np.float64),
        'small_ints': np.random.randint(0, 255, n_test, dtype=np.int64),
        'booleans': np.random.choice([0, 1], n_test).astype(np.int64)
    }
    
    original = pd.DataFrame(test_data)
    
    # Optimize
    optimizer = DataTypeOptimizer()
    optimized, _ = optimizer.optimize_dataframe(original, aggressive=True)
    
    # Check integrity
    integrity_tests = {
        'integers': np.array_equal(original['integers'].values, optimized['integers'].values),
        'floats': np.allclose(original['floats'].values, optimized['floats'].values, rtol=1e-6),
        'small_ints': np.array_equal(original['small_ints'].values, optimized['small_ints'].values),
        'booleans': np.array_equal(original['booleans'].values, optimized['booleans'].values)
    }
    
    print(f"Data integrity results:")
    all_passed = True
    for test_name, passed in integrity_tests.items():
        print(f"  {test_name}: {'PASS' if passed else 'FAIL'}")
        all_passed = all_passed and passed
    
    print(f"Overall data integrity: {'PASS' if all_passed else 'FAIL'}")
    return all_passed

def test_memory_efficiency_scaling():
    """Test memory efficiency at different scales"""
    print(f"\nTesting Memory Efficiency Scaling:")
    print("-" * 35)
    
    scales = [1000, 10000, 50000, 100000]
    results = []
    
    for n_paths in scales:
        # Generate test data
        test_data = {
            'PathLength_m': np.random.uniform(1.0, 50.0, n_paths).astype(np.float64),
            'EmissionAngle_rad': np.random.uniform(0, np.pi/2, n_paths).astype(np.float64),
            'ReceptionAngle_rad': np.random.uniform(0, np.pi/2, n_paths).astype(np.float64),
            'ReflectionCount': np.random.randint(0, 10, n_paths, dtype=np.int64),
            'IsNEEPath': np.random.choice([0, 1], n_paths).astype(np.int64)
        }
        
        df = pd.DataFrame(test_data)
        
        # Optimize
        optimizer = DataTypeOptimizer()
        start_time = time.time()
        optimized_df, opt_stats = optimizer.optimize_dataframe(df, aggressive=True)
        optimization_time = time.time() - start_time
        
        # Calculate efficiency metrics
        paths_per_sec = n_paths / optimization_time if optimization_time > 0 else 0
        mb_per_k_paths = opt_stats['optimized_memory_mb'] / (n_paths / 1000)
        
        results.append({
            'paths': n_paths,
            'original_mb': opt_stats['original_memory_mb'],
            'optimized_mb': opt_stats['optimized_memory_mb'],
            'reduction_percent': opt_stats['memory_reduction_percent'],
            'optimization_time_ms': optimization_time * 1000,
            'paths_per_sec': paths_per_sec,
            'mb_per_k_paths': mb_per_k_paths
        })
        
        print(f"{n_paths:>6,} paths: {opt_stats['memory_reduction_percent']:5.1f}% reduction, "
              f"{optimization_time*1000:6.1f}ms, {paths_per_sec:8.0f} paths/sec")
    
    # Check scaling efficiency
    avg_reduction = np.mean([r['reduction_percent'] for r in results])
    min_reduction = min([r['reduction_percent'] for r in results])
    max_speed = max([r['paths_per_sec'] for r in results])
    
    print(f"\nScaling summary:")
    print(f"Average reduction: {avg_reduction:.1f}%")
    print(f"Minimum reduction: {min_reduction:.1f}%")
    print(f"Max processing speed: {max_speed:.0f} paths/sec")
    
    scaling_success = min_reduction >= 30.0 and max_speed >= 50000
    print(f"Scaling efficiency: {'PASS' if scaling_success else 'FAIL'}")
    
    return scaling_success

def main():
    """Run comprehensive Stage 2 component testing"""
    print("Stage 2 Memory Optimization Component Testing")
    print("=" * 60)
    
    try:
        # Test 1: Core memory optimization
        success1, opt_stats = test_memory_optimization()
        
        # Test 2: Data integrity
        success2 = test_data_integrity()
        
        # Test 3: Scaling efficiency
        success3 = test_memory_efficiency_scaling()
        
        # Overall results
        overall_success = success1 and success2 and success3
        
        print(f"\n" + "="*60)
        print("STAGE 2 COMPONENT TEST SUMMARY")
        print("="*60)
        print(f"Memory optimization: {'PASS' if success1 else 'FAIL'}")
        print(f"Data integrity: {'PASS' if success2 else 'FAIL'}")
        print(f"Scaling efficiency: {'PASS' if success3 else 'FAIL'}")
        print(f"Overall Stage 2: {'PASS' if overall_success else 'FAIL'}")
        
        if overall_success:
            print(f"\nStage 2 memory optimization components working correctly!")
            print(f"Key achievements:")
            print(f"- {opt_stats['memory_reduction_percent']:.1f}% memory reduction achieved")
            print(f"- Data integrity preserved through optimization")
            print(f"- Efficient scaling across different dataset sizes")
            print(f"- Real-time memory monitoring operational")
        
        return overall_success
        
    except Exception as e:
        print(f"Component testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    print(f"\nTest result: {'SUCCESS' if success else 'FAILED'}")
    exit(0 if success else 1)