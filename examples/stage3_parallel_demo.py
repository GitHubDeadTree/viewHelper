#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 Multi-Layer Parallel Processing Demo
Demonstrates multi-process, SIMD, and async I/O capabilities

Shows:
1. Multi-process parallel processing with work distribution
2. SIMD vectorization performance improvements
3. Asynchronous I/O pipeline processing
4. Performance monitoring and efficiency analysis

Author: AI Assistant  
Date: 2025-01-06
"""

import sys
import time
import asyncio
import numpy as np
import pandas as pd
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from cir_calculator_extreme import (
    MultiProcessCIRCalculator,
    SIMDOptimizedCalculator, 
    get_simd_optimizer,
    AsyncCIRProcessor,
    create_async_processor
)

def demo_multi_process_parallel():
    """Demonstrate multi-process parallel processing"""
    print("Stage 3 Multi-Layer Parallel Processing Demo")
    print("=" * 50)
    
    print("\n1. Multi-Process Parallel Processing Demo")
    print("-" * 40)
    
    # Create synthetic test dataset
    n_paths = 50000
    print(f"Creating synthetic dataset: {n_paths:,} paths")
    
    synthetic_data = {
        'PathIndex': np.arange(n_paths),
        'PixelX': np.random.randint(100, 1920, n_paths),
        'PixelY': np.random.randint(100, 1080, n_paths),
        'PathLength_m': np.random.uniform(1.0, 20.0, n_paths),
        'EmissionAngle_rad': np.random.uniform(0.0, np.pi/3, n_paths),
        'ReceptionAngle_rad': np.random.uniform(0.0, np.pi/3, n_paths),
        'ReflectanceProduct': np.random.uniform(0.1, 1.0, n_paths),
        'ReflectionCount': np.random.randint(0, 5, n_paths),
        'OriginalEmittedPower_W': np.random.uniform(0.001, 0.01, n_paths),
        'BasePosition_X': np.random.uniform(-5.0, 5.0, n_paths),
        'BasePosition_Y': np.random.uniform(-5.0, 5.0, n_paths),
        'BasePosition_Z': np.random.uniform(0.0, 0.5, n_paths),
        'LightSourcePosition_X': np.random.uniform(-2.0, 2.0, n_paths),
        'LightSourcePosition_Y': np.random.uniform(-2.0, 2.0, n_paths),
        'LightSourcePosition_Z': np.random.uniform(8.0, 12.0, n_paths),
        'Vertex1_X': np.random.uniform(-5.0, 5.0, n_paths),
        'Vertex1_Y': np.random.uniform(-5.0, 5.0, n_paths),
        'Vertex1_Z': np.random.uniform(1.0, 8.0, n_paths),
        'Vertex2_X': np.random.uniform(-5.0, 5.0, n_paths),
        'Vertex2_Y': np.random.uniform(-5.0, 5.0, n_paths),
        'Vertex2_Z': np.random.uniform(1.0, 8.0, n_paths),
        'IsNEEPath': np.random.choice([0, 1], n_paths),
        'HitEmissiveSurface': np.random.choice([0, 1], n_paths)
    }
    
    test_df = pd.DataFrame(synthetic_data)
    print(f"Dataset created: {len(test_df):,} rows, {test_df.memory_usage(deep=True).sum()/1024/1024:.1f} MB")
    
    # Test different numbers of processes
    process_counts = [1, 2, 4, 8]
    results = {}
    
    for num_processes in process_counts:
        if num_processes > 4:  # Skip larger process counts in demo for time
            continue
            
        print(f"\nTesting with {num_processes} processes...")
        
        try:
            # Create multi-process calculator
            mp_calc = MultiProcessCIRCalculator(
                num_processes=num_processes,
                optimization_level='maximum',
                enable_work_stealing=True,
                enable_load_balancing=True
            )
            
            # Run parallel calculation
            start_time = time.time()
            time_axis, cir_discrete = mp_calc.calculate_cir_parallel(
                test_df,
                led_total_power_W=1.0,
                time_resolution=1e-9
            )
            processing_time = time.time() - start_time
            
            # Get performance stats
            stats = mp_calc.get_performance_stats()
            
            results[num_processes] = {
                'processing_time': processing_time,
                'processing_rate': stats.get('processing_rate_paths_per_sec', 0),
                'cpu_utilization': stats.get('average_cpu_utilization', 0),
                'parallel_efficiency': stats.get('parallel_efficiency', 0),
                'cir_power_sum': cir_discrete.sum() if len(cir_discrete) > 0 else 0,
                'time_bins': len(cir_discrete)
            }
            
            print(f"  Processing time: {processing_time:.2f}s")
            print(f"  Processing rate: {stats.get('processing_rate_paths_per_sec', 0):.0f} paths/sec")
            print(f"  CPU utilization: {stats.get('average_cpu_utilization', 0):.1f}%")
            print(f"  Parallel efficiency: {stats.get('parallel_efficiency', 0)*100:.1f}%")
            
        except Exception as e:
            print(f"  Error with {num_processes} processes: {e}")
            results[num_processes] = {'error': str(e)}
    
    # Summary
    print(f"\nMulti-Process Performance Summary:")
    print(f"{'Processes':<10} {'Time(s)':<10} {'Rate(K/s)':<12} {'CPU(%)':<8} {'Efficiency(%)':<12}")
    print("-" * 55)
    
    for proc_count, result in results.items():
        if 'error' not in result:
            time_s = result['processing_time']
            rate_k = result['processing_rate'] / 1000
            cpu_pct = result['cpu_utilization']
            eff_pct = result['parallel_efficiency'] * 100
            print(f"{proc_count:<10} {time_s:<10.2f} {rate_k:<12.0f} {cpu_pct:<8.1f} {eff_pct:<12.1f}")
        else:
            print(f"{proc_count:<10} ERROR: {result['error'][:30]}")
    
    return results

def demo_simd_optimization():
    """Demonstrate SIMD vectorization improvements"""
    print(f"\n2. SIMD Vectorization Optimization Demo")
    print("-" * 40)
    
    # Get SIMD optimizer
    simd_optimizer = get_simd_optimizer()
    
    # Show SIMD configuration
    simd_info = simd_optimizer.get_simd_info()
    print(f"SIMD Configuration:")
    print(f"  SIMD width: {simd_info['simd_width_bytes']} bytes")
    print(f"  Memory alignment: {simd_info['alignment_bytes']} bytes")
    print(f"  Parallel enabled: {simd_info['parallel_enabled']}")
    print(f"  Numba threads: {simd_info['numba_threads']}")
    
    # Run SIMD performance benchmark
    print(f"\nRunning SIMD performance benchmark...")
    benchmark_results = simd_optimizer.benchmark_simd_performance(test_size=100000)
    
    # Create aligned arrays demo
    print(f"\nMemory-aligned array demo:")
    test_shape = (10000, 3)
    aligned_array = simd_optimizer.create_aligned_array(test_shape)
    print(f"  Created aligned array: {test_shape} shape")
    print(f"  Array dtype: {aligned_array.get_array().dtype}")
    print(f"  Memory aligned: {aligned_array.get_array().flags.aligned}")
    
    # Test SIMD operations
    test_points1 = np.random.random((5000, 3)).astype(np.float32)
    test_points2 = np.random.random((5000, 3)).astype(np.float32)
    
    start_time = time.time()
    simd_distances = simd_optimizer.optimize_distance_calculations(test_points1, test_points2)
    simd_time = time.time() - start_time
    
    start_time = time.time()
    numpy_distances = np.linalg.norm(test_points1 - test_points2, axis=1)
    numpy_time = time.time() - start_time
    
    speedup = numpy_time / simd_time if simd_time > 0 else 0
    accuracy = np.allclose(simd_distances, numpy_distances, rtol=1e-5)
    
    print(f"\nSIMD vs NumPy comparison (5K points):")
    print(f"  SIMD time: {simd_time*1000:.2f} ms")
    print(f"  NumPy time: {numpy_time*1000:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x")
    print(f"  Accuracy: {'✅ PASS' if accuracy else '❌ FAIL'}")
    
    return benchmark_results

async def demo_async_pipeline():
    """Demonstrate asynchronous I/O pipeline processing"""
    print(f"\n3. Asynchronous I/O Pipeline Demo")
    print("-" * 40)
    
    # Create test file
    test_file = "temp_async_demo.csv"
    n_rows = 25000
    
    print(f"Creating test CSV file: {n_rows:,} rows")
    
    # Generate test data
    test_data = {
        'PathLength_m': np.random.uniform(1.0, 20.0, n_rows),
        'EmissionAngle_rad': np.random.uniform(0.0, np.pi/3, n_rows),
        'ReceptionAngle_rad': np.random.uniform(0.0, np.pi/3, n_rows),
        'ReflectanceProduct': np.random.uniform(0.1, 1.0, n_rows),
        'ReflectionCount': np.random.randint(0, 5, n_rows),
    }
    
    # Write test file with headers
    with open(test_file, 'w') as f:
        f.write("# Async pipeline demo dataset\n")
        f.write("# A_receiver_area_m2,4.938271e-10\n") 
        f.write("# m_led_lambertian_order,1.0\n")
        f.write("# T_s_optical_filter_gain,1.0\n")
        f.write("# g_optical_concentration,1.0\n")
    
    test_df = pd.DataFrame(test_data)
    test_df.to_csv(test_file, mode='a', index=False)
    
    file_size_mb = Path(test_file).stat().st_size / 1024 / 1024
    print(f"Test file created: {file_size_mb:.1f} MB")
    
    try:
        # Create async processor
        print(f"\nInitializing async processor...")
        async_processor = await create_async_processor(num_workers=4)
        
        # Process dataset asynchronously
        print(f"Starting async processing...")
        start_time = time.time()
        
        results = await async_processor.process_dataset_async(
            test_file, 
            "async_demo_results"
        )
        
        processing_time = time.time() - start_time
        
        print(f"\nAsync processing completed:")
        print(f"  Total processing time: {processing_time:.2f}s")
        print(f"  Chunks processed: {results.get('total_chunks_processed', 0)}")
        print(f"  Valid chunks: {results.get('valid_chunks', 0)}")
        print(f"  Throughput: {results.get('throughput_chunks_per_sec', 0):.1f} chunks/sec")
        print(f"  Total paths: {results.get('total_paths', 0):,}")
        print(f"  Total power: {results.get('total_power', 0):.2e} W")
        
        # Pipeline metrics
        pipeline_metrics = results.get('pipeline_metrics')
        if pipeline_metrics:
            print(f"  Pipeline utilization: {pipeline_metrics.pipeline_utilization*100:.1f}%")
            print(f"  Average task time: {pipeline_metrics.average_task_time*1000:.1f} ms")
        
        return results
        
    except Exception as e:
        print(f"Async processing failed: {e}")
        import traceback
        traceback.print_exc()
        return {'error': str(e)}
        
    finally:
        # Clean up test file
        if Path(test_file).exists():
            Path(test_file).unlink()
            print(f"Test file cleaned up")

async def main():
    """Run complete Stage 3 demonstration"""
    try:
        # Demo 1: Multi-process parallel processing
        parallel_results = demo_multi_process_parallel()
        
        # Demo 2: SIMD optimization
        simd_results = demo_simd_optimization()
        
        # Demo 3: Async I/O pipeline
        async_results = await demo_async_pipeline()
        
        print(f"\n" + "="*50)
        print("STAGE 3 PARALLEL PROCESSING DEMO SUMMARY")
        print("="*50)
        
        # Multi-process summary
        if parallel_results and any('error' not in r for r in parallel_results.values()):
            best_result = max((r for r in parallel_results.values() if 'error' not in r), 
                             key=lambda x: x.get('processing_rate', 0))
            print(f"Multi-Process Performance:")
            print(f"  Best processing rate: {best_result.get('processing_rate', 0):.0f} paths/sec")
            print(f"  Best parallel efficiency: {best_result.get('parallel_efficiency', 0)*100:.1f}%")
        
        # SIMD summary
        if simd_results:
            power_calc = simd_results.get('power_calculation', {})
            distance_calc = simd_results.get('distance_calculation', {})
            print(f"SIMD Optimization:")
            print(f"  Power calculation speedup: {power_calc.get('speedup', 0):.2f}x")
            print(f"  Distance calculation speedup: {distance_calc.get('speedup', 0):.2f}x")
        
        # Async summary
        if async_results and 'error' not in async_results:
            print(f"Async I/O Pipeline:")
            print(f"  Chunk throughput: {async_results.get('throughput_chunks_per_sec', 0):.1f} chunks/sec")
            print(f"  Pipeline efficiency: Demonstrated")
        
        print(f"\nStage 3 Key Benefits:")
        print(f"- Multi-core CPU utilization through process parallelism")
        print(f"- SIMD vectorization for computation-intensive operations")  
        print(f"- Async I/O eliminates file I/O bottlenecks")
        print(f"- Pipeline parallelism optimizes resource utilization")
        
        return True
        
    except Exception as e:
        print(f"Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)