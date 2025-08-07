#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Basic Stage 3 Components
Tests core Stage 3 functionality without complex dependencies
"""

import sys
import numpy as np
import pandas as pd
import time
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

def test_simd_components():
    """Test SIMD optimization components"""
    print("Testing SIMD Optimization...")
    
    try:
        from cir_calculator_extreme.simd_optimizer import get_simd_optimizer
        
        simd_optimizer = get_simd_optimizer()
        simd_info = simd_optimizer.get_simd_info()
        
        print(f"SIMD Configuration:")
        print(f"  SIMD width: {simd_info['simd_width_bytes']} bytes")
        print(f"  Numba threads: {simd_info['numba_threads']}")
        print(f"  Parallel enabled: {simd_info['parallel_enabled']}")
        
        # Test basic SIMD operations
        test_size = 5000
        points1 = np.random.random((test_size, 3)).astype(np.float32)
        points2 = np.random.random((test_size, 3)).astype(np.float32)
        
        simd_distances = simd_optimizer.optimize_distance_calculations(points1, points2)
        numpy_distances = np.linalg.norm(points1 - points2, axis=1)
        
        accuracy = np.allclose(simd_distances, numpy_distances, rtol=1e-5)
        print(f"Distance calculation accuracy: {'PASS' if accuracy else 'FAIL'}")
        
        return accuracy
        
    except Exception as e:
        print(f"SIMD test failed: {e}")
        return False

def test_memory_components():
    """Test memory management components from Stage 2"""
    print("\nTesting Memory Management (Stage 2 integration)...")
    
    try:
        from cir_calculator_extreme.memory_manager import DataTypeOptimizer, MemoryMonitor
        
        # Test data type optimization
        optimizer = DataTypeOptimizer()
        
        test_data = {
            'PathIndex': np.arange(1000, dtype=np.int64),
            'PathLength_m': np.random.uniform(1.0, 10.0, 1000).astype(np.float64),
            'EmissionAngle_rad': np.random.uniform(0.0, np.pi/2, 1000).astype(np.float64),
            'ReflectionCount': np.random.randint(0, 5, 1000, dtype=np.int64),
        }
        
        df = pd.DataFrame(test_data)
        optimized_df, stats = optimizer.optimize_dataframe(df, aggressive=True)
        
        memory_reduction = stats['memory_reduction_percent']
        print(f"Memory optimization: {memory_reduction:.1f}% reduction")
        
        # Test memory monitoring
        monitor = MemoryMonitor()
        memory_stats = monitor.get_memory_stats()
        print(f"Memory monitoring: {memory_stats.process_memory_mb:.1f} MB process memory")
        
        return memory_reduction > 30.0
        
    except Exception as e:
        print(f"Memory test failed: {e}")
        return False

def test_streaming_components():
    """Test streaming processing components from Stage 2"""
    print("\nTesting Streaming Processing (Stage 2 integration)...")
    
    try:
        from cir_calculator_extreme.streaming_calculator import StreamingVectorizedCIRCalculator
        
        # Create a small test file
        test_file = "test_stage3_basic.csv"
        
        test_data = {
            'PathLength_m': np.random.uniform(1.0, 10.0, 1000),
            'EmissionAngle_rad': np.random.uniform(0.0, np.pi/2, 1000),
            'ReceptionAngle_rad': np.random.uniform(0.0, np.pi/2, 1000),
            'ReflectanceProduct': np.random.uniform(0.1, 1.0, 1000),
            'ReflectionCount': np.random.randint(0, 3, 1000),
            'OriginalEmittedPower_W': np.random.uniform(0.001, 0.01, 1000),
        }
        
        # Write test file with headers
        with open(test_file, 'w') as f:
            f.write("# Test file for Stage 3\n")
            f.write("# A_receiver_area_m2,4.938271e-10\n")
            f.write("# m_led_lambertian_order,1.0\n")
            f.write("# T_s_optical_filter_gain,1.0\n")
            f.write("# g_optical_concentration,1.0\n")
        
        df = pd.DataFrame(test_data)
        df.to_csv(test_file, mode='a', index=False)
        
        # Test streaming calculator
        calc = StreamingVectorizedCIRCalculator(
            test_file,
            led_total_power_W=1.0,
            memory_limit_gb=1.0,
            chunk_size=500,
            enable_streaming=False  # Use in-memory mode for small test
        )
        
        calc.load_data_with_memory_optimization()
        
        if calc.path_data is not None and len(calc.path_data) > 0:
            print(f"Streaming calculator: Loaded {len(calc.path_data)} paths successfully")
            success = True
        else:
            print(f"Streaming calculator: Failed to load data")
            success = False
        
        # Clean up
        if Path(test_file).exists():
            Path(test_file).unlink()
        
        return success
        
    except Exception as e:
        print(f"Streaming test failed: {e}")
        # Clean up on error
        if Path("test_stage3_basic.csv").exists():
            Path("test_stage3_basic.csv").unlink()
        return False

def test_stage3_readiness():
    """Test if all Stage 3 prerequisites are met"""
    print("\nTesting Stage 3 Readiness...")
    
    prerequisites = {
        'Stage 1 Vectorization': False,
        'Stage 2 Memory Optimization': False,
        'Stage 2 Streaming Processing': False,
        'Stage 3 SIMD Optimization': False,
    }
    
    # Test Stage 1 integration
    try:
        from cir_calculator_extreme import VectorizedCIRCalculator
        prerequisites['Stage 1 Vectorization'] = True
        print("Stage 1 vectorization: Available")
    except:
        print("Stage 1 vectorization: NOT Available")
    
    # Test Stage 2 memory optimization
    prerequisites['Stage 2 Memory Optimization'] = test_memory_components()
    
    # Test Stage 2 streaming
    prerequisites['Stage 2 Streaming Processing'] = test_streaming_components()
    
    # Test Stage 3 SIMD
    prerequisites['Stage 3 SIMD Optimization'] = test_simd_components()
    
    return prerequisites

def main():
    """Run basic Stage 3 component tests"""
    print("Stage 3 Multi-Layer Parallel Architecture - Basic Component Testing")
    print("=" * 70)
    
    try:
        # Test all components
        prerequisites = test_stage3_readiness()
        
        # Summary
        print(f"\n" + "="*70)
        print("STAGE 3 COMPONENT READINESS SUMMARY")
        print("="*70)
        
        all_ready = True
        for component, ready in prerequisites.items():
            status = "READY" if ready else "NOT READY"
            print(f"{component:<30}: {status}")
            if not ready:
                all_ready = False
        
        print(f"\nOverall Stage 3 Readiness: {'READY' if all_ready else 'NOT READY'}")
        
        if all_ready:
            print(f"\nStage 3 Prerequisites Met!")
            print(f"- All Stage 1 & 2 components operational")
            print(f"- SIMD optimization working")
            print(f"- Ready for multi-process parallel implementation")
            print(f"- Ready for async I/O pipeline implementation")
        else:
            print(f"\nStage 3 Prerequisites NOT fully met")
            print(f"- Some components need attention before full Stage 3 deployment")
            print(f"- Focus on failed components first")
        
        return all_ready
        
    except Exception as e:
        print(f"Stage 3 testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    print(f"\nTest result: {'SUCCESS' if success else 'FAILED'}")
    sys.exit(0 if success else 1)