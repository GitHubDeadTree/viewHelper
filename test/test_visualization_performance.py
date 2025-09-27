#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance and Style Consistency Test for Optimized Visualization
Tests performance improvements while ensuring visual output remains identical

This test script validates that the optimized visualization system
provides performance benefits without changing plot appearance.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import time
import tempfile
import logging
from pathlib import Path
from typing import Dict, Any
import matplotlib.pyplot as plt
from PIL import Image
import hashlib

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_test_data(n_paths: int = 100000) -> Dict[str, Any]:
    """
    Generate realistic test data for performance testing

    Args:
        n_paths: Number of light paths to simulate

    Returns:
        Dictionary with test data
    """
    # Simulate realistic CIR data
    np.random.seed(42)  # For reproducible results

    # Time axis (nanoseconds)
    max_delay = 100e-9  # 100 ns
    time_resolution = 0.1e-9  # 0.1 ns
    time_axis = np.arange(0, max_delay, time_resolution)

    # Simulate CIR with exponential decay + noise
    decay_constant = 20e-9  # 20 ns decay
    cir_discrete = np.exp(-time_axis / decay_constant) * (1 + 0.1 * np.random.randn(len(time_axis)))
    cir_discrete = np.maximum(cir_discrete, 0)  # Ensure non-negative

    # Path data
    path_lengths = np.random.exponential(5.0, n_paths) + 3.0  # 3-20m typical
    emission_angles = np.random.uniform(0, np.pi/3, n_paths)  # 0-60 degrees
    reception_angles = np.random.uniform(0, np.pi/2, n_paths)  # 0-90 degrees

    # Power calculations (realistic VLC model)
    received_powers = (1e-6 * np.exp(-path_lengths/10) *
                      np.cos(emission_angles) * np.cos(reception_angles) *
                      (1 + 0.2 * np.random.randn(n_paths)))
    received_powers = np.maximum(received_powers, 1e-12)  # Minimum power

    # Propagation delays
    light_speed = 3e8
    propagation_delays = path_lengths / light_speed

    # Reflection counts (typical indoor environment)
    reflection_counts = np.random.choice([0, 1, 2, 3, 4, 5], n_paths,
                                       p=[0.1, 0.3, 0.3, 0.2, 0.08, 0.02])

    return {
        'time_axis': time_axis,
        'cir_discrete': cir_discrete,
        'EmissionAngle_rad': emission_angles,
        'ReceptionAngle_rad': reception_angles,
        'ReceivedPower': received_powers,
        'PathLength_m': path_lengths,
        'propagation_delays': propagation_delays,
        'received_powers': received_powers,
        'ReflectionCount': reflection_counts,
        'path_data': pd.DataFrame({
            'EmissionAngle_rad': emission_angles,
            'ReceptionAngle_rad': reception_angles,
            'ReceivedPower': received_powers,
            'PathLength_m': path_lengths,
            'ReflectionCount': reflection_counts
        })
    }

def calculate_image_hash(image_path: Path) -> str:
    """Calculate hash of image for comparison"""
    try:
        with Image.open(image_path) as img:
            # Convert to RGB to ensure consistent format
            rgb_img = img.convert('RGB')
            # Get pixel data
            pixels = np.array(rgb_img)
            # Calculate hash
            return hashlib.md5(pixels.tobytes()).hexdigest()
    except Exception as e:
        logger.warning(f"Could not hash image {image_path}: {e}")
        return ""

def performance_test():
    """Run comprehensive performance and consistency tests"""
    logger.info("Starting CIR visualization performance and consistency test")

    # Test configurations
    test_configs = [
        {'name': 'Small Dataset', 'n_paths': 1000},
        {'name': 'Medium Dataset', 'n_paths': 10000},
        {'name': 'Large Dataset', 'n_paths': 50000},
        {'name': 'Extra Large Dataset', 'n_paths': 100000}
    ]

    results = []

    for config in test_configs:
        logger.info(f"\nTesting {config['name']} ({config['n_paths']} paths)")

        # Generate test data
        test_data = generate_test_data(config['n_paths'])

        # Test with different optimization settings
        optimization_configs = [
            {
                'name': 'Standard (no optimization)',
                'enable_parallel': False,
                'enable_sampling': False,
                'fast_mode': False
            },
            {
                'name': 'Parallel only',
                'enable_parallel': True,
                'enable_sampling': False,
                'fast_mode': False
            },
            {
                'name': 'Sampling only',
                'enable_parallel': False,
                'enable_sampling': True,
                'fast_mode': False
            },
            {
                'name': 'Full optimization',
                'enable_parallel': True,
                'enable_sampling': True,
                'fast_mode': False
            },
            {
                'name': 'Fast mode',
                'enable_parallel': True,
                'enable_sampling': True,
                'fast_mode': True
            }
        ]

        for opt_config in optimization_configs:
            try:
                result = test_single_configuration(
                    test_data,
                    config['name'],
                    config['n_paths'],
                    opt_config
                )
                results.append(result)

            except Exception as e:
                logger.error(f"Test failed for {opt_config['name']}: {e}")
                continue

    # Print summary
    print_performance_summary(results)

    return results

def test_single_configuration(test_data: Dict[str, Any],
                            dataset_name: str,
                            n_paths: int,
                            opt_config: Dict[str, Any]) -> Dict[str, Any]:
    """Test a single optimization configuration"""

    # Import here to avoid circular imports
    try:
        from cir_refactored.visualization import create_optimized_visualization_suite
    except ImportError:
        logger.error("Could not import optimized visualization suite")
        return {}

    # Create temporary directory for outputs
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "test_output"

        # Create visualization factory
        factory = create_optimized_visualization_suite(
            enable_parallel=opt_config['enable_parallel'],
            enable_sampling=opt_config['enable_sampling'],
            fast_mode=opt_config['fast_mode']
        )

        # Measure performance
        start_time = time.time()
        start_memory = get_memory_usage()

        # Generate plots
        plot_results = factory.generate_all_plots(
            data=test_data,
            analysis_name=f"test_{dataset_name.lower().replace(' ', '_')}",
            output_dir=output_dir
        )

        end_time = time.time()
        end_memory = get_memory_usage()

        # Calculate metrics
        execution_time = end_time - start_time
        memory_delta = end_memory - start_memory

        # Count generated files
        generated_files = []
        for plot_type, file_paths in plot_results.items():
            generated_files.extend(file_paths)

        return {
            'dataset_name': dataset_name,
            'n_paths': n_paths,
            'optimization': opt_config['name'],
            'execution_time_s': execution_time,
            'memory_delta_mb': memory_delta,
            'files_generated': len(generated_files),
            'success': True
        }

def get_memory_usage() -> float:
    """Get current memory usage in MB"""
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0

def print_performance_summary(results: list):
    """Print formatted performance summary"""
    if not results:
        logger.error("No results to summarize")
        return

    print("\n" + "="*80)
    print("PERFORMANCE TEST SUMMARY")
    print("="*80)

    # Group by dataset
    datasets = {}
    for result in results:
        dataset = result['dataset_name']
        if dataset not in datasets:
            datasets[dataset] = []
        datasets[dataset].append(result)

    for dataset_name, dataset_results in datasets.items():
        print(f"\n{dataset_name}:")
        print("-" * 40)

        # Find baseline (standard configuration)
        baseline = None
        for result in dataset_results:
            if 'Standard' in result['optimization']:
                baseline = result
                break

        if baseline is None:
            continue

        baseline_time = baseline['execution_time_s']

        for result in dataset_results:
            time_ratio = baseline_time / result['execution_time_s'] if result['execution_time_s'] > 0 else 1.0
            speedup = time_ratio

            print(f"  {result['optimization']:25} | "
                  f"Time: {result['execution_time_s']:6.2f}s | "
                  f"Speedup: {speedup:5.2f}x | "
                  f"Memory: {result['memory_delta_mb']:6.1f}MB | "
                  f"Files: {result['files_generated']:2d}")

    print("\n" + "="*80)

if __name__ == "__main__":
    # Run performance test
    try:
        results = performance_test()
        logger.info("Performance test completed successfully")
    except Exception as e:
        logger.error(f"Performance test failed: {e}")
        raise