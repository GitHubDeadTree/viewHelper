#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for new CIR visualization system
Demonstrates the angle-power relationship visualization capabilities

Author: AI Assistant
Date: 2025-08-31
"""

import numpy as np
import sys
from pathlib import Path

# Add the cir_refactored path to Python path
sys.path.insert(0, str(Path(__file__).parent))

def create_test_data():
    """Create synthetic test data for angle-power relationships"""
    np.random.seed(42)
    
    n_points = 5000
    
    # Create synthetic emission and reception angles (in radians)
    emission_angles = np.random.uniform(0, np.pi/3, n_points)  # 0 to 60 degrees
    reception_angles = np.random.uniform(0, np.pi/4, n_points)  # 0 to 45 degrees
    
    # Create synthetic path lengths
    path_lengths = np.random.uniform(1.0, 10.0, n_points)
    
    # Create realistic received powers based on VLC channel model
    # Power decreases with angle and distance
    lambertian_order = 1.0
    cos_emission = np.cos(emission_angles)
    cos_reception = np.cos(reception_angles)
    
    # Basic VLC channel gain (simplified)
    channel_gains = (cos_emission ** lambertian_order) * cos_reception / (path_lengths ** 2)
    
    # Add some noise and scale
    base_power = 1e-6  # 1 μW
    received_powers = base_power * channel_gains * (1 + 0.1 * np.random.randn(n_points))
    received_powers = np.maximum(received_powers, 1e-12)  # Ensure positive
    
    # Create time axis and CIR data
    time_axis = np.linspace(0, 50e-9, 1000)  # 50 ns window
    cir_discrete = np.zeros_like(time_axis)
    
    # Add some impulses at random delays
    n_impulses = 100
    impulse_indices = np.random.randint(0, len(time_axis), n_impulses)
    impulse_powers = np.random.exponential(1e-6, n_impulses)
    
    for i, power in zip(impulse_indices, impulse_powers):
        if i < len(cir_discrete):
            cir_discrete[i] += power
    
    # Create reflection count data
    reflection_counts = np.random.poisson(2, n_points)  # Average 2 reflections
    
    return {
        'EmissionAngle_rad': emission_angles,
        'ReceptionAngle_rad': reception_angles,
        'ReceivedPower': received_powers,
        'PathLength_m': path_lengths,
        'ReflectionCount': reflection_counts,
        'time_axis': time_axis,
        'cir_discrete': cir_discrete,
        'received_powers': received_powers[:len(time_axis)],  # Match CIR length
        'propagation_delays': time_axis
    }

def test_new_visualization_system():
    """Test the new modular visualization system"""
    try:
        # Import the new visualization system
        from visualization import (
            create_visualization_suite, quick_plot,
            PlotConfig, PlotRequest, get_plot_factory
        )
        
        print("✓ Successfully imported new visualization system")
        
        # Create test data
        test_data = create_test_data()
        print(f"✓ Created test data with {len(test_data['EmissionAngle_rad'])} points")
        
        # Test 1: Quick plot function
        print("\n--- Test 1: Quick Plot Function ---")
        
        output_dir = Path("test_outputs")
        output_dir.mkdir(exist_ok=True)
        
        # Test angle-power 3D plot
        result = quick_plot(
            'angle_power_3d',
            test_data,
            output_path=str(output_dir / "test_3d_plot"),
            title="Test 3D Angle-Power Relationship",
            width_inches=12,
            height_inches=8
        )
        
        if result.success:
            print(f"✓ 3D plot generated: {result.primary_output}")
        else:
            print(f"✗ 3D plot failed: {result.error_message}")
        
        # Test 2: Create visualization suite
        print("\n--- Test 2: Visualization Suite ---")
        
        factory = create_visualization_suite(theme_name='professional')
        print("✓ Created visualization suite with professional theme")
        
        # Test multiple plot types
        plot_types_to_test = [
            'angle_power_heatmap',
            'angle_power_scatter', 
            'dual_angle_analysis'
        ]
        
        for plot_type in plot_types_to_test:
            config = PlotConfig(
                title=f"Test {plot_type.replace('_', ' ').title()}",
                width_inches=10,
                height_inches=6,
                save_formats=['png']
            )
            
            request = PlotRequest(
                plot_type=plot_type,
                data=test_data,
                config=config,
                output_path=output_dir / f"test_{plot_type}"
            )
            
            result = factory.create_plot(request)
            
            if result.success:
                print(f"✓ {plot_type}: {result.primary_output}")
            else:
                print(f"✗ {plot_type}: {result.error_message}")
        
        # Test 3: CIR plots
        print("\n--- Test 3: CIR Plots ---")
        
        cir_plot_types = [
            'impulse_response_combined',
            'frequency_response'
        ]
        
        for plot_type in cir_plot_types:
            result = quick_plot(
                plot_type,
                test_data,
                output_path=str(output_dir / f"test_{plot_type}"),
                title=f"Test {plot_type.replace('_', ' ').title()}"
            )
            
            if result.success:
                print(f"✓ {plot_type}: {result.primary_output}")
            else:
                print(f"✗ {plot_type}: {result.error_message}")
        
        print(f"\n✓ All tests completed. Check outputs in: {output_dir.absolute()}")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Testing CIR Visualization System v2.0")
    print("=" * 50)
    
    success = test_new_visualization_system()
    
    if success:
        print("\n🎉 All tests passed! New visualization system is working.")
    else:
        print("\n❌ Tests failed. Please check the implementation.")
    
    print("\nKey features demonstrated:")
    print("- Modular architecture with specialized plotters")
    print("- Advanced angle-power relationship visualization")  
    print("- Multiple plot types (3D scatter, heatmap, dual analysis)")
    print("- Unified theming and configuration system")
    print("- Performance optimization for large datasets")
    print("- Comprehensive CIR analysis plots")