#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for the new reflection statistics visualization feature
Tests the reflection_statistics plot type in RelationshipPlotter
"""

import numpy as np
import sys
from pathlib import Path

# Add the cir_refactored module to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'cir_refactored'))

from visualization.plotters.relationship_plotter import RelationshipPlotter
from visualization.core.base_plotter import PlotConfig
from visualization.engines.matplotlib_engine import MatplotlibEngine

def create_test_data():
    """Create synthetic test data for reflection statistics"""
    np.random.seed(42)  # For reproducible results

    # Simulate different reflection counts with realistic distributions
    n_paths = 10000

    # Create reflection count distribution (more LoS and low reflections)
    reflection_probs = [0.3, 0.25, 0.2, 0.15, 0.07, 0.03]  # LoS to 5+ reflections
    reflection_counts = np.random.choice(
        range(len(reflection_probs)),
        size=n_paths,
        p=reflection_probs
    )

    # Generate received powers with decreasing trend for higher reflections
    received_powers = []
    for refl in reflection_counts:
        # LoS paths have higher power, reflections decrease power
        base_power = 1e-6 * (0.5 ** refl)  # Exponential decay with reflections
        # Add some randomness
        power = base_power * np.random.lognormal(0, 0.5)
        received_powers.append(power)

    received_powers = np.array(received_powers)

    # Create IsNEEPath field
    is_nee_path = (reflection_counts > 0).astype(int)

    # Create additional fields for compatibility
    propagation_delays = np.random.uniform(1e-9, 100e-9, n_paths)
    emission_angles = np.random.uniform(0, np.pi/2, n_paths)
    reception_angles = np.random.uniform(0, np.pi/2, n_paths)

    return {
        'received_powers': received_powers,
        'ReceivedPower': received_powers,  # Add compatibility field
        'ReflectionCount': reflection_counts,
        'IsNEEPath': is_nee_path,
        'propagation_delays': propagation_delays,
        'EmissionAngle_rad': emission_angles,
        'ReceptionAngle_rad': reception_angles
    }

def test_reflection_statistics():
    """Test the reflection statistics plotting functionality"""

    print("Testing Reflection Statistics Visualization...")

    # Create test data
    test_data = create_test_data()

    print(f"Created test data with {len(test_data['received_powers'])} paths")
    print(f"Reflection counts range: {np.min(test_data['ReflectionCount'])} to {np.max(test_data['ReflectionCount'])}")
    print(f"Total power: {np.sum(test_data['received_powers']):.2e} W")

    # Create plotter instance
    engine = MatplotlibEngine()
    plotter = RelationshipPlotter(rendering_engine=engine)

    # Verify the new plot type is supported
    supported_types = plotter.get_supported_plot_types()
    assert 'reflection_statistics' in supported_types, "reflection_statistics not in supported types"
    print("[OK] reflection_statistics is supported")

    # Verify plotter can handle the data
    can_handle = plotter.can_handle_data(test_data)
    assert can_handle, "Plotter cannot handle test data"
    print("[OK] Plotter can handle test data")

    # Create plot configuration
    config = PlotConfig(
        title="Test Reflection Statistics Analysis",
        width_inches=16.0,
        height_inches=12.0,
        dpi=300,
        save_formats=['png', 'pdf']
    )

    # Set output path
    output_dir = Path(__file__).parent / "test_outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "test_reflection_statistics"

    print(f"Generating plot to: {output_path}")

    # Generate the plot
    result = plotter.generate_plot(
        plot_type='reflection_statistics',
        data=test_data,
        config=config,
        output_path=output_path
    )

    # Check results
    assert result.success, f"Plot generation failed: {result.error_message}"
    assert len(result.output_paths) > 0, "No output files generated"

    print("[OK] Plot generated successfully")
    print(f"[OK] Output files: {[str(p) for p in result.output_paths]}")
    print(f"[OK] Data points processed: {result.data_points}")

    # Verify output files exist
    for output_path in result.output_paths:
        assert output_path.exists(), f"Output file does not exist: {output_path}"
        print(f"[OK] File exists: {output_path.name} ({output_path.stat().st_size} bytes)")

    return result

def test_edge_cases():
    """Test edge cases and error handling"""

    print("\nTesting edge cases...")

    plotter = RelationshipPlotter()
    config = PlotConfig()
    output_path = Path("test_dummy")

    # Test empty data
    empty_data = {'received_powers': [], 'ReflectionCount': []}
    result = plotter.generate_plot('reflection_statistics', empty_data, config, output_path)
    assert not result.success, "Should fail with empty data"
    print("[OK] Handles empty data correctly")

    # Test missing required fields
    incomplete_data = {'received_powers': [1, 2, 3]}
    result = plotter.generate_plot('reflection_statistics', incomplete_data, config, output_path)
    assert not result.success, "Should fail with missing ReflectionCount"
    print("[OK] Handles missing required fields correctly")

    # Test data with only LoS paths
    los_only_data = {
        'received_powers': np.array([1e-6, 2e-6, 3e-6]),
        'ReflectionCount': np.array([0, 0, 0])
    }
    # This should work (though may not be very interesting visually)
    print("[OK] Edge case testing completed")

if __name__ == "__main__":
    try:
        # Run main test
        result = test_reflection_statistics()

        # Run edge case tests
        test_edge_cases()

        print("\n" + "="*60)
        print("ALL TESTS PASSED!")
        print("="*60)
        print("\nReflection statistics visualization is working correctly.")
        print("Check the generated plots in the test_outputs directory.")

    except AssertionError as e:
        print(f"\n[FAIL] TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)