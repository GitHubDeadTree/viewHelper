#!/usr/bin/env python3
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add the cir_refactored package to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from cir_refactored.core.calculation_engine import VectorizedPathEngine, ChannelParameters

def debug_cir_calculation():
    """Debug CIR calculation with large data file"""

    # Load a small sample of the large data file
    print("Loading sample data...")
    data = pd.read_csv('data.csv', comment='#', nrows=1000)  # Load first 1000 rows

    print(f"Data shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(f"ReflectionCount range: {data['ReflectionCount'].min()} - {data['ReflectionCount'].max()}")
    print(f"ReflectionCount distribution:")
    print(data['ReflectionCount'].value_counts().sort_index())

    # Set up channel parameters similar to the main system
    static_params = {
        'A_receiver_area_m2': 1e-4,
        'FOV_receiver_rad': 1.22,
        'T_s_optical_filter_gain': 1.0,
        'g_optical_concentration': 1.0,
        'm_led_lambertian_order': 1.0,
        'c_light_speed_ms': 3e8
    }

    channel_params = ChannelParameters(
        led_power_W=4.0,
        receiver_area_m2=static_params['A_receiver_area_m2'],
        optical_filter_gain=static_params['T_s_optical_filter_gain'],
        optical_concentration=static_params['g_optical_concentration'],
        lambertian_order=static_params['m_led_lambertian_order'],
        refractive_index=1.0,
        light_speed=static_params['c_light_speed_ms'],
        static_params=static_params
    )

    # Create calculation engine
    engine = VectorizedPathEngine(normalize_power=False)

    # Calculate regular powers first
    print("\nCalculating individual path powers...")
    powers = engine.calculate_powers(data, channel_params)
    delays = engine.calculate_delays(data, channel_params)

    print(f"Powers - Min: {powers.min():.2e}, Max: {powers.max():.2e}, Sum: {powers.sum():.2e}")
    print(f"Delays - Min: {delays.min():.2e}, Max: {delays.max():.2e}")

    # Calculate CIR by reflection count
    print("\nCalculating CIR by reflection count...")
    time_resolution = 1e-10  # 0.1ns
    reflection_cir_data = engine.calculate_cir_by_reflection_count(
        data, channel_params, time_resolution=time_resolution
    )

    print(f"Generated CIR for {len(reflection_cir_data)} reflection counts")

    for refl_count, (time_axis, cir_values) in reflection_cir_data.items():
        total_power = np.sum(cir_values)
        non_zero_count = np.count_nonzero(cir_values)
        max_power = np.max(cir_values)

        print(f"Reflection {refl_count}: bins={len(cir_values)}, "
              f"total_power={total_power:.2e}, non_zero={non_zero_count}, max={max_power:.2e}")

        if non_zero_count > 0:
            non_zero_indices = np.nonzero(cir_values)[0]
            print(f"  Non-zero at indices: {non_zero_indices[:5]}...")  # Show first 5
            print(f"  Non-zero at times: {time_axis[non_zero_indices[:5]] * 1e9} ns")
            print(f"  Non-zero powers: {cir_values[non_zero_indices[:5]]}")

if __name__ == "__main__":
    debug_cir_calculation()