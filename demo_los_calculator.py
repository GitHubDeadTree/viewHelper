#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo script for CIR Calculator with LoS Formula
This script demonstrates the key features of the enhanced calculator
"""

from cir_calculator_los import CIRCalculatorWithLoS
import os
import json

def demo_los_calculator():
    """Demonstrate the LoS calculator functionality"""

    print("🎯 CIR Calculator with LoS Formula - Complete Demo")
    print("="*60)

    # Configuration
    csv_file = "CIRData_20250722_202059.csv"
    led_power = 1.0  # 1W total LED power

    if not os.path.exists(csv_file):
        print(f"❌ Demo data file not found: {csv_file}")
        return

    try:
        print("📋 Step 1: Initialize Calculator")
        print("-" * 30)
        calculator = CIRCalculatorWithLoS(csv_file, led_power)

        print("\n📋 Step 2: Load and Process Data")
        print("-" * 30)
        calculator.load_data()

        print("\n📋 Step 3: Analyze Data Composition")
        print("-" * 30)
        print(f"Total paths loaded: {len(calculator.path_data)}")
        if calculator.los_paths is not None:
            print(f"LoS paths (ReflectionCount=0): {len(calculator.los_paths)}")
        if calculator.nlos_paths is not None:
            print(f"NLoS paths (ReflectionCount>0): {len(calculator.nlos_paths)}")

        print("\n📋 Step 4: Calculate Channel Impulse Response")
        print("-" * 30)
        time_axis, cir_discrete = calculator.calculate_cir_discrete()
        print(f"CIR calculated with {len(time_axis)} time bins")
        print(f"Total received power: {cir_discrete.sum():.2e} W")

        print("\n📋 Step 5: Compare LoS vs NLoS Contributions")
        print("-" * 30)
        analysis = calculator.analyze_los_nlos_contribution()

        print(f"Power Distribution:")
        print(f"  LoS:  {analysis['los_power_ratio']*100:.1f}% ({analysis['los_total_power_W']:.2e} W)")
        print(f"  NLoS: {analysis['nlos_power_ratio']*100:.1f}% ({analysis['nlos_total_power_W']:.2e} W)")

        print(f"Path Count:")
        print(f"  LoS:  {analysis['los_paths_count']} paths")
        print(f"  NLoS: {analysis['nlos_paths_count']} paths")

        print("\n📋 Step 6: Channel Statistics")
        print("-" * 30)
        stats = calculator.calculate_channel_statistics()

        key_stats = [
            ('DC Channel Gain', 'dc_channel_gain'),
            ('Mean Delay (ns)', 'mean_delay_ns'),
            ('RMS Delay Spread (ns)', 'rms_delay_spread_ns'),
            ('Total Received Power (W)', 'total_received_power_W')
        ]

        for name, key in key_stats:
            if key in stats:
                value = stats[key]
                if isinstance(value, float):
                    print(f"  {name}: {value:.3e}")
                else:
                    print(f"  {name}: {value}")

        print("\n📋 Step 7: Light Source Configuration")
        print("-" * 30)
        light_sources = calculator.light_source_manager.get_light_sources()
        for i, led in enumerate(light_sources):
            print(f"  LED {i+1} ({led['id']}):")
            print(f"    Position: {led['position']}")
            print(f"    Normal: {led['normal_vector']}")
            print(f"    Power: {led['power_W']} W")
            print(f"    Half-power angle: {led['half_power_angle_deg']}°")

        print("\n📋 Step 8: Key Features Demonstrated")
        print("-" * 30)
        features = [
            "✅ Automatic LoS/NLoS path separation",
            "✅ Theoretical formula calculation for LoS paths",
            "✅ Path tracing calculation for NLoS paths",
            "✅ Mixed-mode CIR computation",
            "✅ Light source configuration management",
            "✅ Energy conservation enforcement",
            "✅ Comprehensive channel analysis"
        ]

        for feature in features:
            print(f"  {feature}")

        print(f"\n🎉 Demo completed successfully!")
        print(f"Configuration saved in: {calculator.light_source_manager.config_file}")

        return True

    except Exception as e:
        print(f"❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def show_configuration_example():
    """Show an example of light source configuration"""

    print("\n📝 Light Source Configuration Example")
    print("="*50)

    example_config = {
        "light_sources": [
            {
                "id": "LED_Center",
                "position": [0.0, 0.3, 10.0],
                "normal_vector": [0.0, 0.0, -1.0],
                "power_W": 100.0,
                "half_power_angle_deg": 60.0,
                "lambertian_order": 1.0
            },
            {
                "id": "LED_Corner",
                "position": [2.0, 0.3, 10.0],
                "normal_vector": [-0.707, 0.0, -0.707],
                "power_W": 50.0,
                "half_power_angle_deg": 45.0,
                "lambertian_order": 1.44
            }
        ],
        "system_parameters": {
            "refractive_index": 1.0,
            "environment_factor": 1.0
        }
    }

    print("Example configuration for multiple LEDs:")
    print(json.dumps(example_config, indent=2))

    print("\nKey Parameters:")
    print("- position: [x, y, z] coordinates in meters")
    print("- normal_vector: [nx, ny, nz] normalized direction vector")
    print("- power_W: LED power in Watts")
    print("- half_power_angle_deg: Half-power beam angle in degrees")
    print("- lambertian_order: Calculated automatically from half-power angle")

if __name__ == "__main__":
    success = demo_los_calculator()

    if success:
        show_configuration_example()
        print("\n" + "="*60)
        print("🚀 Ready to use CIR Calculator with LoS Formula!")
        print("   Use 'python cir_calculator_los.py' to run the main analysis")
        print("   Modify 'light_source_config.json' to change LED parameters")
        print("="*60)
    else:
        print("\n💥 Demo failed. Please check the error messages above.")
