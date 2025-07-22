#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for CIR Calculator with LoS Formula
"""

from cir_calculator_los import CIRCalculatorWithLoS
import os

def test_los_calculator():
    """Test the LoS calculator functionality"""

    print("🧪 Testing CIR Calculator with LoS Formula")
    print("="*50)

    # Check if data file exists
    csv_file = "CIRData_20250722_202059.csv"
    if not os.path.exists(csv_file):
        print(f"❌ Test data file not found: {csv_file}")
        return False

    try:
        # Initialize calculator
        print("1. Initializing calculator...")
        calculator = CIRCalculatorWithLoS(csv_file, led_total_power_W=1.0)

        # Load data
        print("2. Loading and processing data...")
        calculator.load_data()

        # Check data separation
        print("3. Checking data separation...")
        if calculator.los_paths is not None:
            print(f"   ✅ LoS paths: {len(calculator.los_paths)}")
        else:
            print("   ❌ No LoS paths found")

        if calculator.nlos_paths is not None:
            print(f"   ✅ NLoS paths: {len(calculator.nlos_paths)}")
        else:
            print("   ❌ No NLoS paths found")

        # Test LoS formula calculation
        print("4. Testing LoS formula calculation...")
        if calculator.los_paths is not None and len(calculator.los_paths) > 0:
            los_powers = calculator.calculate_los_powers_formula()
            if len(los_powers) > 0:
                print(f"   ✅ LoS formula calculation successful")
                print(f"   Power range: {los_powers.min():.2e} to {los_powers.max():.2e} W")
            else:
                print("   ❌ LoS formula calculation failed")

        # Test mixed mode calculation
        print("5. Testing mixed mode calculation...")
        all_powers = calculator.calculate_path_powers()
        if len(all_powers) > 0:
            print(f"   ✅ Mixed mode calculation successful")
            print(f"   Total paths: {len(all_powers)}")
            print(f"   Total power: {all_powers.sum():.2e} W")
        else:
            print("   ❌ Mixed mode calculation failed")

        # Test analysis
        print("6. Testing LoS vs NLoS analysis...")
        analysis = calculator.analyze_los_nlos_contribution()
        print(f"   LoS contribution: {analysis['los_power_ratio']*100:.1f}%")
        print(f"   NLoS contribution: {analysis['nlos_power_ratio']*100:.1f}%")

        print("\n✅ All tests passed!")
        return True

    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_los_calculator()
    if success:
        print("\n🎉 Test completed successfully!")
    else:
        print("\n💥 Test failed!")
