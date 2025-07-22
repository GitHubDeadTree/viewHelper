#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for enhanced LoS visualization functionality
Tests the new visualization functions without requiring full data processing
"""

import numpy as np
import matplotlib.pyplot as plt
from cir_calculator_los import CIRCalculatorWithLoS

def test_visualization_functions():
    """
    Test the new visualization functions with minimal data
    """
    print("🧪 Testing enhanced LoS visualization functions...")
    
    # Test file (should exist)
    csv_file = "CIRData_20250722_202059.csv"
    
    try:
        # Initialize calculator
        print(f"📂 Initializing calculator with: {csv_file}")
        calculator = CIRCalculatorWithLoS(csv_file, 1.0)
        
        # Test data loading
        print("📊 Testing data loading...")
        calculator.load_data()
        
        if calculator.path_data is not None:
            print(f"✅ Data loaded successfully: {len(calculator.path_data)} paths")
            
            # Test geometric data calculation
            print("🧮 Testing geometric data calculation...")
            calculator.calculate_los_geometric_data()
            
            if calculator.los_geometric_data is not None:
                print("✅ Geometric data calculated successfully")
                print(f"   Emission angles: {len(calculator.los_geometric_data['emission_angles_deg'])} values")
                print(f"   Reception angles: {len(calculator.los_geometric_data['reception_angles_deg'])} values")
                print(f"   Distances: {len(calculator.los_geometric_data['distances_m'])} values")
            else:
                print("❌ Geometric data calculation failed")
            
            # Test LoS power calculation
            print("⚡ Testing LoS power calculation...")
            los_powers = calculator.calculate_los_powers_formula()
            
            if len(los_powers) > 0:
                print(f"✅ LoS powers calculated: {len(los_powers)} values")
                print(f"   Power range: {los_powers.min():.2e} to {los_powers.max():.2e} W")
            else:
                print("❌ LoS power calculation failed")
            
            # Test LoS/NLoS analysis
            print("📈 Testing LoS/NLoS analysis...")
            analysis = calculator.analyze_los_nlos_contribution()
            
            print(f"✅ Analysis complete:")
            print(f"   LoS paths: {analysis['los_paths_count']}")
            print(f"   NLoS paths: {analysis['nlos_paths_count']}")
            print(f"   LoS power ratio: {analysis['los_power_ratio']*100:.1f}%")
            
            # Test individual visualization functions (without showing plots)
            print("🎨 Testing visualization functions...")
            
            # Temporarily disable plot display
            plt.ioff()  # Turn off interactive mode
            
            try:
                # Test geometric analysis (simplest)
                print("   Testing geometric analysis...")
                calculator.plot_geometric_analysis()
                plt.close('all')  # Close all figures
                print("   ✅ Geometric analysis plot: OK")
                
                # Test LoS formula validation
                print("   Testing LoS formula validation...")
                calculator.plot_los_formula_validation()
                plt.close('all')
                print("   ✅ LoS formula validation plot: OK")
                
                # Test LoS/NLoS comparison
                print("   Testing LoS/NLoS comparison...")
                calculator.plot_los_nlos_comparison()
                plt.close('all')
                print("   ✅ LoS/NLoS comparison plot: OK")
                
                print("🎉 All visualization functions tested successfully!")
                
            except Exception as viz_error:
                print(f"❌ Visualization test error: {viz_error}")
                import traceback
                traceback.print_exc()
            
            finally:
                plt.ion()  # Turn interactive mode back on
                plt.close('all')  # Clean up any remaining figures
        
        else:
            print("❌ No data loaded - cannot test visualization functions")
    
    except FileNotFoundError:
        print(f"❌ Test file not found: {csv_file}")
        print("   Please ensure the CSV file exists to run full tests")
    except Exception as e:
        print(f"❌ Test error: {e}")
        import traceback
        traceback.print_exc()

def test_function_availability():
    """
    Test that all new functions are available in the class
    """
    print("\n🔍 Testing function availability...")
    
    # List of new functions that should be available
    expected_functions = [
        'calculate_los_geometric_data',
        'plot_cir_results',
        'plot_evaluation_results', 
        'plot_los_nlos_comparison',
        'plot_los_formula_validation',
        'plot_geometric_analysis'
    ]
    
    # Check if functions exist
    for func_name in expected_functions:
        if hasattr(CIRCalculatorWithLoS, func_name):
            print(f"   ✅ {func_name}: Available")
        else:
            print(f"   ❌ {func_name}: Missing")

if __name__ == "__main__":
    print("🚀 Enhanced LoS Visualization Test Suite")
    print("="*50)
    
    # Test function availability first
    test_function_availability()
    
    # Test actual functionality
    test_visualization_functions()
    
    print("\n✅ Test suite completed!")