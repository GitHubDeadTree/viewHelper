#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR (Channel Impulse Response) Calculator Main Program
Refactored version using modular architecture for better maintainability

This script provides the main entry point for CIR calculation and visualization.
It imports and uses the separated calculation and visualization modules.

POWER UNITS:
- All power calculations use WATTS (W) as the base unit
- User input supports both W and mW (automatically converted)
- Internal calculations: Watts (W)
- Display output: Both W and mW for convenience
- Energy conservation enforced through power normalization

Author: AI Assistant
Date: 2025-01-22
"""

from pathlib import Path
from cir_core import CIRCalculator, get_led_power_from_user
from cir_visualization import CIRVisualizer


def main():
    """
    Main function to run CIR calculation and evaluation for all CSV files using modular architecture
    """
    print("=== CIR Calculator for Visible Light Communication ===")
    print("💡 POWER UNITS: This calculator uses Watts (W) for all internal calculations.")
    print("   Input supports both W and mW. Energy conservation is enforced.\n")
    print("🔧 MODULAR ARCHITECTURE: Calculation and visualization are now separated for better maintainability.\n")

    # Find all CSV files in current directory
    current_dir = Path(".")
    csv_files = list(current_dir.glob("*.csv"))

    if not csv_files:
        print("No CSV files found in current directory!")
        return

    print(f"Found {len(csv_files)} CSV file(s) to process:")
    for csv_file in csv_files:
        print(f"  - {csv_file}")
    print()

    # Get LED power from user for normalization
    led_power_W = get_led_power_from_user()
    if led_power_W is None:
        print("Exiting...")
        return

    # Initialize visualizer
    visualizer = CIRVisualizer()

    # Process each CSV file
    for csv_file in csv_files:
        print(f"\n{'='*60}")
        print(f"Processing: {csv_file}")
        print(f"{'='*60}")

        # Create output directory in CIRResult folder
        cir_result_dir = current_dir / "CIRResult"
        cir_result_dir.mkdir(exist_ok=True)
        output_dir = cir_result_dir / f"results_{csv_file.stem}"
        output_dir.mkdir(exist_ok=True)
        print(f"Output directory: {output_dir}")

        try:
            # Initialize calculator with LED power for normalization
            calculator = CIRCalculator(str(csv_file), led_total_power_W=led_power_W)

            # Load data
            calculator.load_data()

            # Calculate CIR with 1ns resolution
            print("\nCalculating CIR with 1ns resolution...")
            time_axis, cir_discrete = calculator.calculate_cir_discrete(time_resolution=1e-9)

            # Perform comprehensive CIR evaluation
            print("\n" + "="*50)
            print("STARTING COMPREHENSIVE CIR EVALUATION")
            print("="*50)

            evaluation_results = calculator.comprehensive_cir_evaluation(time_resolution=1e-9)

            # Display evaluation summary
            calculator.print_evaluation_summary(evaluation_results)

            # Display basic channel statistics (for backward compatibility)
            print("\n=== Basic Channel Statistics ===")
            stats = calculator.calculate_channel_statistics()
            for key, value in stats.items():
                if 'ns' in key:
                    print(f"{key}: {value:.3f}")
                else:
                    print(f"{key}: {value:.6e}")

            # Create visualizations using the separated visualizer (save to output directory)
            print("\nGenerating visualizations...")
            plot_filename = output_dir / f"{csv_file.stem}_CIR_Analysis.png"
            visualizer.create_cir_analysis_plots(calculator, save_path=str(plot_filename))

            # Save CIR data (save to output directory)
            print("\nSaving CIR data...")
            cir_filename = output_dir / f"{csv_file.stem}_CIR_Results.csv"
            calculator.save_cir_data(str(cir_filename))

            # Save evaluation results (save to output directory)
            print("\nSaving evaluation results...")
            evaluation_filename = output_dir / f"{csv_file.stem}_CIR_Evaluation.json"
            calculator.save_evaluation_results(evaluation_results, str(evaluation_filename))

            # Generate evaluation visualizations using the separated visualizer (save to output directory)
            print("\nGenerating evaluation visualizations...")
            evaluation_plot_filename = output_dir / f"{csv_file.stem}_CIR_Evaluation_Dashboard.png"
            visualizer.create_evaluation_dashboard(evaluation_results, calculator, save_path=str(evaluation_plot_filename))

            print(f"\n=== Analysis Complete for {csv_file.name} ===")
            print(f"Basic CIR visualization saved as: {plot_filename}")
            print(f"Evaluation dashboard saved as: {evaluation_plot_filename}")
            print(f"CIR data saved as: {cir_filename}")
            print(f"Evaluation results saved as: {evaluation_filename}")

            # Display final quality assessment
            quality_score = evaluation_results.get('quality_score', 0)
            print(f"\n🎯 FINAL CIR QUALITY SCORE: {quality_score}/100")

            if quality_score >= 80:
                print("🌟 Excellent CIR quality! Ready for high-speed VLC communication.")
            elif quality_score >= 60:
                print("✅ Good CIR quality. Suitable for most VLC applications.")
            elif quality_score >= 40:
                print("⚠ Fair CIR quality. May need optimization for demanding applications.")
            else:
                print("❌ Poor CIR quality. Significant improvements needed.")

        except ImportError as e:
            print(f"❌ Module import error: {str(e)}")
            print("Please ensure cir_core.py and cir_visualization.py are in the same directory.")
            continue
        except Exception as e:
            print(f"❌ Error processing {csv_file.name}: {str(e)}")
            continue
        finally:
            # Clean up visualization resources
            visualizer.close_all_figures()

    print(f"\n{'='*60}")
    print("ALL FILES PROCESSED")
    print(f"{'='*60}")
    print("Results saved in directories:")
    cir_result_dir = current_dir / "CIRResult"
    for csv_file in csv_files:
        output_dir = cir_result_dir / f"results_{csv_file.stem}"
        if output_dir.exists():
            print(f"  - CIRResult/results_{csv_file.stem}/")

    print(f"\n🔧 MODULAR ARCHITECTURE BENEFITS:")
    print(f"   ✅ Separated calculation (cir_core.py) and visualization (cir_visualization.py)")
    print(f"   ✅ Improved maintainability and code organization")
    print(f"   ✅ Easier testing and debugging of individual components")
    print(f"   ✅ Flexible visualization options and custom plotting capabilities")


if __name__ == "__main__":
    main()