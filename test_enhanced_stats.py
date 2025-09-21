#!/usr/bin/env python3
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add the cir_refactored package to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from cir_refactored.persistence.export_service import CSVExporter, ExportConfiguration

def test_enhanced_statistics():
    """Test the enhanced reflection count statistics functionality"""

    # Create mock reflection CIR data (similar to what would be calculated)
    reflection_cir_data = {
        0: (np.arange(100) * 1e-10, np.random.exponential(1e-4, 100) * 0.1),  # LoS
        1: (np.arange(100) * 1e-10, np.random.exponential(5e-5, 100) * 0.3),  # 1 reflection
        2: (np.arange(100) * 1e-10, np.random.exponential(3e-5, 100) * 0.4),  # 2 reflections
        3: (np.arange(100) * 1e-10, np.random.exponential(2e-5, 100) * 0.2),  # 3 reflections
    }

    # Create mock reflection statistics
    reflection_stats = {
        'reflection_distribution': {
            0: {'path_count': 100, 'percentage': 10.0},
            1: {'path_count': 300, 'percentage': 30.0},
            2: {'path_count': 400, 'percentage': 40.0},
            3: {'path_count': 200, 'percentage': 20.0}
        }
    }

    # Prepare export data
    export_data = {
        'reflection_cir_data': reflection_cir_data,
        'reflection_stats': reflection_stats
    }

    # Create exporter and configuration
    exporter = CSVExporter()
    config = ExportConfiguration(decimal_precision=6)

    # Test export
    output_dir = Path('test_output')
    output_dir.mkdir(exist_ok=True)
    base_file_path = output_dir / "enhanced_test"

    print("Testing enhanced reflection count statistics export...")

    try:
        metadata = exporter.export_cir_by_reflection_count(export_data, base_file_path, config)
        print(f"Export successful: {metadata.export_format}")

        # Check the enhanced statistics file
        stats_file = output_dir / "enhanced_test_reflection_stats.csv"
        if stats_file.exists():
            print(f"\nGenerated enhanced statistics file: {stats_file}")
            df = pd.read_csv(stats_file)
            print("Enhanced statistics content:")
            print(df.to_string(index=False))

            # Calculate totals for verification
            total_paths = df['Path_Count'].sum()
            total_power = df['Total_Power_W'].sum()
            print(f"\nVerification:")
            print(f"Total paths: {total_paths}")
            print(f"Total power: {total_power:.6e} W")
            print(f"Path percentages sum: {df['Path_Percentage'].sum():.1f}%")
            print(f"Power percentages sum: {df['Power_Percentage'].sum():.1f}%")
        else:
            print("Statistics file was not created")

    except Exception as e:
        print(f"Export failed: {e}")

if __name__ == "__main__":
    test_enhanced_statistics()