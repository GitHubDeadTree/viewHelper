#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NEE Scaling Factor Optimizer
Grid search optimization to find the best scaling factor for NEE (NLOS) power
to minimize the difference between simulation and experimental results.

This script implements comprehensive grid search with multiple error metrics
to find the optimal NEE scaling factor for VLC power calculations.

Author: Claude Assistant
Date: 2025-09-19
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend first
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import json
import logging
from datetime import datetime
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
try:
    plt.style.use('default')
    sns.set_palette("husl")
except:
    pass  # Ignore style errors

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NEEScalingOptimizer:
    """
    NEE Scaling Factor Optimizer using grid search to find optimal scaling factor
    """

    def __init__(self, experimental_file: str, simulation_file: str, override_los_file: Optional[str] = None):
        """
        Initialize the optimizer with experimental and simulation data files

        Args:
            experimental_file: Path to Excel file with experimental results
            simulation_file: Path to CSV file with simulation results
        """
        self.experimental_file = experimental_file
        self.simulation_file = simulation_file
        self.exp_data = None
        self.sim_data = None
        self.matched_data = None
        self.optimization_results = {}
        self.override_los_file = override_los_file

    def load_experimental_data(self) -> pd.DataFrame:
        """
        Load and preprocess experimental data from Excel file
        Convert from 10^-6 W to W units
        """
        logger.info(f"Loading experimental data from {self.experimental_file}")

        # Read Excel file
        exp_df = pd.read_excel(self.experimental_file)
        logger.info(f"Experimental data shape: {exp_df.shape}")

        # Convert to proper format
        # First column is receiver index, other columns are angles (0, 45, 90, ..., 315)
        angles = [0, 45, 90, 135, 180, 225, 270, 315]

        # Reshape data to long format
        exp_data_list = []
        for idx, row in exp_df.iterrows():
            receiver_id = idx + 1  # Receiver index starts from 1
            for i, angle in enumerate(angles):
                if i + 1 < len(row):  # Skip first column (receiver index)
                    power_value = row.iloc[i + 1]  # Get power value
                    if pd.notna(power_value):
                        # Convert from 10^-6 W to W
                        power_W = float(power_value) * 1e-6
                        exp_data_list.append({
                            'Receiver_ID': receiver_id,
                            'Angle_deg': angle,
                            'Power_W': power_W
                        })

        self.exp_data = pd.DataFrame(exp_data_list)
        logger.info(f"Processed experimental data: {len(self.exp_data)} measurements")
        logger.info(f"Power range: {self.exp_data['Power_W'].min():.2e} to {self.exp_data['Power_W'].max():.2e} W")

        return self.exp_data

    def load_simulation_data(self) -> pd.DataFrame:
        """
        Load and preprocess simulation data from CSV file
        """
        logger.info(f"Loading simulation data from {self.simulation_file}")

        # Read base simulation CSV (must include PD_Index, Azimuth_Angle_deg, LOS_Power_W, NEE_Power_W, Total_Power_W)
        self.sim_data = pd.read_csv(self.simulation_file)
        logger.info(f"Simulation data shape: {self.sim_data.shape}")

        # Extract relevant columns
        sim_processed = self.sim_data[['PD_Index', 'Azimuth_Angle_deg', 'LOS_Power_W', 'NEE_Power_W', 'Total_Power_W']].copy()

        # Apply global azimuth offset to align coordinate systems
        sim_processed['Azimuth_Angle_deg'] = (sim_processed['Azimuth_Angle_deg'] + 180) % 360

        # Round angles to match experimental data format
        sim_processed['Angle_deg'] = np.round(sim_processed['Azimuth_Angle_deg'] / 45) * 45
        sim_processed['Angle_deg'] = sim_processed['Angle_deg'] % 360

        # Optionally override LOS from external file and recompute Total_Power_W
        if self.override_los_file and Path(self.override_los_file).exists():
            try:
                los_df = pd.read_csv(self.override_los_file)
                if 'PD_Index' in los_df.columns and 'LOS_Power_W' in los_df.columns:
                    # Build group and standardized angles for both sim and los sources
                    sim_processed['Group'] = ((sim_processed['PD_Index'].astype(int) - 1) // 8).astype(int)
                    # LOS source: if angle provided, standardize; else assume 0° start per group, 45° step
                    if 'Azimuth_Angle_deg' in los_df.columns:
                        src_angles = ((los_df['Azimuth_Angle_deg'].astype(float) + 360) % 360)
                        los_df['SrcAngle'] = (np.round(src_angles / 45.0) * 45.0) % 360.0
                    else:
                        los_df['SrcAngle'] = ((los_df['PD_Index'].astype(int) - 1) % 8) * 45.0
                    los_df['Group'] = ((los_df['PD_Index'].astype(int) - 1) // 8).astype(int)

                    # Prepare right side for merge: per (Group, Angle) LOS override
                    right = los_df[['Group', 'SrcAngle', 'LOS_Power_W']].copy()
                    right = right.rename(columns={'SrcAngle': 'Angle_deg', 'LOS_Power_W': 'LOS_Power_W_override'})

                    # Merge on (Group, Angle)
                    sim_processed = sim_processed.merge(right, on=['Group', 'Angle_deg'], how='left')

                    # Replace LOS where override present
                    sim_processed['LOS_Power_W'] = sim_processed['LOS_Power_W_override'].fillna(sim_processed['LOS_Power_W'])
                    sim_processed.drop(columns=['LOS_Power_W_override', 'Group'], inplace=True)

                    # Recompute Total as LOS + NEE
                    sim_processed['Total_Power_W'] = sim_processed['LOS_Power_W'] + sim_processed['NEE_Power_W']
                    logger.info("Applied LOS override (group-angle remap) and recomputed Total_Power_W")
                else:
                    logger.warning("Override LOS file missing required columns 'PD_Index' and 'LOS_Power_W'. Skipping override.")
            except Exception as e:
                logger.warning(f"Failed to apply LOS override: {e}")

        logger.info(f"LOS power range: {sim_processed['LOS_Power_W'].min():.2e} to {sim_processed['LOS_Power_W'].max():.2e} W")
        logger.info(f"NEE power range: {sim_processed['NEE_Power_W'].min():.2e} to {sim_processed['NEE_Power_W'].max():.2e} W")

        self.sim_data = sim_processed
        return self.sim_data

    def match_experimental_simulation_data(self) -> pd.DataFrame:
        """
        Match experimental and simulation data based on position and angle
        """
        logger.info("Matching experimental and simulation data...")

        if self.exp_data is None or self.sim_data is None:
            raise ValueError("Both experimental and simulation data must be loaded first")

        # Group simulation data by position (assuming 8 angles per position)
        sim_grouped = {}
        unique_positions = self.sim_data['PD_Index'].unique()

        # Map PD indices to receiver IDs
        # Assuming each group of 8 consecutive PDs represents one receiver position
        position_groups = {}
        for pd_idx in sorted(unique_positions):
            group_id = ((pd_idx - 1) // 8) + 1  # Group every 8 PDs
            if group_id not in position_groups:
                position_groups[group_id] = []
            position_groups[group_id].append(pd_idx)

        logger.info(f"Found {len(position_groups)} position groups in simulation data")

        # Match data
        matched_data_list = []

        for exp_idx, exp_row in self.exp_data.iterrows():
            receiver_id = exp_row['Receiver_ID']
            angle = exp_row['Angle_deg']
            exp_power = exp_row['Power_W']

            # Find corresponding simulation data
            if receiver_id in position_groups:
                # Find simulation data for this receiver and angle
                pd_indices = position_groups[receiver_id]

                # Find the PD with the closest angle
                best_match = None
                min_angle_diff = float('inf')

                for pd_idx in pd_indices:
                    sim_rows = self.sim_data[self.sim_data['PD_Index'] == pd_idx]
                    for _, sim_row in sim_rows.iterrows():
                        sim_angle = sim_row['Angle_deg']
                        angle_diff = abs(angle - sim_angle)
                        angle_diff = min(angle_diff, 360 - angle_diff)  # Handle wraparound

                        if angle_diff < min_angle_diff and angle_diff < 30:  # Within 30 degrees
                            min_angle_diff = angle_diff
                            best_match = sim_row

                if best_match is not None:
                    matched_data_list.append({
                        'Receiver_ID': receiver_id,
                        'Angle_deg': angle,
                        'Experimental_Power_W': exp_power,
                        'LOS_Power_W': best_match['LOS_Power_W'],
                        'NEE_Power_W': best_match['NEE_Power_W'],
                        'Total_Power_W': best_match['Total_Power_W'],
                        'PD_Index': best_match['PD_Index'],
                        'Angle_Diff': min_angle_diff
                    })

        self.matched_data = pd.DataFrame(matched_data_list)
        logger.info(f"Successfully matched {len(self.matched_data)} data points")

        if len(self.matched_data) == 0:
            logger.warning("No matching data found! Check data format and correspondence.")
            return self.matched_data

        # Log matching statistics
        avg_angle_diff = self.matched_data['Angle_Diff'].mean()
        logger.info(f"Average angle difference: {avg_angle_diff:.1f} degrees")

        return self.matched_data

    def calculate_error_metrics(self, scaled_power: np.ndarray, experimental_power: np.ndarray) -> Dict[str, float]:
        """
        Calculate multiple error metrics between scaled simulation and experimental data

        Args:
            scaled_power: Scaled simulation power values
            experimental_power: Experimental power values

        Returns:
            Dictionary of error metrics
        """
        # Remove zero experimental values to avoid division by zero
        valid_mask = experimental_power > 0
        scaled_valid = scaled_power[valid_mask]
        exp_valid = experimental_power[valid_mask]

        if len(exp_valid) == 0:
            return {'MSE': float('inf'), 'RMSE': float('inf'), 'MAPE': float('inf'), 'Correlation': 0.0}

        # Mean Squared Error
        mse = np.mean((scaled_valid - exp_valid) ** 2)

        # Root Mean Squared Error
        rmse = np.sqrt(mse)

        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((scaled_valid - exp_valid) / exp_valid)) * 100

        # Correlation coefficient
        if np.std(scaled_valid) > 0 and np.std(exp_valid) > 0:
            correlation = np.corrcoef(scaled_valid, exp_valid)[0, 1]
        else:
            correlation = 0.0

        # Maximum absolute error
        max_error = np.max(np.abs(scaled_valid - exp_valid))

        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAPE': mape,
            'Correlation': correlation,
            'Max_Error': max_error,
            'Valid_Points': len(exp_valid)
        }

    def grid_search_optimization(self, scale_range: Tuple[float, float] = (0.001, 1.0),
                                num_points: int = 1000) -> Dict:
        """
        Perform grid search optimization to find optimal NEE scaling factor

        Args:
            scale_range: Range of scaling factors to search (min, max)
            num_points: Number of points to evaluate in the range

        Returns:
            Dictionary with optimization results
        """
        if self.matched_data is None or len(self.matched_data) == 0:
            raise ValueError("Matched data is required for optimization")

        logger.info(f"Starting grid search optimization...")
        logger.info(f"Scale range: {scale_range[0]} to {scale_range[1]}")
        logger.info(f"Number of evaluation points: {num_points}")

        # Create logarithmic scale for better coverage of small values
        scale_factors = np.logspace(np.log10(scale_range[0]), np.log10(scale_range[1]), num_points)

        # Extract experimental and simulation data
        experimental_power = self.matched_data['Experimental_Power_W'].values
        los_power = self.matched_data['LOS_Power_W'].values
        nee_power = self.matched_data['NEE_Power_W'].values

        # Store results
        results = {
            'scale_factors': scale_factors,
            'mse_values': [],
            'rmse_values': [],
            'mape_values': [],
            'correlation_values': [],
            'max_error_values': []
        }

        best_metrics = {
            'MSE': {'value': float('inf'), 'scale_factor': None},
            'RMSE': {'value': float('inf'), 'scale_factor': None},
            'MAPE': {'value': float('inf'), 'scale_factor': None},
            'Correlation': {'value': -1, 'scale_factor': None}
        }

        logger.info("Evaluating scaling factors...")
        for i, scale_factor in enumerate(scale_factors):
            # Scale NEE power and calculate total power
            scaled_nee = nee_power * scale_factor
            scaled_total = los_power + scaled_nee

            # Calculate error metrics
            metrics = self.calculate_error_metrics(scaled_total, experimental_power)

            # Store results
            results['mse_values'].append(metrics['MSE'])
            results['rmse_values'].append(metrics['RMSE'])
            results['mape_values'].append(metrics['MAPE'])
            results['correlation_values'].append(metrics['Correlation'])
            results['max_error_values'].append(metrics['Max_Error'])

            # Update best metrics
            if metrics['MSE'] < best_metrics['MSE']['value']:
                best_metrics['MSE'] = {'value': metrics['MSE'], 'scale_factor': scale_factor}

            if metrics['RMSE'] < best_metrics['RMSE']['value']:
                best_metrics['RMSE'] = {'value': metrics['RMSE'], 'scale_factor': scale_factor}

            if metrics['MAPE'] < best_metrics['MAPE']['value']:
                best_metrics['MAPE'] = {'value': metrics['MAPE'], 'scale_factor': scale_factor}

            if metrics['Correlation'] > best_metrics['Correlation']['value']:
                best_metrics['Correlation'] = {'value': metrics['Correlation'], 'scale_factor': scale_factor}

            # Progress logging
            if (i + 1) % (num_points // 10) == 0:
                progress = (i + 1) / num_points * 100
                logger.info(f"Progress: {progress:.1f}% - Current best MSE: {best_metrics['MSE']['value']:.2e} at scale {best_metrics['MSE']['scale_factor']:.4f}")

        # Convert lists to numpy arrays
        for key in ['mse_values', 'rmse_values', 'mape_values', 'correlation_values', 'max_error_values']:
            results[key] = np.array(results[key])

        results['best_metrics'] = best_metrics

        # Store optimization results
        self.optimization_results = results

        # Log final results
        logger.info("=== OPTIMIZATION RESULTS ===")
        logger.info(f"Best MSE: {best_metrics['MSE']['value']:.2e} at scale factor {best_metrics['MSE']['scale_factor']:.4f}")
        logger.info(f"Best RMSE: {best_metrics['RMSE']['value']:.2e} at scale factor {best_metrics['RMSE']['scale_factor']:.4f}")
        logger.info(f"Best MAPE: {best_metrics['MAPE']['value']:.2f}% at scale factor {best_metrics['MAPE']['scale_factor']:.4f}")
        logger.info(f"Best Correlation: {best_metrics['Correlation']['value']:.4f} at scale factor {best_metrics['Correlation']['scale_factor']:.4f}")

        return results

    def create_optimization_plots(self, output_path: str = "nee_optimization_results.png"):
        """
        Create comprehensive visualization of optimization results
        """
        if not self.optimization_results:
            raise ValueError("No optimization results available. Run optimization first.")

        results = self.optimization_results

        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        scale_factors = results['scale_factors']

        # 1. MSE vs Scale Factor
        ax1.semilogx(scale_factors, results['mse_values'], 'b-', linewidth=2)
        ax1.set_xlabel('NEE Scaling Factor')
        ax1.set_ylabel('Mean Squared Error (MSE)')
        ax1.set_title('MSE vs NEE Scaling Factor')
        ax1.grid(True, alpha=0.3)

        # Mark best MSE
        best_mse = results['best_metrics']['MSE']
        ax1.axvline(x=best_mse['scale_factor'], color='red', linestyle='--',
                   label=f'Best: {best_mse["scale_factor"]:.4f}')
        ax1.legend()

        # 2. MAPE vs Scale Factor
        ax2.semilogx(scale_factors, results['mape_values'], 'g-', linewidth=2)
        ax2.set_xlabel('NEE Scaling Factor')
        ax2.set_ylabel('Mean Absolute Percentage Error (%)')
        ax2.set_title('MAPE vs NEE Scaling Factor')
        ax2.grid(True, alpha=0.3)

        # Mark best MAPE
        best_mape = results['best_metrics']['MAPE']
        ax2.axvline(x=best_mape['scale_factor'], color='red', linestyle='--',
                   label=f'Best: {best_mape["scale_factor"]:.4f}')
        ax2.legend()

        # 3. Correlation vs Scale Factor
        ax3.semilogx(scale_factors, results['correlation_values'], 'purple', linewidth=2)
        ax3.set_xlabel('NEE Scaling Factor')
        ax3.set_ylabel('Correlation Coefficient')
        ax3.set_title('Correlation vs NEE Scaling Factor')
        ax3.grid(True, alpha=0.3)

        # Mark best correlation
        best_corr = results['best_metrics']['Correlation']
        ax3.axvline(x=best_corr['scale_factor'], color='red', linestyle='--',
                   label=f'Best: {best_corr["scale_factor"]:.4f}')
        ax3.legend()

        # 4. Before vs After comparison (using best MSE scaling factor)
        best_scale = best_mse['scale_factor']

        # Calculate scaled powers
        los_power = self.matched_data['LOS_Power_W'].values
        nee_power = self.matched_data['NEE_Power_W'].values
        original_total = self.matched_data['Total_Power_W'].values
        scaled_total = los_power + (nee_power * best_scale)
        experimental_power = self.matched_data['Experimental_Power_W'].values

        ax4.scatter(experimental_power, original_total, alpha=0.6, label='Original', s=30)
        ax4.scatter(experimental_power, scaled_total, alpha=0.6, label=f'Scaled (×{best_scale:.4f})', s=30)

        # Add ideal line
        max_power = max(np.max(experimental_power), np.max(original_total), np.max(scaled_total))
        ax4.plot([0, max_power], [0, max_power], 'k--', alpha=0.5, label='Ideal Match')

        ax4.set_xlabel('Experimental Power (W)')
        ax4.set_ylabel('Simulation Power (W)')
        ax4.set_title('Simulation vs Experimental Power')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_xscale('log')
        ax4.set_yscale('log')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Optimization plots saved to {output_path}")

    def save_results(self, output_dir: str = "NEEOptimizationResults"):
        """
        Save optimization results to files
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save optimization results as JSON
        results_file = output_path / f"nee_optimization_results_{timestamp}.json"

        # Prepare results for JSON serialization
        json_results = {
            'timestamp': timestamp,
            'best_scaling_factors': {
                'MSE': {
                    'scale_factor': float(self.optimization_results['best_metrics']['MSE']['scale_factor']),
                    'value': float(self.optimization_results['best_metrics']['MSE']['value'])
                },
                'RMSE': {
                    'scale_factor': float(self.optimization_results['best_metrics']['RMSE']['scale_factor']),
                    'value': float(self.optimization_results['best_metrics']['RMSE']['value'])
                },
                'MAPE': {
                    'scale_factor': float(self.optimization_results['best_metrics']['MAPE']['scale_factor']),
                    'value': float(self.optimization_results['best_metrics']['MAPE']['value'])
                },
                'Correlation': {
                    'scale_factor': float(self.optimization_results['best_metrics']['Correlation']['scale_factor']),
                    'value': float(self.optimization_results['best_metrics']['Correlation']['value'])
                }
            },
            'data_statistics': {
                'matched_data_points': len(self.matched_data),
                'experimental_power_range': {
                    'min': float(self.matched_data['Experimental_Power_W'].min()),
                    'max': float(self.matched_data['Experimental_Power_W'].max()),
                    'mean': float(self.matched_data['Experimental_Power_W'].mean())
                },
                'original_nee_power_range': {
                    'min': float(self.matched_data['NEE_Power_W'].min()),
                    'max': float(self.matched_data['NEE_Power_W'].max()),
                    'mean': float(self.matched_data['NEE_Power_W'].mean())
                }
            }
        }

        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, indent=2, ensure_ascii=False)

        # Save matched data to CSV
        csv_file = output_path / f"matched_data_{timestamp}.csv"
        self.matched_data.to_csv(csv_file, index=False)

        # Save detailed optimization results
        detailed_file = output_path / f"detailed_optimization_{timestamp}.csv"
        detailed_df = pd.DataFrame({
            'Scale_Factor': self.optimization_results['scale_factors'],
            'MSE': self.optimization_results['mse_values'],
            'RMSE': self.optimization_results['rmse_values'],
            'MAPE': self.optimization_results['mape_values'],
            'Correlation': self.optimization_results['correlation_values'],
            'Max_Error': self.optimization_results['max_error_values']
        })
        detailed_df.to_csv(detailed_file, index=False)

        logger.info(f"Results saved to:")
        logger.info(f"  - {results_file}")
        logger.info(f"  - {csv_file}")
        logger.info(f"  - {detailed_file}")

        return results_file, csv_file, detailed_file

    def run_complete_optimization(self, scale_range: Tuple[float, float] = (0.001, 1.0),
                                 num_points: int = 1000) -> Dict:
        """
        Run complete optimization pipeline
        """
        logger.info("=== NEE SCALING FACTOR OPTIMIZATION ===")

        # Load data
        self.load_experimental_data()
        self.load_simulation_data()

        # Match data
        self.match_experimental_simulation_data()

        if len(self.matched_data) == 0:
            logger.error("No matched data found. Cannot proceed with optimization.")
            return {}

        # Run optimization
        results = self.grid_search_optimization(scale_range, num_points)

        # Create visualizations
        plot_file = f"nee_optimization_plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        self.create_optimization_plots(plot_file)

        # Save results
        self.save_results()

        logger.info("=== OPTIMIZATION COMPLETE ===")

        return results

def main():
    """
    Main function to run NEE scaling optimization
    """
    # File paths
    experimental_file = "BatchPowerAnalysis/9.18实验结果.xlsx"
    simulation_file = "BatchPowerAnalysis/power_results_20250918_114821.csv"
    # Optional LOS override file produced by los_room_py.py
    override_los_file = "师兄的LOS/los_power_results.csv"

    try:
        # Create optimizer
        optimizer = NEEScalingOptimizer(experimental_file, simulation_file, override_los_file)

        # Run optimization with extended range for very small scaling factors
        results = optimizer.run_complete_optimization(
            scale_range=(0.0001, 1.0),  # Extended range to include very small factors
            num_points=2000  # More points for better resolution
        )

        if results:
            best_mse = results['best_metrics']['MSE']
            print(f"\n{'='*60}")
            print("NEE SCALING FACTOR OPTIMIZATION COMPLETE!")
            print(f"{'='*60}")
            print(f"Optimal NEE scaling factor: {best_mse['scale_factor']:.6f}")
            print(f"Minimum MSE achieved: {best_mse['value']:.2e}")
            print(f"\nThis means NEE power should be multiplied by {best_mse['scale_factor']:.6f}")
            print(f"to best match experimental results.")
            print(f"{'='*60}")
        else:
            print("【ERROR】 Optimization failed. Check the log messages above.")

    except FileNotFoundError as e:
        print(f"【ERROR】 Required file not found: {e}")
        print("Please ensure the following files exist:")
        print(f"  - {experimental_file}")
        print(f"  - {simulation_file}")
    except Exception as e:
        print(f"【ERROR】 Optimization failed with exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()