#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR (Channel Impulse Response) Calculator for Visible Light Communication
Based on path tracing data from Falcor

This script calculates the Channel Impulse Response for VLC systems using
path tracing data and visualizes the results.

POWER UNITS:
- All power calculations use WATTS (W) as the base unit
- User input supports both W and mW (automatically converted)
- Internal calculations: Watts (W)
- Display output: Both W and mW for convenience
- Energy conservation enforced through power normalization

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from pathlib import Path
import warnings
import json

# Set matplotlib to use a non-interactive backend for Windows compatibility
matplotlib.use('Agg')
warnings.filterwarnings('ignore')

class CIRCalculator:
    """
    CIR Calculator for Visible Light Communication systems
    """

    def __init__(self, csv_file_path, led_total_power_W=1.2):
        """
        Initialize the CIR calculator with path tracing data

        Args:
            csv_file_path (str): Path to the CSV file containing path data
            led_total_power_W (float): Total LED power in Watts for normalization (default: 1.2W)
        """
        self.csv_file_path = csv_file_path
        self.static_params = {}
        self.path_data = None
        self.cir_discrete = None
        self.time_axis = None

        # LED power settings
        self.led_total_power_W = led_total_power_W  # Total LED power in Watts
        self.power_normalization_applied = False

        # Physical constants
        self.LIGHT_SPEED = 3e8  # m/s, speed of light in air

        # LOS criteria and power display settings
        self.los_criteria = None
        self.max_power_display = None

    def get_los_criteria_from_user(self):
        """
        Get LOS criteria from user input

        Returns:
            dict: LOS criteria containing reflectance_threshold and path_length_threshold
        """
        print("\n" + "="*60)
        print("LOS (Line of Sight) CRITERIA CONFIGURATION")
        print("="*60)
        print("Configure criteria to identify LOS paths:")
        print("Paths with ReflectionCount = 1 AND ReflectanceProduct > x AND PathLength < y")
        print("will be treated as LOS (ReflectionCount will be set to 0)")

        while True:
            try:
                # Get reflectance threshold
                reflectance_input = input("\nEnter reflectance threshold (x): ").strip()
                if not reflectance_input:
                    print("❌ Error: Reflectance threshold is required.")
                    continue

                reflectance_threshold = float(reflectance_input)
                if reflectance_threshold < 0 or reflectance_threshold > 1:
                    print("❌ Error: Reflectance threshold must be between 0 and 1.")
                    continue

                # Get path length threshold
                path_length_input = input("Enter path length threshold in meters (y): ").strip()
                if not path_length_input:
                    print("❌ Error: Path length threshold is required.")
                    continue

                path_length_threshold = float(path_length_input)
                if path_length_threshold <= 0:
                    print("❌ Error: Path length threshold must be positive.")
                    continue

                criteria = {
                    'reflectance_threshold': reflectance_threshold,
                    'path_length_threshold': path_length_threshold
                }

                print(f"\n✅ LOS Criteria set:")
                print(f"   • Reflectance Product > {reflectance_threshold}")
                print(f"   • Path Length < {path_length_threshold} m")

                return criteria

            except ValueError:
                print("❌ Error: Please enter valid numbers.")
                continue
            except KeyboardInterrupt:
                print("\n\nOperation cancelled by user.")
                return None

    def get_power_display_limit_from_user(self):
        """
        Get power display scaling limit from user input

        Returns:
            float: Maximum power display limit for scaling
        """
        print("\n" + "="*60)
        print("POWER DISPLAY SCALING CONFIGURATION")
        print("="*60)
        print("Set power scaling limit as 10^(-z)")
        print("All power values will be scaled so maximum reaches 90% of this limit")

        while True:
            try:
                z_input = input("\nEnter z value for power limit 10^(-z): ").strip()
                if not z_input:
                    print("❌ Error: Z value is required.")
                    continue

                z_value = float(z_input)
                power_limit = 10 ** (-z_value)

                print(f"\n✅ Power scaling limit set to: 10^(-{z_value}) = {power_limit:.2e} W")
                print(f"   Target max power will be: {power_limit * 0.9:.2e} W (90% of limit)")

                return power_limit

            except ValueError:
                print("❌ Error: Please enter a valid number.")
                continue
            except KeyboardInterrupt:
                print("\n\nOperation cancelled by user.")
                return None

    def apply_los_criteria(self):
        """
        Apply LOS criteria to modify ReflectionCount for qualifying paths
        """
        if self.los_criteria is None or self.path_data is None:
            return

        print("\n" + "="*50)
        print("APPLYING LOS CRITERIA")
        print("="*50)

        # Find paths that meet LOS criteria
        los_mask = (
            (self.path_data['ReflectionCount'] == 1) &
            (self.path_data['ReflectanceProduct'] > self.los_criteria['reflectance_threshold']) &
            (self.path_data['PathLength_m'] < self.los_criteria['path_length_threshold'])
        )

        los_count = np.sum(los_mask)

        if los_count > 0:
            # Set ReflectionCount to 0 for LOS paths
            self.path_data.loc[los_mask, 'ReflectionCount'] = 0

            print(f"✅ Modified {los_count} paths to LOS (ReflectionCount = 0)")
            print(f"   Criteria: ReflectanceProduct > {self.los_criteria['reflectance_threshold']}")
            print(f"            PathLength < {self.los_criteria['path_length_threshold']} m")
        else:
            print("ℹ No paths met the LOS criteria")

    def load_data(self):
        """
        Load path tracing data from CSV file and extract static parameters
        Directly filter valid paths during loading for better efficiency
        """
        print("Loading path tracing data...")

        # Read static parameters from header comments
        static_params_found = {}
        with open(self.csv_file_path, 'r') as f:
            for line in f:
                if line.startswith('#') and ',' in line and not line.startswith('# CIR') and not line.startswith('#\n'):
                    # Parse parameter lines like: # A_receiver_area_m2,4.938271e-10
                    parts = line.strip('#').strip().split(',')
                    if len(parts) == 2:
                        param_name = parts[0].strip()
                        param_value = float(parts[1].strip())
                        static_params_found[param_name] = param_value

        self.static_params = static_params_found
        print(f"Loaded static parameters: {self.static_params}")

        # Load ALL path data first
        all_data = pd.read_csv(self.csv_file_path, comment='#')
        print(f"Read {len(all_data)} total path records")
        print(f"Columns: {list(all_data.columns)}")

        # Validate and filter data in one pass
        print("Filtering valid paths during loading...")
        valid_data, validation_stats = self._filter_valid_paths(all_data)

        # Store only valid data
        self.path_data = valid_data
        self.validation_stats = validation_stats

        print(f"Kept {len(self.path_data)} valid paths ({validation_stats['valid_percentage']:.1f}%)")
        print(f"Excluded {validation_stats['total_paths'] - validation_stats['valid_paths']} invalid paths")

        # Display data summary for valid paths only
        print("\nValid Data Summary:")
        print(self.path_data.describe())

    def _filter_valid_paths(self, data):
        """
        Filter valid paths from raw data in a single pass

        Args:
            data (pd.DataFrame): Raw path data

        Returns:
            tuple: (valid_data_df, validation_stats_dict)
        """
        print("Validating and filtering path data...")

        # Get path parameters
        distances = data['PathLength_m'].values
        emission_angles = data['EmissionAngle_rad'].values
        reception_angles = data['ReceptionAngle_rad'].values
        reflectance_products = data['ReflectanceProduct'].values
        reflection_counts = data['ReflectionCount'].values

        # Validation criteria
        max_angle = np.pi / 2  # 90 degrees in radians

        # Create boolean arrays for each validation criterion
        valid_distances = np.isfinite(distances) & (distances > 0)
        valid_emission_angles = np.isfinite(emission_angles) & (emission_angles >= 0) & (emission_angles <= max_angle)
        valid_reception_angles = np.isfinite(reception_angles) & (reception_angles >= 0) & (reception_angles <= max_angle)
        valid_reflectivity = np.isfinite(reflectance_products) & (reflectance_products > 0) & (reflectance_products <= 1)
        valid_reflection_counts = np.isfinite(reflection_counts) & (reflection_counts >= 0) & (reflection_counts == reflection_counts.astype(int))

        # Overall validity
        overall_valid = (valid_distances & valid_emission_angles & valid_reception_angles &
                        valid_reflectivity & valid_reflection_counts)

        # Filter data to keep only valid rows
        valid_data = data[overall_valid].copy()

        # Compile validation statistics
        validation_stats = {
            'total_paths': len(data),
            'valid_paths': len(valid_data),
            'valid_percentage': len(valid_data) / len(data) * 100 if len(data) > 0 else 0,
            'invalid_distances': np.sum(~valid_distances),
            'invalid_emission_angles': np.sum(~valid_emission_angles),
            'invalid_reception_angles': np.sum(~valid_reception_angles),
            'invalid_reflectivity': np.sum(~valid_reflectivity),
            'invalid_reflection_counts': np.sum(~valid_reflection_counts),
            'distance_range': [distances.min(), distances.max()] if len(distances) > 0 else [0, 0],
            'emission_angle_range_deg': [np.degrees(emission_angles.min()), np.degrees(emission_angles.max())] if len(emission_angles) > 0 else [0, 0],
            'reception_angle_range_deg': [np.degrees(reception_angles.min()), np.degrees(reception_angles.max())] if len(reception_angles) > 0 else [0, 0],
            'reflectance_range': [reflectance_products.min(), reflectance_products.max()] if len(reflectance_products) > 0 else [0, 0],
            'reflection_count_range': [reflection_counts.min(), reflection_counts.max()] if len(reflection_counts) > 0 else [0, 0]
        }

        # Show validation results
        invalid_count = validation_stats['total_paths'] - validation_stats['valid_paths']
        if invalid_count > 0:
            print(f"Validation results:")
            if validation_stats['invalid_distances'] > 0:
                print(f"  - Invalid distances: {validation_stats['invalid_distances']}")
            if validation_stats['invalid_emission_angles'] > 0:
                print(f"  - Invalid emission angles (>90°): {validation_stats['invalid_emission_angles']}")
            if validation_stats['invalid_reception_angles'] > 0:
                print(f"  - Invalid reception angles (>90°): {validation_stats['invalid_reception_angles']}")
            if validation_stats['invalid_reflectivity'] > 0:
                print(f"  - Invalid reflectivity: {validation_stats['invalid_reflectivity']}")
            if validation_stats['invalid_reflection_counts'] > 0:
                print(f"  - Invalid reflection counts: {validation_stats['invalid_reflection_counts']}")
        else:
            print("✅ All paths passed validation checks")

        return valid_data, validation_stats

    def calculate_path_powers(self):
        """
        Calculate the received power for each path using VLC channel model
        Note: Data is already pre-filtered during loading, so no additional validation needed

        Returns:
            numpy.ndarray: Array of received powers for each valid path
        """
        print("Calculating path powers...")

        # Extract static parameters
        A_receiver = self.static_params.get('A_receiver_area_m2', 4.938271e-10)
        m_lambertian = self.static_params.get('m_led_lambertian_order', 1.0)
        T_s = self.static_params.get('T_s_optical_filter_gain', 1.0)
        g_optical = self.static_params.get('g_optical_concentration', 1.0)

        print(f"Using parameters: A={A_receiver:.2e}, m={m_lambertian}, T_s={T_s}, g={g_optical}")

        # Extract path parameters (already validated data)
        distances = self.path_data['PathLength_m'].values
        emission_angles = self.path_data['EmissionAngle_rad'].values
        reception_angles = self.path_data['ReceptionAngle_rad'].values
        reflectance_products = self.path_data['ReflectanceProduct'].values
        emitted_powers = self.path_data['EmittedPower_W'].values

        # Check if we have any data to process
        if len(distances) == 0:
            print("Warning: No valid paths found for power calculation")
            return np.array([])

        # Calculate path gains using VLC channel model
        # H_i = (A * (m+1) * cos^m(phi_i) * cos(theta_i) * R_i) / (2*pi * d_i^2)

        # Lambertian emission pattern: cos^m(phi_i)
        cos_emission = np.cos(emission_angles)
        lambertian_pattern = np.power(cos_emission, m_lambertian)

        # Reception angle factor: cos(theta_i)
        cos_reception = np.cos(reception_angles)

        # Distance attenuation: 1/d^2
        distance_attenuation = 1.0 / (distances ** 2)

        # Path gain calculation
        path_gains = (A_receiver * (m_lambertian + 1) * lambertian_pattern *
                     cos_reception * reflectance_products * distance_attenuation) / (2 * np.pi)

        # Include optical filter and concentration gains
        path_gains *= T_s * g_optical

        # Calculate received powers
        received_powers = emitted_powers * path_gains

        # Apply power normalization to ensure energy conservation
        received_powers = self.apply_power_normalization(received_powers)

        if len(received_powers) > 0:
            print(f"Power range: {received_powers.min():.2e} to {received_powers.max():.2e} W")
            print(f"Total received power: {received_powers.sum():.2e} W")
            print(f"Valid paths used: {len(received_powers)}")

        return received_powers

    def apply_power_normalization(self, received_powers):
        """
        Apply power normalization to ensure energy conservation

        This method normalizes the total received power to not exceed the LED total power,
        maintaining the relative power distribution among paths while respecting physical limits.

        Args:
            received_powers (numpy.ndarray): Array of received powers for each path

        Returns:
            numpy.ndarray: Normalized received powers
        """
        if len(received_powers) == 0:
            return received_powers

        total_received = received_powers.sum()

        if total_received <= 0:
            print("Warning: Total received power is zero or negative, skipping normalization")
            return received_powers

        # Calculate normalization factor
        if total_received > self.led_total_power_W:
            normalization_factor = self.led_total_power_W / total_received
            normalized_powers = received_powers * normalization_factor

            if not self.power_normalization_applied:
                print(f"🔧 POWER NORMALIZATION APPLIED:")
                print(f"   • LED Total Power: {self.led_total_power_W:.3f} W")
                print(f"   • Original Total Received: {total_received:.2e} W")
                print(f"   • Normalization Factor: {normalization_factor:.3f}")
                print(f"   • Normalized Total Received: {normalized_powers.sum():.3f} W")
                print(f"   • Energy Conservation: ✅ Enforced")
                self.power_normalization_applied = True

        else:
            normalized_powers = received_powers
            if not self.power_normalization_applied:
                print(f"🔧 POWER NORMALIZATION CHECK:")
                print(f"   • LED Total Power: {self.led_total_power_W:.3f} W")
                print(f"   • Total Received Power: {total_received:.2e} W")
                print(f"   • Energy Conservation: ✅ Satisfied (no normalization needed)")
                self.power_normalization_applied = True

        return normalized_powers

    def set_led_power(self, power_W):
        """
        Set the LED total power for normalization

        Args:
            power_W (float): LED total power in Watts
        """
        if power_W <= 0:
            raise ValueError("LED power must be positive")

        self.led_total_power_W = power_W
        self.power_normalization_applied = False  # Reset flag to show new normalization info
        print(f"LED total power set to: {power_W:.3f} W")

    def calculate_path_delays(self):
        """
        Calculate propagation delays for each path
        Note: Data is already pre-filtered during loading, so no additional validation needed

        Returns:
            numpy.ndarray: Array of propagation delays in seconds
        """
        print("Calculating path delays...")

        # Extract distances from pre-validated data
        distances = self.path_data['PathLength_m'].values

        # Check if we have any data to process
        if len(distances) == 0:
            print("Warning: No valid paths found for delay calculation")
            return np.array([])

        delays = distances / self.LIGHT_SPEED

        if len(delays) > 0:
            print(f"Delay range: {delays.min():.2e} to {delays.max():.2e} seconds")
            print(f"Delay range: {delays.min()*1e9:.2f} to {delays.max()*1e9:.2f} nanoseconds")
            print(f"Valid paths used: {len(delays)}")

        return delays

    def calculate_cir_discrete(self, time_resolution=1e-9, max_delay_factor=1.2):
        """
        Calculate discrete CIR by binning paths into time slots
        Note: Data is already pre-filtered during loading, so no additional validation needed

        Args:
            time_resolution (float): Time resolution in seconds (default: 1ns)
            max_delay_factor (float): Factor to extend max delay for visualization

        Returns:
            tuple: (time_axis, cir_discrete)
        """
        print(f"Calculating discrete CIR with {time_resolution*1e9:.1f}ns resolution...")

        # Calculate path powers and delays (data already validated)
        received_powers = self.calculate_path_powers()
        delays = self.calculate_path_delays()

        # Check if we have any valid data
        if len(received_powers) == 0 or len(delays) == 0:
            print("Warning: No valid paths found for CIR calculation")
            self.time_axis = np.array([0])
            self.cir_discrete = np.array([0])
            return self.time_axis, self.cir_discrete

        # Create time axis
        max_delay = delays.max() * max_delay_factor
        num_bins = int(max_delay / time_resolution) + 1
        self.time_axis = np.arange(num_bins) * time_resolution

        # Initialize CIR array
        self.cir_discrete = np.zeros(num_bins)

        # Bin the paths into time slots
        paths_binned = 0
        for i, (power, delay) in enumerate(zip(received_powers, delays)):
            bin_index = int(delay / time_resolution)
            if 0 <= bin_index < num_bins:
                self.cir_discrete[bin_index] += power
                paths_binned += 1

        print(f"CIR calculation complete:")
        print(f"  - Time resolution: {time_resolution*1e9:.1f} ns")
        print(f"  - Max delay: {max_delay*1e9:.1f} ns")
        print(f"  - Time bins: {num_bins}")
        print(f"  - Paths binned: {paths_binned}/{len(received_powers)}")
        print(f"  - Total power: {self.cir_discrete.sum():.2e} W")

        return self.time_axis, self.cir_discrete

    def plot_cir_results(self, save_path=None):
        """
        Create comprehensive visualization of CIR results with power display limit

        Args:
            save_path (str): Path to save the plots (optional)
        """
        if self.cir_discrete is None or self.time_axis is None:
            print("CIR not calculated yet. Running calculation...")
            self.calculate_cir_discrete()

        print("Creating visualizations...")

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))

        # Apply power display scaling if set
        cir_display = self.cir_discrete.copy()
        power_scale_factor = 1.0
        if self.max_power_display is not None and np.max(cir_display) > 0:
            current_max_power = np.max(cir_display)
            target_max_power = self.max_power_display * 0.9  # 90% of the limit
            power_scale_factor = target_max_power / current_max_power
            cir_display = cir_display * power_scale_factor
            print(f"Applied power scaling factor: {power_scale_factor:.2e}")
            print(f"Max power scaled from {current_max_power:.2e} W to {np.max(cir_display):.2e} W")
            print(f"Target was 90% of limit: {target_max_power:.2e} W")

        # 1. CIR Impulse Response (linear scale)
        ax1 = plt.subplot(3, 2, 1)
        time_ns = self.time_axis * 1e9  # Convert to nanoseconds
        plt.plot(time_ns, cir_display, 'b-', linewidth=1.5, alpha=0.8)
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W)')
        title = 'Channel Impulse Response (CIR) - Linear Scale'
        plt.title(title)
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. CIR Impulse Response (log scale)
        ax2 = plt.subplot(3, 2, 2)
        # Only plot non-zero values for log scale
        nonzero_mask = cir_display > 0
        if np.any(nonzero_mask):
            plt.semilogy(time_ns[nonzero_mask], cir_display[nonzero_mask],
                        'r.-', linewidth=1.5, markersize=3, alpha=0.8)
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W) [Log Scale]')
        title = 'Channel Impulse Response (CIR) - Log Scale'
        plt.title(title)
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. Path Length Distribution
        ax3 = plt.subplot(3, 2, 3)
        plt.hist(self.path_data['PathLength_m'], bins=50, alpha=0.7, color='green')
        plt.xlabel('Path Length (m)')
        plt.ylabel('Number of Paths')
        plt.title('Distribution of Path Lengths')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Power vs Path Length
        ax4 = plt.subplot(3, 2, 4)
        received_powers = self.calculate_path_powers()

        # Apply same scaling as CIR data for consistency
        if self.max_power_display is not None and np.max(received_powers) > 0:
            received_powers = received_powers * power_scale_factor

        plt.scatter(self.path_data['PathLength_m'], received_powers,
                   alpha=0.6, s=20, c=self.path_data['ReflectionCount'],
                   cmap='viridis')
        plt.xlabel('Path Length (m)')
        plt.ylabel('Received Power (W)')
        title = 'Received Power vs Path Length'
        plt.title(title)
        plt.colorbar(label='Reflection Count')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 5. Angle Analysis - Using 2D histogram for better visualization
        ax5 = plt.subplot(3, 2, 5)
        emission_deg = np.degrees(self.path_data['EmissionAngle_rad'])
        reception_deg = np.degrees(self.path_data['ReceptionAngle_rad'])

        # Create 2D histogram with power weighting
        try:
            # Apply same scaling as CIR data for consistency in weighting
            power_weights = received_powers.copy()
            if self.max_power_display is not None and np.max(power_weights) > 0:
                power_weights = power_weights * power_scale_factor

            # Use power-weighted 2D histogram
            hist, xedges, yedges = np.histogram2d(emission_deg, reception_deg,
                                                bins=[50, 50], weights=power_weights)

            # Mask zero values to avoid log issues
            hist_masked = np.ma.masked_where(hist <= 0, hist)

            # Create meshgrid for plotting
            X, Y = np.meshgrid(xedges[:-1], yedges[:-1])

            # Use log scale for better visualization of power distribution
            im = plt.pcolormesh(X, Y, hist_masked.T, cmap='hot',
                              norm=matplotlib.colors.LogNorm(vmin=hist_masked.min(),
                                                            vmax=hist_masked.max()))

            plt.xlabel('Emission Angle (degrees)')
            plt.ylabel('Reception Angle (degrees)')
            plt.title('Emission vs Reception Angles (Power-Weighted)')
            plt.colorbar(im, label='Received Power (W)')
            plt.grid(True, alpha=0.3)

        except (ValueError, RuntimeError) as e:
            # Fallback to improved scatter plot if histogram fails
            print(f"Warning: Using fallback scatter plot due to: {e}")

            # Use log-scaled colors and smaller, more transparent points
            nonzero_mask = power_weights > 0
            if np.any(nonzero_mask):
                scatter = plt.scatter(emission_deg[nonzero_mask], reception_deg[nonzero_mask],
                                    alpha=0.3, s=5, c=power_weights[nonzero_mask],
                                    cmap='hot', norm=matplotlib.colors.LogNorm())
                plt.colorbar(scatter, label='Received Power (W)')
            else:
                # If no valid powers, use simple scatter
                plt.scatter(emission_deg, reception_deg, alpha=0.5, s=5, c='blue')

            plt.xlabel('Emission Angle (degrees)')
            plt.ylabel('Reception Angle (degrees)')
            plt.title('Emission vs Reception Angles')
            plt.grid(True, alpha=0.3)

        # Add subplot number
        ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 6. Reflection Analysis
        ax6 = plt.subplot(3, 2, 6)
        reflection_counts = self.path_data['ReflectionCount'].values

        # Apply same scaling as CIR data for consistency
        powers_for_reflection = self.calculate_path_powers()
        if self.max_power_display is not None and np.max(powers_for_reflection) > 0:
            powers_for_reflection = powers_for_reflection * power_scale_factor

        reflection_stats = []
        for ref_count in sorted(set(reflection_counts)):
            mask = reflection_counts == ref_count
            total_power = powers_for_reflection[mask].sum()
            reflection_stats.append((ref_count, len(powers_for_reflection[mask]), total_power))

        ref_counts, path_nums, total_powers = zip(*reflection_stats)
        x_pos = np.arange(len(ref_counts))

        bar1 = plt.bar(x_pos - 0.2, path_nums, 0.4, label='Number of Paths', alpha=0.7)
        ax6_twin = ax6.twinx()
        bar2 = ax6_twin.bar(x_pos + 0.2, total_powers, 0.4, label='Total Power (W)',
                           alpha=0.7, color='orange')

        ax6.set_xlabel('Number of Reflections')
        ax6.set_ylabel('Number of Paths')
        ax6_twin.set_ylabel('Total Received Power (W)')
        title = 'Path Statistics by Reflection Count'
        ax6.set_title(title)
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(ref_counts)
        ax6.legend(loc='upper left')
        ax6_twin.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")

        plt.show()

    def calculate_channel_statistics(self):
        """
        Calculate important channel statistics

        Returns:
            dict: Dictionary containing channel statistics
        """
        if self.cir_discrete is None:
            self.calculate_cir_discrete()

        received_powers = self.calculate_path_powers()
        delays = self.calculate_path_delays()

        # Basic statistics
        total_power = received_powers.sum()
        mean_delay = np.average(delays, weights=received_powers)

        # RMS delay spread
        variance_delay = np.average((delays - mean_delay)**2, weights=received_powers)
        rms_delay_spread = np.sqrt(variance_delay)

        # 10-90% delay spread (common metric in communications)
        cumulative_power = np.cumsum(np.sort(received_powers)[::-1])
        cumulative_power /= cumulative_power[-1]  # Normalize
        sorted_delays = delays[np.argsort(received_powers)[::-1]]

        idx_10 = np.argmax(cumulative_power >= 0.1)
        idx_90 = np.argmax(cumulative_power >= 0.9)
        delay_spread_10_90 = sorted_delays[idx_90] - sorted_delays[idx_10]

        # Channel DC gain
        dc_gain = total_power / self.path_data['EmittedPower_W'].sum()

        stats = {
            'total_received_power_W': total_power,
            'dc_channel_gain': dc_gain,
            'mean_delay_ns': mean_delay * 1e9,
            'rms_delay_spread_ns': rms_delay_spread * 1e9,
            'delay_spread_10_90_ns': delay_spread_10_90 * 1e9,
            'number_of_paths': len(self.path_data),
            'max_delay_ns': delays.max() * 1e9,
            'min_delay_ns': delays.min() * 1e9
        }

        return stats

    def evaluate_cir_temporal(self, time_resolution=1e-9):
        """
        Evaluate CIR temporal characteristics

        Args:
            time_resolution (float): Time resolution in seconds

        Returns:
            dict: Dictionary containing temporal evaluation results
        """
        print("Evaluating CIR temporal characteristics...")

        if self.cir_discrete is None or self.time_axis is None:
            self.calculate_cir_discrete(time_resolution)

        # Skip zero values
        nonzero_mask = self.cir_discrete > 0
        if not np.any(nonzero_mask):
            return {'error': 'No non-zero CIR values found'}

        cir_nonzero = self.cir_discrete[nonzero_mask]
        time_nonzero = self.time_axis[nonzero_mask]

        # Normalize power profile
        total_power = np.sum(cir_nonzero)
        power_profile = cir_nonzero / total_power

        # 1. Mean delay
        mean_delay = np.sum(time_nonzero * power_profile)

        # 2. RMS delay spread
        rms_delay_spread = np.sqrt(np.sum((time_nonzero - mean_delay)**2 * power_profile))

        # 3. Maximum delay spread (10% threshold)
        threshold = 0.01 * np.max(cir_nonzero)
        significant_indices = np.where(self.cir_discrete > threshold)[0]

        if len(significant_indices) > 1:
            first_significant = significant_indices[0]
            last_significant = significant_indices[-1]
            max_delay_spread = (last_significant - first_significant) * time_resolution
        else:
            max_delay_spread = 0.0

        # 4. LOS path identification and ratio
        # Assume the first significant peak is the LOS component
        if len(significant_indices) > 0:
            los_power = self.cir_discrete[significant_indices[0]]
            los_ratio = los_power / total_power
        else:
            los_power = 0.0
            los_ratio = 0.0

        temporal_results = {
            'mean_delay_ns': mean_delay * 1e9,
            'rms_delay_spread_ns': rms_delay_spread * 1e9,
            'max_delay_spread_ns': max_delay_spread * 1e9,
            'los_power_W': los_power,
            'los_ratio': los_ratio,
            'total_power_W': total_power,
            'non_zero_bins': np.sum(nonzero_mask)
        }

        return temporal_results

    def analyze_multipath_components(self):
        """
        Analyze multipath components by reflection count
        Note: Data is already pre-filtered during loading, so no additional validation needed

        Returns:
            dict: Dictionary containing multipath analysis results
        """
        print("Analyzing multipath components...")

        # Get path data (already validated)
        received_powers = self.calculate_path_powers()
        delays = self.calculate_path_delays()
        reflection_counts = self.path_data['ReflectionCount'].values

        # Check if we have any valid data
        if len(received_powers) == 0 or len(reflection_counts) == 0:
            print("Warning: No valid paths found for multipath analysis")
            return {
                'bounce_groups': {},
                'total_reflections': 0,
                'max_reflections': 0,
                'dominant_reflection_order': 0
            }

        # Group by reflection count
        unique_reflections = sorted(set(reflection_counts))
        bounce_groups = {}

        total_power = received_powers.sum()

        for k in unique_reflections:
            mask = reflection_counts == k
            if np.any(mask):
                group_powers = received_powers[mask]
                group_delays = delays[mask]

                bounce_groups[int(k)] = {
                    'count': np.sum(mask),
                    'total_power_W': np.sum(group_powers),
                    'mean_delay_ns': np.mean(group_delays) * 1e9,
                    'std_delay_ns': np.std(group_delays) * 1e9,
                    'power_ratio': np.sum(group_powers) / total_power if total_power > 0 else 0,
                    'min_delay_ns': np.min(group_delays) * 1e9,
                    'max_delay_ns': np.max(group_delays) * 1e9
                }

        if bounce_groups:
            dominant_order = max(bounce_groups.keys(), key=lambda k: bounce_groups[k]['power_ratio'])
        else:
            dominant_order = 0

        multipath_results = {
            'bounce_groups': bounce_groups,
            'total_reflections': len(unique_reflections),
            'max_reflections': max(unique_reflections) if unique_reflections else 0,
            'dominant_reflection_order': dominant_order
        }

        return multipath_results

    def evaluate_angular_distribution(self):
        """
        Evaluate angular distribution characteristics
        Note: Data is already pre-filtered during loading, so no additional validation needed

        Returns:
            dict: Dictionary containing angular distribution results
        """
        print("Evaluating angular distribution...")

        # Extract angular data (already validated)
        emission_angles = self.path_data['EmissionAngle_rad'].values
        reception_angles = self.path_data['ReceptionAngle_rad'].values
        received_powers = self.calculate_path_powers()

        # Check if we have any data
        if len(emission_angles) == 0 or len(reception_angles) == 0:
            print("Warning: No valid paths found for angular analysis")
            return {
                'emission_angle_spread_deg': 0.0,
                'reception_angle_spread_deg': 0.0,
                'mean_emission_angle_deg': 0.0,
                'mean_reception_angle_deg': 0.0,
                'lambertian_correlation': 0.0,
                'lambertian_order': 0.0,
                'emission_angle_range_deg': [0.0, 0.0],
                'reception_angle_range_deg': [0.0, 0.0]
            }

        # Calculate weighted statistics
        total_power = received_powers.sum() if len(received_powers) > 0 else 1.0
        weights = received_powers / total_power if total_power > 0 else np.ones(len(emission_angles)) / len(emission_angles)

        # Mean angles (power-weighted)
        mean_emission_angle = np.average(emission_angles, weights=weights)
        mean_reception_angle = np.average(reception_angles, weights=weights)

        # Angular spreads (standard deviation)
        emission_angle_spread = np.sqrt(np.average((emission_angles - mean_emission_angle)**2, weights=weights))
        reception_angle_spread = np.sqrt(np.average((reception_angles - mean_reception_angle)**2, weights=weights))

        # Lambertian correlation analysis
        # Compare with ideal Lambertian pattern: cos^m(θ)
        m_lambertian = self.static_params.get('m_led_lambertian_order', 1.0)

        # Calculate theoretical Lambertian pattern
        cos_emission = np.cos(emission_angles)
        theoretical_pattern = np.power(cos_emission, m_lambertian)
        theoretical_pattern = theoretical_pattern / theoretical_pattern.sum()

        # Normalize actual power distribution
        actual_pattern = weights

        # Calculate correlation coefficient
        correlation_coeff = np.corrcoef(theoretical_pattern, actual_pattern)[0, 1]
        if np.isnan(correlation_coeff):
            correlation_coeff = 0.0

        angular_results = {
            'emission_angle_spread_deg': np.degrees(emission_angle_spread),
            'reception_angle_spread_deg': np.degrees(reception_angle_spread),
            'mean_emission_angle_deg': np.degrees(mean_emission_angle),
            'mean_reception_angle_deg': np.degrees(mean_reception_angle),
            'lambertian_correlation': correlation_coeff,
            'lambertian_order': m_lambertian,
            'emission_angle_range_deg': [np.degrees(emission_angles.min()), np.degrees(emission_angles.max())] if len(emission_angles) > 0 else [0.0, 0.0],
            'reception_angle_range_deg': [np.degrees(reception_angles.min()), np.degrees(reception_angles.max())] if len(reception_angles) > 0 else [0.0, 0.0]
        }

        return angular_results

    def calculate_coherence_bandwidth(self, time_resolution=1e-9):
        """
        Calculate coherence bandwidth from CIR

        Args:
            time_resolution (float): Time resolution in seconds

        Returns:
            float: Coherence bandwidth in Hz
        """
        print("Calculating coherence bandwidth...")

        if self.cir_discrete is None:
            self.calculate_cir_discrete(time_resolution)

        # Skip if no valid CIR data
        if not np.any(self.cir_discrete > 0):
            return 0.0

        # FFT to frequency domain
        freq_response = np.fft.fft(self.cir_discrete)
        freqs = np.fft.fftfreq(len(self.cir_discrete), time_resolution)

        # Only consider positive frequencies
        positive_freq_mask = freqs >= 0
        freqs_positive = freqs[positive_freq_mask]
        magnitude = np.abs(freq_response[positive_freq_mask])

        # Normalize magnitude
        if np.max(magnitude) > 0:
            normalized_mag = magnitude / np.max(magnitude)

            # Find -3dB bandwidth (0.707 threshold)
            coherence_threshold = 0.707
            coherence_bw_indices = np.where(normalized_mag < coherence_threshold)[0]

            if len(coherence_bw_indices) > 0:
                coherence_bandwidth = freqs_positive[coherence_bw_indices[0]]
            else:
                # If no point below threshold, use maximum frequency
                coherence_bandwidth = freqs_positive[-1]
        else:
            coherence_bandwidth = 0.0

        return abs(coherence_bandwidth)

    def evaluate_link_budget(self):
        """
        Evaluate VLC link budget and performance metrics

        Returns:
            dict: Dictionary containing link budget analysis
        """
        print("Evaluating link budget...")

        # Calculate received powers
        received_powers = self.calculate_path_powers()
        total_received_power = received_powers.sum()

        # Total emitted power
        total_emitted_power = self.path_data['EmittedPower_W'].sum()

        # Path loss calculation
        if total_emitted_power > 0:
            path_loss_linear = total_received_power / total_emitted_power
            path_loss_db = -10 * np.log10(path_loss_linear) if path_loss_linear > 0 else float('inf')
        else:
            path_loss_db = float('inf')
            path_loss_linear = 0.0

        # Estimate noise power (typical values for VLC)
        # Assume receiver bandwidth of 100 MHz and noise figure of 3 dB
        bandwidth_hz = 100e6  # 100 MHz
        noise_figure_db = 3.0  # 3 dB
        thermal_noise_density = 4.14e-21  # W/Hz at room temperature

        noise_power = thermal_noise_density * bandwidth_hz * (10**(noise_figure_db/10))

        # SNR estimation
        if noise_power > 0 and total_received_power > 0:
            snr_linear = total_received_power / noise_power
            snr_db = 10 * np.log10(snr_linear)
        else:
            snr_db = -float('inf')
            snr_linear = 0.0

        # Channel capacity estimation (Shannon capacity)
        if snr_linear > 0:
            channel_capacity_bps = bandwidth_hz * np.log2(1 + snr_linear)
        else:
            channel_capacity_bps = 0.0

        link_budget_results = {
            'total_received_power_W': total_received_power,
            'total_emitted_power_W': total_emitted_power,
            'path_loss_db': path_loss_db,
            'path_loss_linear': path_loss_linear,
            'estimated_snr_db': snr_db,
            'estimated_noise_power_W': noise_power,
            'estimated_channel_capacity_Mbps': channel_capacity_bps / 1e6,
            'bandwidth_hz': bandwidth_hz
        }

        return link_budget_results

    def calculate_quality_score(self, evaluation_results):
        """
        Calculate overall CIR quality score based on evaluation metrics

        Args:
            evaluation_results (dict): Results from comprehensive evaluation

        Returns:
            int: Quality score (0-100)
        """
        print("Calculating quality score...")

        score = 0
        max_score = 100

        try:
            # 1. RMS delay spread score (25 points max)
            rms_delay = evaluation_results['temporal']['rms_delay_spread_ns']
            if rms_delay < 5.0:  # 5ns
                score += 25
            elif rms_delay < 10.0:  # 10ns
                score += 15
            else:
                score += 5

            # 2. LOS ratio score (25 points max)
            los_ratio = evaluation_results['temporal']['los_ratio']
            if los_ratio > 0.7:
                score += 25
            elif los_ratio > 0.5:
                score += 15
            else:
                score += 5

            # 3. Coherence bandwidth score (25 points max)
            coherence_bw = evaluation_results['frequency']['coherence_bandwidth_MHz']
            if coherence_bw > 100:  # 100MHz
                score += 25
            elif coherence_bw > 50:  # 50MHz
                score += 15
            else:
                score += 5

            # 4. SNR score (25 points max)
            snr_db = evaluation_results['link_budget']['estimated_snr_db']
            if snr_db > 20:
                score += 25
            elif snr_db > 10:
                score += 15
            else:
                score += 5

        except (KeyError, TypeError) as e:
            print(f"Warning: Could not calculate complete quality score due to: {e}")
            # Return partial score based on available data
            pass

        return min(score, max_score)

    def comprehensive_cir_evaluation(self, time_resolution=1e-9):
        """
        Perform comprehensive CIR evaluation

        Args:
            time_resolution (float): Time resolution for CIR calculation

        Returns:
            dict: Dictionary containing all evaluation results
        """
        print("=== Performing Comprehensive CIR Evaluation ===")

        results = {}

        try:
            # 1. Data quality validation (use pre-computed stats)
            results['data_quality'] = self.validation_stats

            # 2. Temporal characteristics evaluation
            results['temporal'] = self.evaluate_cir_temporal(time_resolution)

            # 3. Multipath component analysis
            results['multipath'] = self.analyze_multipath_components()

            # 4. Angular distribution evaluation
            results['angular'] = self.evaluate_angular_distribution()

            # 5. Frequency domain analysis
            coherence_bw_hz = self.calculate_coherence_bandwidth(time_resolution)
            results['frequency'] = {
                'coherence_bandwidth_Hz': coherence_bw_hz,
                'coherence_bandwidth_MHz': coherence_bw_hz / 1e6,
                'time_resolution_ns': time_resolution * 1e9
            }

            # 6. Link budget analysis
            results['link_budget'] = self.evaluate_link_budget()

            # 7. Overall quality score
            results['quality_score'] = self.calculate_quality_score(results)

            # 8. Summary statistics
            valid_paths = results['data_quality']['valid_paths'] if 'data_quality' in results else len(self.path_data)
            results['summary'] = {
                'evaluation_timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                'total_paths_collected': len(self.path_data),
                'valid_paths_used': valid_paths,
                'invalid_paths_excluded': len(self.path_data) - valid_paths,
                'data_quality_percentage': (valid_paths / len(self.path_data) * 100) if len(self.path_data) > 0 else 0,
                'cir_time_bins': len(self.cir_discrete) if self.cir_discrete is not None else 0,
                'evaluation_success': True,
                'validation_applied': True,
                'los_criteria_applied': self.los_criteria is not None,
                'power_scaling_limit': self.max_power_display
            }

        except Exception as e:
            print(f"Error during comprehensive evaluation: {e}")
            results['error'] = str(e)
            results['summary'] = {
                'evaluation_timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                'evaluation_success': False,
                'error_message': str(e)
            }

        return results

    def save_cir_data(self, output_path):
        """
        Save CIR data to CSV file

        Args:
            output_path (str): Path to save the CIR data
        """
        if self.cir_discrete is None:
            self.calculate_cir_discrete()

        # Apply power scaling if set
        cir_data_to_save = self.cir_discrete.copy()
        power_scale_factor = 1.0
        if self.max_power_display is not None and np.max(cir_data_to_save) > 0:
            current_max_power = np.max(cir_data_to_save)
            target_max_power = self.max_power_display * 0.9  # 90% of the limit
            power_scale_factor = target_max_power / current_max_power
            cir_data_to_save = cir_data_to_save * power_scale_factor

        # Create DataFrame with CIR data
        cir_df = pd.DataFrame({
            'Time_ns': self.time_axis * 1e9,
            'CIR_Power_W': cir_data_to_save
        })

        # Add metadata as comments
        with open(output_path, 'w') as f:
            f.write("# CIR (Channel Impulse Response) Data\n")
            f.write(f"# Calculated from: {Path(self.csv_file_path).name}\n")
            f.write(f"# Time resolution: {(self.time_axis[1] - self.time_axis[0]) * 1e9:.2f} ns\n")
            f.write(f"# Total time span: {self.time_axis[-1] * 1e9:.2f} ns\n")
            f.write(f"# LED Power: {self.led_total_power_W:.3f} W\n")

            if self.los_criteria is not None:
                f.write("# LOS Criteria Applied:\n")
                f.write(f"# - Reflectance Product > {self.los_criteria['reflectance_threshold']}\n")
                f.write(f"# - Path Length < {self.los_criteria['path_length_threshold']} m\n")

            if self.max_power_display is not None:
                f.write(f"# Power Display Limit: {self.max_power_display:.2e} W\n")
                f.write(f"# Power Scale Factor Applied: {power_scale_factor:.2e}\n")
                f.write(f"# Max Power Scaled to 90% of Limit: {self.max_power_display * 0.9:.2e} W\n")

            # Add channel statistics
            stats = self.calculate_channel_statistics()
            f.write("# Channel Statistics:\n")
            for key, value in stats.items():
                f.write(f"# {key}: {value:.6e}\n")
            f.write("#\n")

        # Append the data
        cir_df.to_csv(output_path, mode='a', index=False)
        print(f"CIR data saved to: {output_path}")

    def save_evaluation_results(self, evaluation_results, output_path):
        """
        Save comprehensive evaluation results to JSON file

        Args:
            evaluation_results (dict): Results from comprehensive evaluation
            output_path (str): Path to save the evaluation results
        """
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        # Convert the results
        json_compatible_results = convert_numpy_types(evaluation_results)

        # Save to JSON file
        with open(output_path, 'w') as f:
            json.dump(json_compatible_results, f, indent=2)

        print(f"Evaluation results saved to: {output_path}")

    def print_evaluation_summary(self, evaluation_results):
        """
        Print a formatted summary of evaluation results

        Args:
            evaluation_results (dict): Results from comprehensive evaluation
        """
        print("\n" + "="*60)
        print("           CIR QUALITY EVALUATION SUMMARY")
        print("="*60)

        # Overall Quality Score
        quality_score = evaluation_results.get('quality_score', 0)
        print(f"\n🎯 OVERALL QUALITY SCORE: {quality_score}/100")

        if quality_score >= 80:
            quality_rating = "EXCELLENT"
        elif quality_score >= 60:
            quality_rating = "GOOD"
        elif quality_score >= 40:
            quality_rating = "FAIR"
        else:
            quality_rating = "POOR"

        print(f"📊 Quality Rating: {quality_rating}")

        # Data Quality
        if 'data_quality' in evaluation_results:
            dq = evaluation_results['data_quality']
            print(f"\n📋 DATA QUALITY VALIDATION:")
            print(f"   • Total Paths Collected: {dq.get('total_paths', 0):,}")
            print(f"   • Valid Paths Used: {dq.get('valid_paths', 0):,} ({dq.get('valid_percentage', 0):.1f}%)")
            print(f"   • Invalid Paths Excluded: {dq.get('total_paths', 0) - dq.get('valid_paths', 0):,}")

            # Show validation issues if any
            invalid_issues = []
            if dq.get('invalid_emission_angles', 0) > 0:
                invalid_issues.append(f"Emission angles >90°: {dq.get('invalid_emission_angles', 0)}")
            if dq.get('invalid_reception_angles', 0) > 0:
                invalid_issues.append(f"Reception angles >90°: {dq.get('invalid_reception_angles', 0)}")
            if dq.get('invalid_reflectivity', 0) > 0:
                invalid_issues.append(f"Invalid reflectivity: {dq.get('invalid_reflectivity', 0)}")
            if dq.get('invalid_distances', 0) > 0:
                invalid_issues.append(f"Invalid distances: {dq.get('invalid_distances', 0)}")
            if dq.get('invalid_finite_values', 0) > 0:
                invalid_issues.append(f"NaN/Infinite values: {dq.get('invalid_finite_values', 0)}")

            if invalid_issues:
                print(f"   ⚠ Validation Issues:")
                for issue in invalid_issues:
                    print(f"     - {issue}")
            else:
                print(f"   ✅ All paths passed validation checks")

        # LOS Criteria Applied
        if self.los_criteria is not None:
            print(f"\n🎯 LOS CRITERIA APPLIED:")
            print(f"   • Reflectance Product > {self.los_criteria['reflectance_threshold']}")
            print(f"   • Path Length < {self.los_criteria['path_length_threshold']} m")

        # Power Display Scaling
        if self.max_power_display is not None:
            print(f"\n📊 POWER DISPLAY SCALING:")
            print(f"   • Power Limit: {self.max_power_display:.2e} W")
            print(f"   • Target Max Power (90% of limit): {self.max_power_display * 0.9:.2e} W")
            print(f"   • All powers scaled proportionally to reach target")

        # Temporal Characteristics
        if 'temporal' in evaluation_results:
            temp = evaluation_results['temporal']
            print(f"\n⏱ TEMPORAL CHARACTERISTICS:")
            print(f"   • RMS Delay Spread: {temp.get('rms_delay_spread_ns', 0):.2f} ns")
            print(f"   • Max Delay Spread: {temp.get('max_delay_spread_ns', 0):.2f} ns")
            print(f"   • LOS Power Ratio: {temp.get('los_ratio', 0):.3f} ({temp.get('los_ratio', 0)*100:.1f}%)")
            print(f"   • Mean Delay: {temp.get('mean_delay_ns', 0):.2f} ns")

        # Multipath Analysis
        if 'multipath' in evaluation_results:
            mp = evaluation_results['multipath']
            print(f"\n🔄 MULTIPATH ANALYSIS:")
            print(f"   • Max Reflections: {mp.get('max_reflections', 0)}")
            print(f"   • Dominant Order: {mp.get('dominant_reflection_order', 0)} reflections")

            # Show power distribution by reflection order
            bounce_groups = mp.get('bounce_groups', {})
            if bounce_groups:
                print(f"   • Power Distribution:")
                for order in sorted(bounce_groups.keys()):
                    group = bounce_groups[order]
                    print(f"     - {order} bounces: {group.get('power_ratio', 0)*100:.1f}% ({group.get('count', 0)} paths)")

        # Angular Distribution
        if 'angular' in evaluation_results:
            ang = evaluation_results['angular']
            print(f"\n📐 ANGULAR DISTRIBUTION:")
            print(f"   • Emission Angle Spread: {ang.get('emission_angle_spread_deg', 0):.1f}°")
            print(f"   • Reception Angle Spread: {ang.get('reception_angle_spread_deg', 0):.1f}°")
            print(f"   • Lambertian Correlation: {ang.get('lambertian_correlation', 0):.3f}")
            print(f"   • Lambertian Order (m): {ang.get('lambertian_order', 0):.1f}")

        # Frequency Domain
        if 'frequency' in evaluation_results:
            freq = evaluation_results['frequency']
            print(f"\n📡 FREQUENCY DOMAIN:")
            print(f"   • Coherence Bandwidth: {freq.get('coherence_bandwidth_MHz', 0):.1f} MHz")
            print(f"   • Time Resolution: {freq.get('time_resolution_ns', 0):.1f} ns")

        # Link Budget
        if 'link_budget' in evaluation_results:
            lb = evaluation_results['link_budget']
            print(f"\n💰 LINK BUDGET:")
            print(f"   • LED Total Power: {self.led_total_power_W:.3f} W")
            print(f"   • Total Received Power: {lb.get('total_received_power_W', 0):.2e} W")
            print(f"   • Received Power (mW): {lb.get('total_received_power_W', 0)*1000:.3f} mW")
            print(f"   • Path Loss: {lb.get('path_loss_db', 0):.1f} dB")
            print(f"   • Estimated SNR: {lb.get('estimated_snr_db', 0):.1f} dB")
            print(f"   • Channel Capacity: {lb.get('estimated_channel_capacity_Mbps', 0):.1f} Mbps")

        # Summary
        if 'summary' in evaluation_results:
            summary = evaluation_results['summary']
            print(f"\n📊 EVALUATION SUMMARY:")
            print(f"   • Timestamp: {summary.get('evaluation_timestamp', 'N/A')}")
            print(f"   • Paths Collected: {summary.get('total_paths_collected', 0):,}")
            print(f"   • Valid Paths Used: {summary.get('valid_paths_used', 0):,}")
            print(f"   • Data Quality: {summary.get('data_quality_percentage', 0):.1f}%")
            print(f"   • CIR Time Bins: {summary.get('cir_time_bins', 0):,}")
            print(f"   • Validation Applied: {'✅' if summary.get('validation_applied', False) else '❌'}")
            print(f"   • LOS Criteria Applied: {'✅' if summary.get('los_criteria_applied', False) else '❌'}")
            print(f"   • Success: {'✅' if summary.get('evaluation_success', False) else '❌'}")

        print("\n" + "="*60)

    def plot_evaluation_results(self, evaluation_results, save_path=None):
        """
        Create comprehensive visualization of CIR evaluation results

        Args:
            evaluation_results (dict): Results from comprehensive evaluation
            save_path (str): Path to save the plots (optional)
        """
        print("Creating evaluation visualizations...")

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with subplots for evaluation results
        fig = plt.figure(figsize=(20, 16))

        # 1. Quality Score Dashboard (Top Left)
        ax1 = plt.subplot(4, 4, (1, 2))
        if 'quality_score' in evaluation_results:
            quality_score = evaluation_results['quality_score']

            # Create a gauge-like visualization
            categories = ['RMS Delay\nSpread', 'LOS Ratio', 'Coherence\nBandwidth', 'SNR']

            # Extract individual scores (assuming 25 points each)
            individual_scores = []

            # RMS delay spread score
            if 'temporal' in evaluation_results:
                rms_delay = evaluation_results['temporal'].get('rms_delay_spread_ns', 0)
                if rms_delay < 5.0:
                    individual_scores.append(25)
                elif rms_delay < 10.0:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # LOS ratio score
            if 'temporal' in evaluation_results:
                los_ratio = evaluation_results['temporal'].get('los_ratio', 0)
                if los_ratio > 0.7:
                    individual_scores.append(25)
                elif los_ratio > 0.5:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # Coherence bandwidth score
            if 'frequency' in evaluation_results:
                coherence_bw = evaluation_results['frequency'].get('coherence_bandwidth_MHz', 0)
                if coherence_bw > 100:
                    individual_scores.append(25)
                elif coherence_bw > 50:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # SNR score
            if 'link_budget' in evaluation_results:
                snr_db = evaluation_results['link_budget'].get('estimated_snr_db', 0)
                if snr_db > 20:
                    individual_scores.append(25)
                elif snr_db > 10:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # Create bar chart
            colors = ['red' if score <= 5 else 'orange' if score <= 15 else 'green' for score in individual_scores]
            bars = ax1.bar(categories, individual_scores, color=colors, alpha=0.7)
            ax1.set_ylim(0, 25)
            ax1.set_ylabel('Score (0-25)')
            ax1.set_title(f'Quality Score Breakdown\nOverall: {quality_score}/100', fontsize=14, fontweight='bold')

            # Add score labels on bars
            for bar, score in zip(bars, individual_scores):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{score}',
                        ha='center', va='bottom', fontweight='bold')

            ax1.grid(True, alpha=0.3)
            # Add subplot number
            ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. Data Quality Validation (Top Right)
        ax2 = plt.subplot(4, 4, (3, 4))
        if 'data_quality' in evaluation_results:
            dq = evaluation_results['data_quality']

            # Create pie chart for data validity
            valid_paths = dq.get('valid_paths', 0)
            invalid_paths = dq.get('total_paths', 0) - valid_paths

            sizes = [valid_paths, invalid_paths]
            labels = ['Valid Paths', 'Invalid Paths']
            colors = ['lightgreen', 'lightcoral']

            if invalid_paths > 0:
                wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            else:
                wedges, texts, autotexts = ax2.pie([1], labels=['All Valid'], colors=['lightgreen'], autopct='%1.0f%%', startangle=90)

            ax2.set_title(f'Data Quality\n{valid_paths:,}/{dq.get("total_paths", 0):,} Paths Valid', fontweight='bold')
            # Add subplot number
            ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. Multipath Power Distribution (Second Row Left)
        ax3 = plt.subplot(4, 4, (5, 6))
        if 'multipath' in evaluation_results:
            mp = evaluation_results['multipath']
            bounce_groups = mp.get('bounce_groups', {})

            if bounce_groups:
                orders = sorted(bounce_groups.keys())
                power_ratios = [bounce_groups[order]['power_ratio'] * 100 for order in orders]
                path_counts = [bounce_groups[order]['count'] for order in orders]

                # Create bar chart for power distribution
                bars = ax3.bar([f'{order} bounces' for order in orders], power_ratios, alpha=0.7, color='skyblue')
                ax3.set_ylabel('Power Ratio (%)')
                title = 'Multipath Power Distribution'
                ax3.set_title(title, fontweight='bold')
                ax3.tick_params(axis='x', rotation=45)

                # Add count labels on bars
                for bar, count in zip(bars, path_counts):
                    height = bar.get_height()
                    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1, f'{count}',
                            ha='center', va='bottom', fontsize=8)

                ax3.grid(True, alpha=0.3)
                # Add subplot number
                ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Angular Distribution (Second Row Right)
        ax4 = plt.subplot(4, 4, (7, 8))
        if 'angular' in evaluation_results:
            ang = evaluation_results['angular']

            # Create radar chart for angular characteristics
            angles = ['Emission\nSpread', 'Reception\nSpread', 'Lambertian\nCorrelation', 'Mean Emission\nAngle']
            values = [
                min(ang.get('emission_angle_spread_deg', 0) / 90 * 100, 100),  # Normalize to 90 degrees
                min(ang.get('reception_angle_spread_deg', 0) / 90 * 100, 100),
                ang.get('lambertian_correlation', 0) * 100,  # Convert to percentage
                min(ang.get('mean_emission_angle_deg', 0) / 45 * 100, 100)  # Normalize to 45 degrees
            ]

            # Create simple bar chart instead of radar for clarity
            bars = ax4.bar(range(len(angles)), values, color=['lightblue', 'lightgreen', 'orange', 'pink'], alpha=0.7)
            ax4.set_xticks(range(len(angles)))
            ax4.set_xticklabels(angles, rotation=45, ha='right')
            ax4.set_ylabel('Normalized Value (%)')
            ax4.set_title('Angular Distribution Metrics', fontweight='bold')
            ax4.set_ylim(0, 100)

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 1, f'{value:.1f}',
                        ha='center', va='bottom', fontsize=8)

            ax4.grid(True, alpha=0.3)
            # Add subplot number
            ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

                # 5. Temporal Characteristics (Third Row Left)
        ax5 = plt.subplot(4, 4, (9, 10))
        if 'temporal' in evaluation_results and self.cir_discrete is not None:
            temp = evaluation_results['temporal']

            # Plot CIR with LOS identification
            time_ns = self.time_axis * 1e9
            cir_display = self.cir_discrete.copy()
            if self.max_power_display is not None and np.max(cir_display) > 0:
                current_max_power = np.max(cir_display)
                target_max_power = self.max_power_display * 0.9  # 90% of the limit
                power_scale_factor = target_max_power / current_max_power
                cir_display = cir_display * power_scale_factor

            ax5.plot(time_ns, cir_display, 'b-', linewidth=1.5, alpha=0.8, label='CIR')

            # Highlight LOS component
            if temp.get('los_power_W', 0) > 0:
                max_idx = np.argmax(cir_display)
                ax5.axvline(time_ns[max_idx], color='red', linestyle='--', linewidth=2, label='LOS Component')
                ax5.scatter(time_ns[max_idx], cir_display[max_idx], color='red', s=100, zorder=5)

            ax5.set_xlabel('Time Delay (ns)')
            ax5.set_ylabel('Received Power (W)')
            title = f'Temporal Analysis\nRMS Delay Spread: {temp.get("rms_delay_spread_ns", 0):.2f} ns'
            ax5.set_title(title, fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            # Add subplot number
            ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 6. Frequency Response (Third Row Right)
        ax6 = plt.subplot(4, 4, (11, 12))
        if 'frequency' in evaluation_results and self.cir_discrete is not None:
            freq_results = evaluation_results['frequency']

            # Calculate and plot frequency response
            freq_response = np.fft.fft(self.cir_discrete)
            freqs = np.fft.fftfreq(len(self.cir_discrete), freq_results.get('time_resolution_ns', 1) * 1e-9)

            # Only plot positive frequencies
            positive_mask = freqs >= 0
            freqs_mhz = freqs[positive_mask] / 1e6  # Convert to MHz
            magnitude_db = 20 * np.log10(np.abs(freq_response[positive_mask]) / np.max(np.abs(freq_response)))

            # Plot up to 1 GHz for visibility
            plot_mask = freqs_mhz <= 1000
            if np.any(plot_mask):
                ax6.plot(freqs_mhz[plot_mask], magnitude_db[plot_mask], 'g-', linewidth=1.5)

                # Mark -3dB bandwidth
                coherence_bw_mhz = freq_results.get('coherence_bandwidth_MHz', 0)
                if coherence_bw_mhz > 0 and coherence_bw_mhz < 1000:
                    ax6.axvline(coherence_bw_mhz, color='red', linestyle='--', linewidth=2,
                               label=f'Coherence BW: {coherence_bw_mhz:.1f} MHz')
                    ax6.axhline(-3, color='red', linestyle=':', alpha=0.5, label='-3dB Line')

                ax6.set_xlabel('Frequency (MHz)')
                ax6.set_ylabel('Magnitude (dB)')
                ax6.set_title('Frequency Response', fontweight='bold')
                ax6.legend()
                ax6.grid(True, alpha=0.3)
                ax6.set_ylim(-40, 5)
                # Add subplot number
                ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 7. Link Budget Analysis (Fourth Row Left)
        ax7 = plt.subplot(4, 4, (13, 14))
        if 'link_budget' in evaluation_results:
            lb = evaluation_results['link_budget']

            # Create performance metrics chart
            metrics = ['Path Loss\n(dB)', 'SNR\n(dB)', 'Capacity\n(Mbps)', 'Received\nPower (dBm)']

            # Convert values for visualization
            path_loss = lb.get('path_loss_db', 0)
            snr = lb.get('estimated_snr_db', 0)
            capacity = lb.get('estimated_channel_capacity_Mbps', 0)
            received_power_dbm = 10 * np.log10(lb.get('total_received_power_W', 1e-12) * 1000)  # Convert to dBm

            values = [path_loss, snr, capacity, received_power_dbm]
            colors = ['red', 'blue', 'green', 'orange']

            bars = ax7.bar(metrics, values, color=colors, alpha=0.7)
            ax7.set_title('Link Budget Metrics', fontweight='bold')
            ax7.set_ylabel('Value')

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                if height >= 0:
                    va = 'bottom'
                    y_pos = height + abs(height) * 0.01
                else:
                    va = 'top'
                    y_pos = height - abs(height) * 0.01

                ax7.text(bar.get_x() + bar.get_width()/2., y_pos, f'{value:.1f}',
                        ha='center', va=va, fontsize=8, fontweight='bold')

            ax7.grid(True, alpha=0.3)
            # Add subplot number
            ax7.text(0.02, 0.02, '(g)', transform=ax7.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 8. Summary Statistics (Fourth Row Right)
        ax8 = plt.subplot(4, 4, (15, 16))
        if 'summary' in evaluation_results:
            summary = evaluation_results['summary']

            # Create text summary
            ax8.axis('off')

            summary_text = f"""
EVALUATION SUMMARY

LED Power: {self.led_total_power_W:.1f} W
Total Paths: {summary.get('total_paths_collected', 0):,}
CIR Time Bins: {summary.get('cir_time_bins', 0):,}
Evaluation Time: {summary.get('evaluation_timestamp', 'N/A')}

FEATURES APPLIED:
"""

            if self.los_criteria is not None:
                summary_text += "✅ LOS Criteria\n"
            else:
                summary_text += "❌ LOS Criteria\n"

            if self.max_power_display is not None:
                summary_text += f"✅ Power Scaling: {self.max_power_display:.2e} W\n"
            else:
                summary_text += "❌ Power Scaling\n"

            summary_text += "\nQUALITY RATING:\n"

            quality_score = evaluation_results.get('quality_score', 0)
            if quality_score >= 80:
                rating = "EXCELLENT ⭐⭐⭐⭐⭐"
                color = 'green'
            elif quality_score >= 60:
                rating = "GOOD ⭐⭐⭐⭐"
                color = 'blue'
            elif quality_score >= 40:
                rating = "FAIR ⭐⭐⭐"
                color = 'orange'
            else:
                rating = "POOR ⭐⭐"
                color = 'red'

            summary_text += f"{rating}\nScore: {quality_score}/100"

            ax8.text(0.1, 0.9, summary_text, transform=ax8.transAxes, fontsize=10,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.8))

            # Add large quality score display
            ax8.text(0.5, 0.3, f"{quality_score}", transform=ax8.transAxes, fontsize=48,
                    horizontalalignment='center', verticalalignment='center',
                    color=color, fontweight='bold')

            ax8.text(0.5, 0.1, "/ 100", transform=ax8.transAxes, fontsize=24,
                    horizontalalignment='center', verticalalignment='center',
                    color='gray', fontweight='bold')
            # Add subplot number
            ax8.text(0.02, 0.02, '(h)', transform=ax8.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation plots saved to: {save_path}")

        plt.show()

def main():
    """
    Main function to run CIR calculation and evaluation for all CSV files
    """
    print("=== CIR Calculator for Visible Light Communication ===")
    print("💡 POWER UNITS: This calculator uses Watts (W) for all internal calculations.")
    print("   Default LED power is set to 1.2W. Energy conservation is enforced.\n")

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

    # Process each CSV file
    for csv_file in csv_files:
        print(f"\n{'='*60}")
        print(f"Processing: {csv_file}")
        print(f"{'='*60}")

        # Create output directory based on CSV filename
        output_dir = current_dir / f"results_{csv_file.stem}"
        output_dir.mkdir(exist_ok=True)
        print(f"Output directory: {output_dir}")

        try:
            # Initialize calculator with LED power of 1.2W
            calculator = CIRCalculator(str(csv_file), led_total_power_W=1.2)

            # Get LOS criteria from user
            los_criteria = calculator.get_los_criteria_from_user()
            if los_criteria is None:
                print("Exiting due to user cancellation...")
                continue
            calculator.los_criteria = los_criteria

            # Get power display scaling limit from user
            power_limit = calculator.get_power_display_limit_from_user()
            if power_limit is None:
                print("Exiting due to user cancellation...")
                continue
            calculator.max_power_display = power_limit

            # Load data
            calculator.load_data()

            # Apply LOS criteria
            calculator.apply_los_criteria()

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

            # Create visualizations (save to output directory)
            print("\nGenerating visualizations...")
            plot_filename = output_dir / f"{csv_file.stem}_CIR_Analysis.png"
            calculator.plot_cir_results(save_path=str(plot_filename))

            # Save CIR data (save to output directory)
            print("\nSaving CIR data...")
            cir_filename = output_dir / f"{csv_file.stem}_CIR_Results.csv"
            calculator.save_cir_data(str(cir_filename))

            # Save evaluation results (save to output directory)
            print("\nSaving evaluation results...")
            evaluation_filename = output_dir / f"{csv_file.stem}_CIR_Evaluation.json"
            calculator.save_evaluation_results(evaluation_results, str(evaluation_filename))

            # Generate evaluation visualizations (save to output directory)
            print("\nGenerating evaluation visualizations...")
            evaluation_plot_filename = output_dir / f"{csv_file.stem}_CIR_Evaluation_Dashboard.png"
            calculator.plot_evaluation_results(evaluation_results, save_path=str(evaluation_plot_filename))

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

        except Exception as e:
            print(f"❌ Error processing {csv_file.name}: {str(e)}")
            continue

    print(f"\n{'='*60}")
    print("ALL FILES PROCESSED")
    print(f"{'='*60}")
    print("Results saved in directories:")
    for csv_file in csv_files:
        output_dir = current_dir / f"results_{csv_file.stem}"
        if output_dir.exists():
            print(f"  - results_{csv_file.stem}/")

if __name__ == "__main__":
    main()
