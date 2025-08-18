#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR Core Calculation Module for Visible Light Communication
Separated from visualization components for better maintainability

This module contains the core CIR calculation functionality including:
- Data loading and validation
- Path power calculations
- CIR computation
- Statistical analysis and evaluation
- Data export capabilities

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
from pathlib import Path
import warnings
import json

warnings.filterwarnings('ignore')

class CIRCalculator:
    """
    Core CIR Calculator for Visible Light Communication systems
    Handles all computation without visualization dependencies
    """

    def __init__(self, csv_file_path, led_total_power_W=1.0, pd_config=None):
        """
        Initialize the CIR calculator with path tracing data

        Args:
            csv_file_path (str): Path to the CSV file containing path data
            led_total_power_W (float): Total LED power in Watts for normalization (default: 1.0W)
            pd_config (dict): Photodetector configuration dictionary (optional)
        """
        self.csv_file_path = csv_file_path
        self.static_params = {}
        self.path_data = None
        self.cir_discrete = None
        self.time_axis = None

        # LED power settings
        self.led_total_power_W = led_total_power_W  # Total LED power in Watts
        self.power_normalization_applied = False

        # PD configuration settings
        self.pd_config = pd_config or {}

        # Physical constants
        self.LIGHT_SPEED = 3e8  # m/s, speed of light in air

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
            print("All paths passed validation checks")

        return valid_data, validation_stats

    def calculate_path_powers(self, normalize: bool = True):
        """
        Calculate the received power for each path using VLC channel model
        Note: Data is already pre-filtered during loading, so no additional validation needed

        Returns:
            numpy.ndarray: Array of received powers for each valid path
        """
        print("Calculating path powers...")

        # Extract parameters from PD configuration or use static parameters as fallback
        if self.pd_config and 'photodetectors' in self.pd_config and len(self.pd_config['photodetectors']) > 0:
            # Use first photodetector configuration
            pd_params = self.pd_config['photodetectors'][0]
            A_receiver = pd_params.get('area_m2', 4.938271e-10)
            T_s = pd_params.get('optical_filter_gain', 1.0)
            g_optical = pd_params.get('optical_concentration', 1.0)
        else:
            # Fallback to static parameters
            A_receiver = self.static_params.get('A_receiver_area_m2', 4.938271e-10)
            T_s = self.static_params.get('T_s_optical_filter_gain', 1.0)
            g_optical = self.static_params.get('g_optical_concentration', 1.0)
        
        # Lambertian order from static parameters (LED property)
        m_lambertian = self.static_params.get('m_led_lambertian_order', 1.0)

        print(f"Using parameters: A={A_receiver:.2e}, m={m_lambertian}, T_s={T_s}, g={g_optical}")

        # Extract path parameters (already validated data)
        distances = self.path_data['PathLength_m'].values
        emission_angles = self.path_data['EmissionAngle_rad'].values
        reception_angles = self.path_data['ReceptionAngle_rad'].values
        reflectance_products = self.path_data['ReflectanceProduct'].values
        emitted_powers = self.path_data['OriginalEmittedPower_W'].values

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

        # Optionally apply power normalization
        if normalize:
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
        dc_gain = total_power / self.path_data['OriginalEmittedPower_W'].sum()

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
        total_emitted_power = self.path_data['OriginalEmittedPower_W'].sum()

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
                'validation_applied': True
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

        # Create DataFrame with CIR data
        cir_df = pd.DataFrame({
            'Time_ns': self.time_axis * 1e9,
            'CIR_Power_W': self.cir_discrete
        })

        # Add metadata as comments
        with open(output_path, 'w') as f:
            f.write("# CIR (Channel Impulse Response) Data\n")
            f.write(f"# Calculated from: {Path(self.csv_file_path).name}\n")
            f.write(f"# Time resolution: {(self.time_axis[1] - self.time_axis[0]) * 1e9:.2f} ns\n")
            f.write(f"# Total time span: {self.time_axis[-1] * 1e9:.2f} ns\n")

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
            print(f"   • Success: {'✅' if summary.get('evaluation_success', False) else '❌'}")

        print("\n" + "="*60)


def get_led_power_from_user():
    """
    Get LED total power from user input with validation and unit conversion

    Returns:
        float: LED power in Watts
    """
    print("\n" + "="*50)
    print("LED POWER CONFIGURATION")
    print("="*50)
    print("Please specify the total LED power for normalization.")
    print("This ensures energy conservation in CIR calculations.")
    print("\nSupported units:")
    print("  • W or w    : Watts")
    print("  • mW or mw  : Milliwatts")
    print("  • Just number: Watts (default)")

    while True:
        try:
            user_input = input(f"\nEnter LED total power (default: 1.0 W): ").strip()

            # Handle empty input (use default)
            if not user_input:
                power_W = 1.0
                print(f"Using default: {power_W} W")
                break

            # Parse unit from input
            user_input_lower = user_input.lower()

            if user_input_lower.endswith('mw'):
                # Milliwatts
                power_value = float(user_input_lower.replace('mw', '').strip())
                power_W = power_value / 1000.0  # Convert mW to W
                print(f"Converted: {power_value} mW → {power_W:.6f} W")

            elif user_input_lower.endswith('w'):
                # Watts
                power_value = float(user_input_lower.replace('w', '').strip())
                power_W = power_value
                print(f"Using: {power_W} W")

            else:
                # No unit specified, assume Watts
                power_W = float(user_input)
                print(f"Using: {power_W} W (assumed Watts)")

            if power_W <= 0:
                print("❌ Error: LED power must be positive. Please try again.")
                continue

            if power_W > 1000:  # > 1kW seems unreasonable for LED
                confirm = input(f"⚠ Warning: {power_W} W seems very high for an LED. Continue? (y/n): ")
                if confirm.lower() not in ['y', 'yes']:
                    continue

            break

        except ValueError:
            print("❌ Error: Invalid input format. Please enter a number followed by optional unit (W/mW).")
            print("Examples: '1.5', '1.5W', '1500mW'")
            continue
        except KeyboardInterrupt:
            print("\n\nOperation cancelled by user.")
            return None

    print(f"✅ LED power set to: {power_W:.6f} W")
    return power_W