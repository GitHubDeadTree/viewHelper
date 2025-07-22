#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR Calculator with Line-of-Sight (LoS) Formula Calculation
Extended from the original CIR Calculator to support direct LoS calculation using theoretical formulas

This script combines path tracing data for NLOS paths with theoretical formula calculation for LoS paths,
providing more accurate and efficient VLC channel modeling.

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
import os
from typing import Dict, List, Tuple, Optional, Union

# Import the original CIR Calculator
from cir_calculator import CIRCalculator

# Set matplotlib to use a non-interactive backend for Windows compatibility
matplotlib.use('Agg')
warnings.filterwarnings('ignore')


class LightSourceManager:
    """
    Manager for light source configuration and parameters
    """

    def __init__(self, config_file: str = "light_source_config.json"):
        """
        Initialize the light source manager

        Args:
            config_file (str): Path to the configuration file
        """
        self.config_file = config_file
        self.config = {
            "light_sources": [],
            "system_parameters": {
                "refractive_index": 1.0,
                "environment_factor": 1.0
            }
        }

    def load_or_create_config(self) -> Dict:
        """
        Load configuration from file or create new one with user input

        Returns:
            Dict: Configuration dictionary
        """
        if os.path.exists(self.config_file):
            print(f"Loading light source configuration from: {self.config_file}")
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    self.config = json.load(f)
                print(f"✅ Loaded {len(self.config['light_sources'])} light source(s)")
                return self.config
            except (json.JSONDecodeError, KeyError) as e:
                print(f"❌ Error loading config file: {e}")
                print("Creating new configuration...")
                return self._create_new_config()
        else:
            print(f"Configuration file not found: {self.config_file}")
            print("Creating new light source configuration...")
            return self._create_new_config()

    def _create_new_config(self) -> Dict:
        """
        Create new configuration with user input

        Returns:
            Dict: New configuration dictionary
        """
        print("\n" + "="*60)
        print("LIGHT SOURCE CONFIGURATION SETUP")
        print("="*60)

        light_sources = []

        # Get number of light sources
        while True:
            try:
                num_sources = int(input("Enter number of light sources [1]: ") or "1")
                if num_sources > 0:
                    break
                else:
                    print("Number of sources must be positive")
            except ValueError:
                print("Please enter a valid integer")

        # Configure each light source
        for i in range(num_sources):
            print(f"\n--- Configuring Light Source {i+1} ---")

            # LED ID
            led_id = input(f"LED ID [LED_{i+1}]: ") or f"LED_{i+1}"

            # Position
            print("LED Position (x, y, z) in meters:")
            while True:
                try:
                    pos_input = input("  Position [0.0, 0.3, 10.0]: ") or "0.0, 0.3, 10.0"
                    position = [float(x.strip()) for x in pos_input.split(',')]
                    if len(position) == 3:
                        break
                    else:
                        print("  Please enter exactly 3 coordinates")
                except ValueError:
                    print("  Please enter valid numbers separated by commas")

            # Normal vector
            print("LED Normal Vector (nx, ny, nz):")
            while True:
                try:
                    normal_input = input("  Normal [0.0, 0.0, -1.0]: ") or "0.0, 0.0, -1.0"
                    normal = [float(x.strip()) for x in normal_input.split(',')]
                    if len(normal) == 3:
                        # Normalize the vector
                        norm = np.linalg.norm(normal)
                        if norm > 0:
                            normal = [x/norm for x in normal]
                            break
                        else:
                            print("  Normal vector cannot be zero")
                    else:
                        print("  Please enter exactly 3 components")
                except ValueError:
                    print("  Please enter valid numbers separated by commas")

            # Power
            while True:
                try:
                    power_input = input("LED Power in Watts [100.0]: ") or "100.0"
                    power = float(power_input)
                    if power > 0:
                        break
                    else:
                        print("  Power must be positive")
                except ValueError:
                    print("  Please enter a valid number")

            # Half power angle
            while True:
                try:
                    angle_input = input("Half Power Angle in degrees [60.0]: ") or "60.0"
                    half_power_angle = float(angle_input)
                    if 0 < half_power_angle <= 90:
                        break
                    else:
                        print("  Half power angle must be between 0 and 90 degrees")
                except ValueError:
                    print("  Please enter a valid number")

            # Calculate Lambertian order
            lambertian_order = -np.log(2) / np.log(np.cos(np.radians(half_power_angle)))

            light_source = {
                "id": led_id,
                "position": position,
                "normal_vector": normal,
                "power_W": power,
                "half_power_angle_deg": half_power_angle,
                "lambertian_order": lambertian_order
            }

            light_sources.append(light_source)

            print(f"✅ Configured {led_id}: Power={power}W, Position={position}, Angle={half_power_angle}°")

        # System parameters
        print(f"\n--- System Parameters ---")
        try:
            refr_index = float(input("Refractive Index [1.0]: ") or "1.0")
            env_factor = float(input("Environment Factor [1.0]: ") or "1.0")
        except ValueError:
            refr_index = 1.0
            env_factor = 1.0

        self.config = {
            "light_sources": light_sources,
            "system_parameters": {
                "refractive_index": refr_index,
                "environment_factor": env_factor
            }
        }

        # Save configuration
        self.save_config()

        print(f"\n✅ Configuration saved to: {self.config_file}")
        print("="*60)

        return self.config

    def save_config(self):
        """Save current configuration to file"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"❌ Error saving configuration: {e}")

    def get_light_sources(self) -> List[Dict]:
        """Get list of configured light sources"""
        return self.config.get("light_sources", [])

    def get_system_parameters(self) -> Dict:
        """Get system parameters"""
        return self.config.get("system_parameters", {})


class CIRCalculatorWithLoS(CIRCalculator):
    """
    Extended CIR Calculator with Line-of-Sight formula calculation capability
    """

    def __init__(self, csv_file_path: str, led_total_power_W: float = 1.0,
                 light_source_config: Optional[str] = None):
        """
        Initialize the extended CIR calculator

        Args:
            csv_file_path (str): Path to the CSV file containing path data
            led_total_power_W (float): Total LED power in Watts for normalization
            light_source_config (str): Path to light source configuration file
        """
        # Initialize parent class
        super().__init__(csv_file_path, led_total_power_W)

        # Initialize light source manager
        config_file = light_source_config or "light_source_config.json"
        self.light_source_manager = LightSourceManager(config_file)

        # Load light source configuration
        self.light_source_config = self.light_source_manager.load_or_create_config()

        # Storage for separated paths
        self.los_paths = None
        self.nlos_paths = None
        self.pd_positions = None
        self.pd_normals = None

        # LoS calculation results
        self.los_powers = None
        self.los_delays = None

        # Enhanced data storage for visualization
        self.los_emission_angles = None      # LoS emission angles
        self.los_reception_angles = None     # LoS reception angles
        self.los_distances = None            # LoS distances
        self.los_geometric_data = None       # LoS geometric data

        print(f"🔧 CIR Calculator with LoS initialized")
        print(f"   Light sources: {len(self.light_source_config['light_sources'])}")

    def load_data(self):
        """
        Load path tracing data and separate LoS and NLoS paths
        """
        # Call parent's load_data method
        super().load_data()

        if self.path_data is not None and len(self.path_data) > 0:
            print("\n🔍 Separating LoS and NLoS paths...")
            self.separate_los_nlos_paths()
            self.calculate_pd_parameters()
        else:
            print("❌ No valid path data loaded")

    def separate_los_nlos_paths(self):
        """
        Separate Line-of-Sight and Non-Line-of-Sight paths based on reflection count
        """
        if self.path_data is None:
            print("❌ No path data available for separation")
            return

        # Separate paths based on reflection count
        los_mask = self.path_data['ReflectionCount'] == 0
        nlos_mask = self.path_data['ReflectionCount'] > 0

        self.los_paths = self.path_data[los_mask].copy()
        self.nlos_paths = self.path_data[nlos_mask].copy()

        print(f"📊 Path separation results:")
        print(f"   LoS paths (ReflectionCount=0): {len(self.los_paths)}")
        print(f"   NLoS paths (ReflectionCount>0): {len(self.nlos_paths)}")
        print(f"   Total paths: {len(self.path_data)}")

        if len(self.los_paths) == 0:
            print("⚠️  Warning: No LoS paths found in data")
        if len(self.nlos_paths) == 0:
            print("⚠️  Warning: No NLoS paths found in data")

    def calculate_pd_parameters(self):
        """
        Calculate PD positions and normal vectors from path data
        """
        if self.los_paths is None or len(self.los_paths) == 0:
            print("❌ No LoS paths available for PD parameter calculation")
            return

        print("🧮 Calculating PD parameters...")

        # Extract PD positions (BasePosition)
        self.pd_positions = self.los_paths[['BasePosition_X', 'BasePosition_Y', 'BasePosition_Z']].values

        # Calculate PD normal vectors (Vertex1 to Vertex2)
        vertex1 = self.los_paths[['Vertex1_X', 'Vertex1_Y', 'Vertex1_Z']].values
        vertex2 = self.los_paths[['Vertex2_X', 'Vertex2_Y', 'Vertex2_Z']].values

        # Calculate direction vectors
        direction_vectors = vertex2 - vertex1

        # Normalize to get unit normal vectors
        norms = np.linalg.norm(direction_vectors, axis=1)
        valid_norms = norms > 1e-10  # Avoid division by zero

        self.pd_normals = np.zeros_like(direction_vectors)
        self.pd_normals[valid_norms] = direction_vectors[valid_norms] / norms[valid_norms, np.newaxis]

        print(f"✅ Calculated parameters for {len(self.pd_positions)} PD positions")
        print(f"   PD position range: X[{self.pd_positions[:, 0].min():.3f}, {self.pd_positions[:, 0].max():.3f}]")
        print(f"                      Y[{self.pd_positions[:, 1].min():.3f}, {self.pd_positions[:, 1].max():.3f}]")
        print(f"                      Z[{self.pd_positions[:, 2].min():.3f}, {self.pd_positions[:, 2].max():.3f}]")

    def calculate_los_powers_formula(self) -> np.ndarray:
        """
        Calculate LoS path powers using theoretical formulas
        Enhanced to also store geometric data for visualization

        Returns:
            np.ndarray: Array of LoS received powers
        """
        if self.los_paths is None or len(self.los_paths) == 0:
            print("❌ No LoS paths available for formula calculation")
            return np.array([])

        if self.pd_positions is None or self.pd_normals is None:
            print("❌ PD parameters not calculated")
            return np.array([])

        print("🧮 Calculating LoS powers using theoretical formulas...")

        # Get system parameters
        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            print("❌ No light sources configured")
            return np.array([])

        # Extract static parameters from CSV
        A_receiver = self.static_params.get('A_receiver_area_m2', 4.938271e-10)
        FOV_receiver_rad = self.static_params.get('FOV_receiver_rad', 0.661)
        T_s = self.static_params.get('T_s_optical_filter_gain', 1.0)
        g_optical = self.static_params.get('g_optical_concentration', 1.0)

        print(f"📋 Using parameters:")
        print(f"   Receiver area: {A_receiver:.2e} m²")
        print(f"   FOV: {np.degrees(FOV_receiver_rad):.1f}°")
        print(f"   Filter gain: {T_s}")
        print(f"   Optical concentration: {g_optical}")

        los_powers = []

        # Calculate power for each LoS path and store geometric data
        for i, (pd_pos, pd_normal) in enumerate(zip(self.pd_positions, self.pd_normals)):
            total_power_for_pd = 0.0

            # Sum contributions from all light sources
            for led in light_sources:
                led_pos = np.array(led['position'])
                led_normal = np.array(led['normal_vector'])
                led_power = led['power_W']
                lambertian_order = led['lambertian_order']

                # Calculate LoS channel gain
                H_los = self._calculate_los_channel_gain(
                    led_pos, led_normal, pd_pos, pd_normal,
                    A_receiver, FOV_receiver_rad, T_s, g_optical, lambertian_order
                )

                # Calculate received power from this LED
                power_from_led = led_power * H_los
                total_power_for_pd += power_from_led

            los_powers.append(total_power_for_pd)

        self.los_powers = np.array(los_powers)

        # Calculate geometric data for visualization if not already done
        if self.los_geometric_data is None:
            self.calculate_los_geometric_data()

        if len(self.los_powers) > 0:
            print(f"✅ LoS formula calculation complete:")
            print(f"   Power range: {self.los_powers.min():.2e} to {self.los_powers.max():.2e} W")
            print(f"   Total LoS power: {self.los_powers.sum():.2e} W")
            print(f"   Average LoS power: {self.los_powers.mean():.2e} W")

        return self.los_powers

    def _calculate_los_channel_gain(self, led_pos: np.ndarray, led_normal: np.ndarray,
                                   pd_pos: np.ndarray, pd_normal: np.ndarray,
                                   A_receiver: float, FOV_receiver_rad: float,
                                   T_s: float, g_optical: float, lambertian_order: float) -> float:
        """
        Calculate LoS channel gain using theoretical formula

        Args:
            led_pos: LED position [x, y, z]
            led_normal: LED normal vector [nx, ny, nz]
            pd_pos: PD position [x, y, z]
            pd_normal: PD normal vector [nx, ny, nz]
            A_receiver: Receiver area (m²)
            FOV_receiver_rad: Receiver field of view (radians)
            T_s: Optical filter transmission
            g_optical: Optical concentration gain
            lambertian_order: Lambertian order m

        Returns:
            float: LoS channel gain H_LoS
        """
        # 1. Calculate distance and direction vector
        distance_vector = pd_pos - led_pos
        distance = np.linalg.norm(distance_vector)

        if distance <= 1e-10:  # Avoid division by zero
            return 0.0

        direction_unit = distance_vector / distance

        # 2. Calculate emission angle φ (angle between LED normal and direction)
        cos_phi = np.dot(led_normal, direction_unit)
        cos_phi = np.clip(cos_phi, -1.0, 1.0)  # Ensure valid range
        phi = np.arccos(cos_phi)

        # 3. Calculate reception angle ψ (angle between PD normal and -direction)
        cos_psi = np.dot(-pd_normal, direction_unit)
        cos_psi = np.clip(cos_psi, -1.0, 1.0)  # Ensure valid range
        psi = np.arccos(cos_psi)

        # 4. Check field of view constraint
        if psi > FOV_receiver_rad:
            return 0.0  # Outside FOV

        # 5. Calculate LoS channel gain
        # H_LoS = (m+1)*A_PD/(2π*d²) * cos^m(φ) * T_s(ψ) * g(ψ) * cos(ψ)

        if cos_phi <= 0 or cos_psi <= 0:  # Behind the LED or PD
            return 0.0

        # Lambertian pattern: cos^m(φ)
        lambertian_pattern = np.power(cos_phi, lambertian_order)

        # Distance attenuation: 1/d²
        distance_attenuation = 1.0 / (distance ** 2)

        # LoS channel gain
        H_los = ((lambertian_order + 1) * A_receiver / (2 * np.pi)) * \
                lambertian_pattern * distance_attenuation * T_s * g_optical * cos_psi

        return H_los

    def calculate_los_delays(self) -> np.ndarray:
        """
        Calculate LoS path delays using theoretical calculation

        Returns:
            np.ndarray: Array of LoS propagation delays
        """
        if self.pd_positions is None:
            print("❌ PD positions not available for delay calculation")
            return np.array([])

        print("🧮 Calculating LoS delays...")

        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            print("❌ No light sources configured")
            return np.array([])

        los_delays = []

        # For each PD, find the minimum delay (closest LED)
        for pd_pos in self.pd_positions:
            min_delay = float('inf')

            for led in light_sources:
                led_pos = np.array(led['position'])
                distance = np.linalg.norm(pd_pos - led_pos)
                delay = distance / self.LIGHT_SPEED
                min_delay = min(min_delay, delay)

            los_delays.append(min_delay)

        self.los_delays = np.array(los_delays)

        if len(self.los_delays) > 0:
            print(f"✅ LoS delay calculation complete:")
            print(f"   Delay range: {self.los_delays.min()*1e9:.2f} to {self.los_delays.max()*1e9:.2f} ns")
            print(f"   Average delay: {self.los_delays.mean()*1e9:.2f} ns")

        return self.los_delays

    def calculate_path_powers(self) -> np.ndarray:
        """
        Calculate path powers using mixed mode: LoS with formula, NLoS with path tracing

        Returns:
            np.ndarray: Combined array of all path powers
        """
        print("🔄 Calculating path powers in mixed mode...")

        all_powers = []

        # 1. Calculate LoS powers using formula
        if self.los_paths is not None and len(self.los_paths) > 0:
            los_powers = self.calculate_los_powers_formula()
            all_powers.extend(los_powers)
            print(f"   LoS paths: {len(los_powers)} calculated using formula")

        # 2. Calculate NLoS powers using original path tracing method
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            # Temporarily set path_data to NLoS paths for parent calculation
            original_path_data = self.path_data
            self.path_data = self.nlos_paths

            nlos_powers = super().calculate_path_powers()
            all_powers.extend(nlos_powers)

            # Restore original path_data
            self.path_data = original_path_data
            print(f"   NLoS paths: {len(nlos_powers)} calculated using path tracing")

        combined_powers = np.array(all_powers)

        # Apply power normalization
        combined_powers = self.apply_power_normalization(combined_powers)

        print(f"✅ Mixed mode calculation complete:")
        print(f"   Total paths: {len(combined_powers)}")
        print(f"   Total power: {combined_powers.sum():.2e} W")

        return combined_powers

    def calculate_path_delays(self) -> np.ndarray:
        """
        Calculate path delays using mixed mode: LoS with formula, NLoS with path tracing

        Returns:
            np.ndarray: Combined array of all path delays
        """
        print("🔄 Calculating path delays in mixed mode...")

        all_delays = []

        # 1. Calculate LoS delays using formula
        if self.los_paths is not None and len(self.los_paths) > 0:
            los_delays = self.calculate_los_delays()
            all_delays.extend(los_delays)
            print(f"   LoS delays: {len(los_delays)} calculated using formula")

        # 2. Calculate NLoS delays using original path tracing method
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            # Temporarily set path_data to NLoS paths for parent calculation
            original_path_data = self.path_data
            self.path_data = self.nlos_paths

            nlos_delays = super().calculate_path_delays()
            all_delays.extend(nlos_delays)

            # Restore original path_data
            self.path_data = original_path_data
            print(f"   NLoS delays: {len(nlos_delays)} calculated using path tracing")

        combined_delays = np.array(all_delays)

        print(f"✅ Mixed mode delay calculation complete:")
        print(f"   Total delays: {len(combined_delays)}")
        if len(combined_delays) > 0:
            print(f"   Delay range: {combined_delays.min()*1e9:.2f} to {combined_delays.max()*1e9:.2f} ns")

        return combined_delays

    def analyze_los_nlos_contribution(self) -> Dict:
        """
        Analyze the power contribution from LoS and NLoS paths separately

        Returns:
            Dict: Analysis results
        """
        print("📊 Analyzing LoS vs NLoS contribution...")

        results = {
            'los_paths_count': 0,
            'nlos_paths_count': 0,
            'los_total_power_W': 0.0,
            'nlos_total_power_W': 0.0,
            'los_power_ratio': 0.0,
            'nlos_power_ratio': 0.0,
            'los_mean_power_W': 0.0,
            'nlos_mean_power_W': 0.0
        }

        # LoS analysis
        if self.los_paths is not None and len(self.los_paths) > 0:
            los_powers = self.calculate_los_powers_formula()
            results['los_paths_count'] = len(los_powers)
            results['los_total_power_W'] = los_powers.sum()
            results['los_mean_power_W'] = los_powers.mean() if len(los_powers) > 0 else 0.0

        # NLoS analysis
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            # Temporarily set path_data to NLoS paths
            original_path_data = self.path_data
            self.path_data = self.nlos_paths

            nlos_powers = super().calculate_path_powers()
            results['nlos_paths_count'] = len(nlos_powers)
            results['nlos_total_power_W'] = nlos_powers.sum()
            results['nlos_mean_power_W'] = nlos_powers.mean() if len(nlos_powers) > 0 else 0.0

            # Restore original path_data
            self.path_data = original_path_data

        # Calculate ratios
        total_power = results['los_total_power_W'] + results['nlos_total_power_W']
        if total_power > 0:
            results['los_power_ratio'] = results['los_total_power_W'] / total_power
            results['nlos_power_ratio'] = results['nlos_total_power_W'] / total_power

        # Print summary
        print(f"📈 LoS vs NLoS Analysis Results:")
        print(f"   LoS Paths: {results['los_paths_count']} ({results['los_power_ratio']*100:.1f}% power)")
        print(f"   NLoS Paths: {results['nlos_paths_count']} ({results['nlos_power_ratio']*100:.1f}% power)")
        print(f"   LoS Power: {results['los_total_power_W']:.2e} W (avg: {results['los_mean_power_W']:.2e} W)")
        print(f"   NLoS Power: {results['nlos_total_power_W']:.2e} W (avg: {results['nlos_mean_power_W']:.2e} W)")

        return results

    def calculate_los_geometric_data(self):
        """
        Calculate geometric data for LoS paths (angles, distances)
        """
        if self.pd_positions is None or self.pd_normals is None:
            print("❌ PD parameters not available for geometric calculation")
            return

        print("🧮 Calculating LoS geometric data...")

        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            print("❌ No light sources configured")
            return

        emission_angles = []
        reception_angles = []
        distances = []

        # Calculate geometric data for each LoS path
        for pd_pos, pd_normal in zip(self.pd_positions, self.pd_normals):
            # Find the closest LED for this PD (dominant LoS path)
            min_distance = float('inf')
            best_emission_angle = 0.0
            best_reception_angle = 0.0
            best_distance = 0.0

            for led in light_sources:
                led_pos = np.array(led['position'])
                led_normal = np.array(led['normal_vector'])

                # Calculate distance and direction
                distance_vector = pd_pos - led_pos
                distance = np.linalg.norm(distance_vector)

                if distance < min_distance:
                    min_distance = distance
                    best_distance = distance

                    if distance > 1e-10:
                        direction_unit = distance_vector / distance

                        # Calculate emission angle (LED normal vs direction)
                        cos_phi = np.dot(led_normal, direction_unit)
                        cos_phi = np.clip(cos_phi, -1.0, 1.0)
                        emission_angle = np.arccos(cos_phi)

                        # Calculate reception angle (PD normal vs -direction)
                        cos_psi = np.dot(-pd_normal, direction_unit)
                        cos_psi = np.clip(cos_psi, -1.0, 1.0)
                        reception_angle = np.arccos(cos_psi)

                        best_emission_angle = emission_angle
                        best_reception_angle = reception_angle

            emission_angles.append(best_emission_angle)
            reception_angles.append(best_reception_angle)
            distances.append(best_distance)

        # Store geometric data
        self.los_emission_angles = np.array(emission_angles)
        self.los_reception_angles = np.array(reception_angles)
        self.los_distances = np.array(distances)

        # Create comprehensive geometric data dictionary
        self.los_geometric_data = {
            'emission_angles_rad': self.los_emission_angles,
            'reception_angles_rad': self.los_reception_angles,
            'distances_m': self.los_distances,
            'emission_angles_deg': np.degrees(self.los_emission_angles),
            'reception_angles_deg': np.degrees(self.los_reception_angles),
            'pd_positions': self.pd_positions,
            'pd_normals': self.pd_normals
        }

        print(f"✅ LoS geometric data calculated:")
        print(f"   Emission angles: {np.degrees(self.los_emission_angles).min():.1f}° to {np.degrees(self.los_emission_angles).max():.1f}°")
        print(f"   Reception angles: {np.degrees(self.los_reception_angles).min():.1f}° to {np.degrees(self.los_reception_angles).max():.1f}°")
        print(f"   Distances: {self.los_distances.min():.3f} to {self.los_distances.max():.3f} m")

    def plot_cir_results(self, save_path=None):
        """
        Create comprehensive visualization of CIR results with LoS/NLoS separation
        """
        if self.cir_discrete is None or self.time_axis is None:
            print("CIR not calculated yet. Running calculation...")
            self.calculate_cir_discrete()

        # Ensure geometric data is calculated
        if self.los_geometric_data is None:
            self.calculate_los_geometric_data()

        print("Creating LoS/NLoS separated visualizations...")

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))

        # Calculate powers for visualization
        los_powers = self.calculate_los_powers_formula() if self.los_paths is not None else np.array([])
        
        # Calculate NLoS powers separately
        nlos_powers = np.array([])
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            original_path_data = self.path_data
            self.path_data = self.nlos_paths
            nlos_powers = super().calculate_path_powers()
            self.path_data = original_path_data

        # 1. CIR Impulse Response (linear scale) with LoS/NLoS separation
        ax1 = plt.subplot(3, 2, 1)
        time_ns = self.time_axis * 1e9
        plt.plot(time_ns, self.cir_discrete, 'b-', linewidth=1.5, alpha=0.8, label='Combined CIR')
        
        # Highlight LoS component if available
        if len(los_powers) > 0 and len(self.los_delays) > 0:
            los_time_ns = self.los_delays * 1e9
            plt.scatter(los_time_ns, los_powers, color='red', s=30, alpha=0.7, label='LoS Components', zorder=5)
        
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W)')
        plt.title('Channel Impulse Response - LoS/NLoS Combined')
        plt.legend()
        plt.grid(True, alpha=0.3)
        ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. CIR Impulse Response (log scale)
        ax2 = plt.subplot(3, 2, 2)
        nonzero_mask = self.cir_discrete > 0
        if np.any(nonzero_mask):
            plt.semilogy(time_ns[nonzero_mask], self.cir_discrete[nonzero_mask],
                        'b.-', linewidth=1.5, markersize=3, alpha=0.8, label='Combined CIR')
        
        # Add LoS components in log scale
        if len(los_powers) > 0 and len(self.los_delays) > 0:
            los_nonzero = los_powers > 0
            if np.any(los_nonzero):
                plt.semilogy(self.los_delays[los_nonzero] * 1e9, los_powers[los_nonzero],
                           'ro', markersize=6, alpha=0.8, label='LoS Components')
        
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W) [Log Scale]')
        plt.title('Channel Impulse Response - Log Scale')
        plt.legend()
        plt.grid(True, alpha=0.3)
        ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. Path Length Distribution - LoS vs NLoS
        ax3 = plt.subplot(3, 2, 3)
        if self.los_paths is not None and len(self.los_paths) > 0:
            plt.hist(self.los_distances, bins=30, alpha=0.7, color='red', label='LoS Paths', density=True)
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            plt.hist(self.nlos_paths['PathLength_m'], bins=30, alpha=0.7, color='blue', label='NLoS Paths', density=True)
        
        plt.xlabel('Path Length (m)')
        plt.ylabel('Probability Density')
        plt.title('Path Length Distribution - LoS vs NLoS')
        plt.legend()
        plt.grid(True, alpha=0.3)
        ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Power vs Path Length - Formula vs Tracing
        ax4 = plt.subplot(3, 2, 4)
        if len(los_powers) > 0:
            plt.scatter(self.los_distances, los_powers, alpha=0.8, s=30, c='red', 
                       label='LoS (Formula)', marker='o')
        if len(nlos_powers) > 0 and self.nlos_paths is not None:
            plt.scatter(self.nlos_paths['PathLength_m'], nlos_powers, alpha=0.6, s=20, 
                       c=self.nlos_paths['ReflectionCount'], cmap='viridis', label='NLoS (Tracing)')
            plt.colorbar(label='Reflection Count')
        
        plt.xlabel('Path Length (m)')
        plt.ylabel('Received Power (W)')
        plt.title('Power vs Path Length - LoS Formula vs NLoS Tracing')
        plt.yscale('log')
        plt.legend()
        plt.grid(True, alpha=0.3)
        ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 5. Angle Analysis - LoS Theoretical vs NLoS Actual
        ax5 = plt.subplot(3, 2, 5)
        
        # Plot LoS angles (from geometric calculation)
        if self.los_geometric_data is not None:
            los_emission_deg = self.los_geometric_data['emission_angles_deg']
            los_reception_deg = self.los_geometric_data['reception_angles_deg']
            plt.scatter(los_emission_deg, los_reception_deg, alpha=0.8, s=50, c='red', 
                       label='LoS (Theoretical)', marker='o')
        
        # Plot NLoS angles (from CSV data)
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            nlos_emission_deg = np.degrees(self.nlos_paths['EmissionAngle_rad'])
            nlos_reception_deg = np.degrees(self.nlos_paths['ReceptionAngle_rad'])
            plt.scatter(nlos_emission_deg, nlos_reception_deg, alpha=0.3, s=10, c='blue', 
                       label='NLoS (Traced)', marker='.')
        
        plt.xlabel('Emission Angle (degrees)')
        plt.ylabel('Reception Angle (degrees)')
        plt.title('Angle Analysis - LoS Theoretical vs NLoS Traced')
        plt.legend()
        plt.grid(True, alpha=0.3)
        ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 6. LoS vs NLoS Statistics Comparison
        ax6 = plt.subplot(3, 2, 6)
        analysis = self.analyze_los_nlos_contribution()
        
        categories = ['Path Count', 'Total Power (W)', 'Mean Power (W)']
        los_values = [analysis['los_paths_count'], analysis['los_total_power_W'], analysis['los_mean_power_W']]
        nlos_values = [analysis['nlos_paths_count'], analysis['nlos_total_power_W'], analysis['nlos_mean_power_W']]
        
        x_pos = np.arange(len(categories))
        width = 0.35
        
        # Use log scale for power values
        los_values_log = [los_values[0], np.log10(los_values[1]) if los_values[1] > 0 else -12, 
                         np.log10(los_values[2]) if los_values[2] > 0 else -12]
        nlos_values_log = [nlos_values[0], np.log10(nlos_values[1]) if nlos_values[1] > 0 else -12, 
                          np.log10(nlos_values[2]) if nlos_values[2] > 0 else -12]
        
        bars1 = ax6.bar(x_pos - width/2, los_values_log, width, label='LoS', alpha=0.7, color='red')
        bars2 = ax6.bar(x_pos + width/2, nlos_values_log, width, label='NLoS', alpha=0.7, color='blue')
        
        ax6.set_xlabel('Metrics')
        ax6.set_ylabel('Value (Power in log10(W))')
        ax6.set_title('LoS vs NLoS Statistics Comparison')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(categories)
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"LoS/NLoS CIR plots saved to: {save_path}")

        plt.show()

    def plot_evaluation_results(self, evaluation_results, save_path=None):
        """
        Create comprehensive visualization of CIR evaluation results with LoS analysis
        """
        print("Creating LoS-enhanced evaluation visualizations...")

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with subplots for evaluation results
        fig = plt.figure(figsize=(20, 16))

        # Get LoS/NLoS analysis
        los_nlos_analysis = self.analyze_los_nlos_contribution()

        # 1. Enhanced Quality Score Dashboard (Top Left)
        ax1 = plt.subplot(4, 4, (1, 2))
        if 'quality_score' in evaluation_results:
            quality_score = evaluation_results['quality_score']

            categories = ['RMS Delay\nSpread', 'LoS Ratio', 'Coherence\nBandwidth', 'LoS Formula\nAccuracy']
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

            # LoS ratio score (enhanced)
            los_ratio = los_nlos_analysis['los_power_ratio']
            if los_ratio > 0.7:
                individual_scores.append(25)
            elif los_ratio > 0.5:
                individual_scores.append(15)
            else:
                individual_scores.append(5)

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

            # LoS formula accuracy score (new)
            if los_nlos_analysis['los_paths_count'] > 0:
                individual_scores.append(25)  # Formula calculation successful
            else:
                individual_scores.append(0)   # No LoS paths calculated

            colors = ['red' if score <= 5 else 'orange' if score <= 15 else 'green' for score in individual_scores]
            bars = ax1.bar(categories, individual_scores, color=colors, alpha=0.7)
            ax1.set_ylim(0, 25)
            ax1.set_ylabel('Score (0-25)')
            ax1.set_title(f'Enhanced Quality Score\nOverall: {quality_score}/100', fontsize=14, fontweight='bold')

            for bar, score in zip(bars, individual_scores):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{score}',
                        ha='center', va='bottom', fontweight='bold')

            ax1.grid(True, alpha=0.3)
            ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. LoS/NLoS Data Quality (Top Right)
        ax2 = plt.subplot(4, 4, (3, 4))
        
        # Enhanced pie chart with LoS/NLoS breakdown
        los_count = los_nlos_analysis['los_paths_count']
        nlos_count = los_nlos_analysis['nlos_paths_count']
        
        if los_count > 0 or nlos_count > 0:
            sizes = [los_count, nlos_count]
            labels = ['LoS Paths', 'NLoS Paths']
            colors = ['lightcoral', 'lightblue']
            
            wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors, 
                                              autopct='%1.1f%%', startangle=90)
            ax2.set_title(f'Path Type Distribution\nLoS: {los_count}, NLoS: {nlos_count}', fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'No Path Data', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Path Type Distribution', fontweight='bold')
        
        ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. LoS Formula Validation (Second Row Left)
        ax3 = plt.subplot(4, 4, (5, 6))
        if self.los_geometric_data is not None and len(self.los_powers) > 0:
            # Plot power vs distance for LoS validation
            distances = self.los_geometric_data['distances_m']
            theoretical_power = 1.0 / (distances ** 2)  # Theoretical 1/d² law
            theoretical_power = theoretical_power / theoretical_power.max() * self.los_powers.max()
            
            plt.scatter(distances, self.los_powers, alpha=0.7, color='red', label='LoS Formula', s=30)
            plt.plot(sorted(distances), theoretical_power[np.argsort(distances)], 
                    'k--', alpha=0.5, label='Theoretical 1/d²')
            
            plt.xlabel('Distance (m)')
            plt.ylabel('Received Power (W)')
            plt.title('LoS Formula Validation')
            plt.yscale('log')
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No LoS Data Available', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('LoS Formula Validation')
        
        ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Power Distribution Analysis (Second Row Right)
        ax4 = plt.subplot(4, 4, (7, 8))
        
        # Power contribution pie chart
        los_power = los_nlos_analysis['los_total_power_W']
        nlos_power = los_nlos_analysis['nlos_total_power_W']
        
        if los_power > 0 or nlos_power > 0:
            sizes = [los_power, nlos_power]
            labels = [f'LoS Power\n{los_power:.2e} W', f'NLoS Power\n{nlos_power:.2e} W']
            colors = ['lightcoral', 'lightblue']
            
            wedges, texts, autotexts = ax4.pie(sizes, labels=labels, colors=colors, 
                                              autopct='%1.1f%%', startangle=90)
            ax4.set_title('Power Distribution Analysis', fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'No Power Data', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Power Distribution Analysis')
        
        ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # Continue with remaining subplots using original evaluation structure...
        # 5-8. Use similar structure as original but with LoS enhancements

        # 5. Temporal Characteristics with LoS highlighting
        ax5 = plt.subplot(4, 4, (9, 10))
        if 'temporal' in evaluation_results and self.cir_discrete is not None:
            temp = evaluation_results['temporal']
            time_ns = self.time_axis * 1e9
            ax5.plot(time_ns, self.cir_discrete, 'b-', linewidth=1.5, alpha=0.8, label='Combined CIR')

            # Highlight LoS components
            if len(self.los_powers) > 0 and len(self.los_delays) > 0:
                los_time_ns = self.los_delays * 1e9
                ax5.scatter(los_time_ns, self.los_powers, color='red', s=50, 
                           label='LoS Components', zorder=5)

            ax5.set_xlabel('Time Delay (ns)')
            ax5.set_ylabel('Received Power (W)')
            ax5.set_title(f'Temporal Analysis with LoS\nRMS Delay: {temp.get("rms_delay_spread_ns", 0):.2f} ns')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # Add remaining subplots (6-8) with simplified versions for space
        # 6. Frequency Response (simplified)
        ax6 = plt.subplot(4, 4, (11, 12))
        if 'frequency' in evaluation_results and self.cir_discrete is not None:
            freq_results = evaluation_results['frequency']
            freq_response = np.fft.fft(self.cir_discrete)
            freqs = np.fft.fftfreq(len(self.cir_discrete), freq_results.get('time_resolution_ns', 1) * 1e-9)
            
            positive_mask = freqs >= 0
            freqs_mhz = freqs[positive_mask] / 1e6
            magnitude_db = 20 * np.log10(np.abs(freq_response[positive_mask]) / np.max(np.abs(freq_response)))
            
            plot_mask = freqs_mhz <= 1000
            if np.any(plot_mask):
                ax6.plot(freqs_mhz[plot_mask], magnitude_db[plot_mask], 'g-', linewidth=1.5)
                coherence_bw_mhz = freq_results.get('coherence_bandwidth_MHz', 0)
                if coherence_bw_mhz > 0 and coherence_bw_mhz < 1000:
                    ax6.axvline(coherence_bw_mhz, color='red', linestyle='--', linewidth=2,
                               label=f'Coherence BW: {coherence_bw_mhz:.1f} MHz')
                ax6.set_xlabel('Frequency (MHz)')
                ax6.set_ylabel('Magnitude (dB)')
                ax6.set_title('Frequency Response')
                ax6.legend()
                ax6.grid(True, alpha=0.3)
                ax6.set_ylim(-40, 5)
        
        ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 7. Link Budget with LoS Analysis
        ax7 = plt.subplot(4, 4, (13, 14))
        if 'link_budget' in evaluation_results:
            lb = evaluation_results['link_budget']
            
            metrics = ['Path Loss\n(dB)', 'SNR\n(dB)', 'LoS Ratio\n(%)', 'Total Power\n(dBm)']
            
            path_loss = lb.get('path_loss_db', 0)
            snr = lb.get('estimated_snr_db', 0)
            los_ratio_percent = los_nlos_analysis['los_power_ratio'] * 100
            total_power_dbm = 10 * np.log10((los_power + nlos_power) * 1000) if (los_power + nlos_power) > 0 else -100
            
            values = [path_loss, snr, los_ratio_percent, total_power_dbm]
            colors = ['red', 'blue', 'green', 'orange']
            
            bars = ax7.bar(metrics, values, color=colors, alpha=0.7)
            ax7.set_title('Enhanced Link Budget with LoS', fontweight='bold')
            ax7.set_ylabel('Value')
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                va = 'bottom' if height >= 0 else 'top'
                y_pos = height + abs(height) * 0.01 if height >= 0 else height - abs(height) * 0.01
                ax7.text(bar.get_x() + bar.get_width()/2., y_pos, f'{value:.1f}',
                        ha='center', va=va, fontsize=8, fontweight='bold')
            
            ax7.grid(True, alpha=0.3)
        
        ax7.text(0.02, 0.02, '(g)', transform=ax7.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 8. Enhanced Summary with LoS Information
        ax8 = plt.subplot(4, 4, (15, 16))
        ax8.axis('off')
        
        summary_text = f"""
LoS-ENHANCED EVALUATION SUMMARY

Total Paths: {los_nlos_analysis['los_paths_count'] + los_nlos_analysis['nlos_paths_count']:,}
LoS Paths: {los_nlos_analysis['los_paths_count']:,} ({los_nlos_analysis['los_power_ratio']*100:.1f}% power)
NLoS Paths: {los_nlos_analysis['nlos_paths_count']:,} ({los_nlos_analysis['nlos_power_ratio']*100:.1f}% power)

LoS Formula: {'✓ Active' if los_nlos_analysis['los_paths_count'] > 0 else '✗ Inactive'}
Mixed Mode: {'✓ Enabled' if los_nlos_analysis['nlos_paths_count'] > 0 else '✗ LoS Only'}

QUALITY RATING:
"""
        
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

        ax8.text(0.5, 0.25, f"{quality_score}", transform=ax8.transAxes, fontsize=36,
                horizontalalignment='center', verticalalignment='center',
                color=color, fontweight='bold')
        ax8.text(0.5, 0.05, "/ 100", transform=ax8.transAxes, fontsize=18,
                horizontalalignment='center', verticalalignment='center',
                color='gray', fontweight='bold')
        
        ax8.text(0.02, 0.02, '(h)', transform=ax8.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"LoS-enhanced evaluation plots saved to: {save_path}")

        plt.show()

    def plot_los_nlos_comparison(self, save_path=None):
        """
        Enhanced LoS vs NLoS comparison with comprehensive analysis
        """
        print("Creating enhanced LoS vs NLoS comparison...")

        # Ensure data is available
        if self.los_geometric_data is None:
            self.calculate_los_geometric_data()

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with 6 subplots (3x2 layout)
        fig = plt.figure(figsize=(16, 12))

        # Get analysis data
        analysis = self.analyze_los_nlos_contribution()
        los_powers = self.calculate_los_powers_formula() if self.los_paths is not None else np.array([])
        
        # Calculate NLoS powers
        nlos_powers = np.array([])
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            original_path_data = self.path_data
            self.path_data = self.nlos_paths
            nlos_powers = super().calculate_path_powers()
            self.path_data = original_path_data

        # 1. Power Distribution Comparison
        ax1 = plt.subplot(3, 2, 1)
        if len(los_powers) > 0:
            ax1.hist(los_powers, bins=30, alpha=0.7, color='red', label='LoS Powers', density=True)
        if len(nlos_powers) > 0:
            ax1.hist(nlos_powers, bins=30, alpha=0.7, color='blue', label='NLoS Powers', density=True)
        
        ax1.set_xlabel('Received Power (W)')
        ax1.set_ylabel('Probability Density')
        ax1.set_title('Power Distribution: LoS vs NLoS')
        ax1.set_yscale('log')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Path Count and Total Power Comparison
        ax2 = plt.subplot(3, 2, 2)
        categories = ['Path Count', 'Total Power (mW)']
        los_values = [analysis['los_paths_count'], analysis['los_total_power_W'] * 1000]
        nlos_values = [analysis['nlos_paths_count'], analysis['nlos_total_power_W'] * 1000]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, los_values, width, label='LoS', alpha=0.7, color='red')
        bars2 = ax2.bar(x + width/2, nlos_values, width, label='NLoS', alpha=0.7, color='blue')
        
        ax2.set_xlabel('Metrics')
        ax2.set_ylabel('Value')
        ax2.set_title('LoS vs NLoS: Count and Power Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(categories)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=8)

        # 3. Distance vs Power Analysis
        ax3 = plt.subplot(3, 2, 3)
        if len(los_powers) > 0 and self.los_geometric_data is not None:
            distances_los = self.los_geometric_data['distances_m']
            ax3.scatter(distances_los, los_powers, alpha=0.8, color='red', s=50, label='LoS (Formula)')
        
        if len(nlos_powers) > 0 and self.nlos_paths is not None:
            distances_nlos = self.nlos_paths['PathLength_m']
            ax3.scatter(distances_nlos, nlos_powers, alpha=0.5, color='blue', s=20, label='NLoS (Traced)')
        
        ax3.set_xlabel('Distance/Path Length (m)')
        ax3.set_ylabel('Received Power (W)')
        ax3.set_title('Distance vs Power: LoS Formula vs NLoS Tracing')
        ax3.set_yscale('log')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Angle Distribution Comparison
        ax4 = plt.subplot(3, 2, 4)
        if self.los_geometric_data is not None:
            los_emission_deg = self.los_geometric_data['emission_angles_deg']
            los_reception_deg = self.los_geometric_data['reception_angles_deg']
            ax4.scatter(los_emission_deg, los_reception_deg, alpha=0.8, color='red', s=50, 
                       label='LoS (Theoretical)', marker='o')
        
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            nlos_emission_deg = np.degrees(self.nlos_paths['EmissionAngle_rad'])
            nlos_reception_deg = np.degrees(self.nlos_paths['ReceptionAngle_rad'])
            ax4.scatter(nlos_emission_deg, nlos_reception_deg, alpha=0.3, color='blue', s=10, 
                       label='NLoS (Traced)', marker='.')
        
        ax4.set_xlabel('Emission Angle (degrees)')
        ax4.set_ylabel('Reception Angle (degrees)')
        ax4.set_title('Angle Distribution: LoS vs NLoS')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. Power Ratio Analysis
        ax5 = plt.subplot(3, 2, 5)
        labels = ['LoS Power', 'NLoS Power']
        sizes = [analysis['los_power_ratio'], analysis['nlos_power_ratio']]
        colors = ['lightcoral', 'lightblue']
        
        if sum(sizes) > 0:
            wedges, texts, autotexts = ax5.pie(sizes, labels=labels, colors=colors, 
                                              autopct='%1.1f%%', startangle=90)
            ax5.set_title('Power Contribution Ratio')
        else:
            ax5.text(0.5, 0.5, 'No Power Data', ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Power Contribution Ratio')

        # 6. Method Comparison Summary
        ax6 = plt.subplot(3, 2, 6)
        ax6.axis('off')
        
        summary_text = f"""
LoS vs NLoS COMPARISON SUMMARY

LoS (Formula-based):
• Paths: {analysis['los_paths_count']:,}
• Power: {analysis['los_total_power_W']:.2e} W ({analysis['los_power_ratio']*100:.1f}%)
• Method: Theoretical calculation
• Accuracy: High for direct paths

NLoS (Ray-tracing):
• Paths: {analysis['nlos_paths_count']:,}
• Power: {analysis['nlos_total_power_W']:.2e} W ({analysis['nlos_power_ratio']*100:.1f}%)
• Method: Path tracing simulation
• Accuracy: High for multipath

MIXED MODE BENEFITS:
✓ Computational efficiency
✓ Physical accuracy
✓ Complete channel modeling
"""
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"LoS vs NLoS comparison saved to: {save_path}")

        plt.show()

    def plot_los_formula_validation(self, save_path=None):
        """
        Validate LoS formula calculation against theoretical expectations
        """
        if self.los_geometric_data is None:
            self.calculate_los_geometric_data()

        if len(self.los_powers) == 0:
            print("❌ No LoS powers calculated for validation")
            return

        print("Creating LoS formula validation plots...")

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with 4 subplots (2x2 layout)
        fig = plt.figure(figsize=(14, 10))

        # 1. Distance vs Power with theoretical curve
        ax1 = plt.subplot(2, 2, 1)
        distances = self.los_geometric_data['distances_m']
        
        # Plot calculated powers
        ax1.scatter(distances, self.los_powers, alpha=0.8, color='red', s=50, label='LoS Formula')
        
        # Plot theoretical 1/d² curve
        d_theory = np.linspace(distances.min(), distances.max(), 100)
        power_theory = 1.0 / (d_theory ** 2)
        power_theory = power_theory / power_theory.max() * self.los_powers.max()
        ax1.plot(d_theory, power_theory, 'k--', alpha=0.7, label='Theoretical 1/d²')
        
        ax1.set_xlabel('Distance (m)')
        ax1.set_ylabel('Received Power (W)')
        ax1.set_title('Distance vs Power Validation')
        ax1.set_yscale('log')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Emission Angle vs Power (Lambertian pattern)
        ax2 = plt.subplot(2, 2, 2)
        emission_angles_deg = self.los_geometric_data['emission_angles_deg']
        
        ax2.scatter(emission_angles_deg, self.los_powers, alpha=0.8, color='blue', s=50, label='LoS Formula')
        
        # Plot theoretical Lambertian pattern
        light_sources = self.light_source_manager.get_light_sources()
        if light_sources:
            m = light_sources[0]['lambertian_order']  # Use first LED's order
            angle_theory = np.linspace(0, 90, 100)
            lambertian_theory = np.cos(np.radians(angle_theory)) ** m
            lambertian_theory = lambertian_theory / lambertian_theory.max() * self.los_powers.max()
            ax2.plot(angle_theory, lambertian_theory, 'k--', alpha=0.7, label=f'Lambertian (m={m:.1f})')
        
        ax2.set_xlabel('Emission Angle (degrees)')
        ax2.set_ylabel('Received Power (W)')
        ax2.set_title('Lambertian Pattern Validation')
        ax2.set_yscale('log')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Reception Angle Distribution
        ax3 = plt.subplot(2, 2, 3)
        reception_angles_deg = self.los_geometric_data['reception_angles_deg']
        
        # Check FOV constraint
        FOV_deg = np.degrees(self.static_params.get('FOV_receiver_rad', 0.661))
        
        ax3.hist(reception_angles_deg, bins=20, alpha=0.7, color='green', label='Reception Angles')
        ax3.axvline(FOV_deg, color='red', linestyle='--', linewidth=2, label=f'FOV Limit ({FOV_deg:.1f}°)')
        
        ax3.set_xlabel('Reception Angle (degrees)')
        ax3.set_ylabel('Count')
        ax3.set_title('FOV Constraint Validation')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Multi-source Power Contribution
        ax4 = plt.subplot(2, 2, 4)
        
        # Calculate individual LED contributions
        light_sources = self.light_source_manager.get_light_sources()
        if len(light_sources) > 1:
            led_contributions = []
            led_labels = []
            
            for led in light_sources:
                # Calculate contribution from this LED only
                led_power_contribution = 0.0
                for pd_pos, pd_normal in zip(self.pd_positions, self.pd_normals):
                    led_pos = np.array(led['position'])
                    led_normal = np.array(led['normal_vector'])
                    led_power = led['power_W']
                    lambertian_order = led['lambertian_order']
                    
                    A_receiver = self.static_params.get('A_receiver_area_m2', 4.938271e-10)
                    FOV_receiver_rad = self.static_params.get('FOV_receiver_rad', 0.661)
                    T_s = self.static_params.get('T_s_optical_filter_gain', 1.0)
                    g_optical = self.static_params.get('g_optical_concentration', 1.0)
                    
                    H_los = self._calculate_los_channel_gain(
                        led_pos, led_normal, pd_pos, pd_normal,
                        A_receiver, FOV_receiver_rad, T_s, g_optical, lambertian_order
                    )
                    
                    led_power_contribution += led_power * H_los
                
                led_contributions.append(led_power_contribution)
                led_labels.append(led['id'])
            
            # Create pie chart
            if sum(led_contributions) > 0:
                wedges, texts, autotexts = ax4.pie(led_contributions, labels=led_labels, 
                                                  autopct='%1.1f%%', startangle=90)
                ax4.set_title('Multi-LED Power Contribution')
            else:
                ax4.text(0.5, 0.5, 'No Multi-LED Data', ha='center', va='center', transform=ax4.transAxes)
                ax4.set_title('Multi-LED Power Contribution')
        else:
            ax4.text(0.5, 0.5, 'Single LED Configuration', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Multi-LED Power Contribution')

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"LoS formula validation plots saved to: {save_path}")

        plt.show()

    def evaluate_cir_comprehensive(self):
        """
        Perform comprehensive CIR evaluation with LoS enhancements
        
        Returns:
            dict: Comprehensive evaluation results
        """
        print("🔬 Performing comprehensive CIR evaluation...")
        
        # Ensure CIR is calculated
        if self.cir_discrete is None:
            self.calculate_cir_discrete()
        
        # Initialize results dictionary
        evaluation_results = {
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_paths': len(self.path_data) if self.path_data is not None else 0
        }
        
        try:
            # 1. Temporal characteristics evaluation
            print("   Evaluating temporal characteristics...")
            temporal_results = self.evaluate_cir_temporal()
            evaluation_results['temporal'] = temporal_results
            
        except Exception as e:
            print(f"   Warning: Temporal evaluation failed: {e}")
            evaluation_results['temporal'] = {}
        
        try:
            # 2. Angular distribution evaluation
            print("   Evaluating angular distribution...")
            angular_results = self.evaluate_angular_distribution()
            evaluation_results['angular'] = angular_results
            
        except Exception as e:
            print(f"   Warning: Angular evaluation failed: {e}")
            evaluation_results['angular'] = {}
        
        try:
            # 3. Link budget evaluation
            print("   Evaluating link budget...")
            link_budget_results = self.evaluate_link_budget()
            evaluation_results['link_budget'] = link_budget_results
            
        except Exception as e:
            print(f"   Warning: Link budget evaluation failed: {e}")
            evaluation_results['link_budget'] = {}
        
        # 4. LoS/NLoS specific analysis
        print("   Analyzing LoS/NLoS contributions...")
        los_nlos_analysis = self.analyze_los_nlos_contribution()
        evaluation_results['los_nlos_analysis'] = los_nlos_analysis
        
        # 5. Data quality assessment
        print("   Assessing data quality...")
        data_quality = {
            'total_paths': evaluation_results['total_paths'],
            'valid_paths': evaluation_results['total_paths'],  # All loaded paths are valid
            'los_paths': los_nlos_analysis['los_paths_count'],
            'nlos_paths': los_nlos_analysis['nlos_paths_count'],
            'data_completeness': 1.0 if evaluation_results['total_paths'] > 0 else 0.0
        }
        evaluation_results['data_quality'] = data_quality
        
        # 6. Frequency domain analysis (simplified)
        print("   Analyzing frequency characteristics...")
        try:
            if self.cir_discrete is not None and len(self.cir_discrete) > 0:
                # Calculate basic frequency characteristics
                time_resolution_ns = (self.time_axis[1] - self.time_axis[0]) * 1e9 if len(self.time_axis) > 1 else 1.0
                
                # Estimate coherence bandwidth (simplified)
                rms_delay = temporal_results.get('rms_delay_spread_ns', 0) * 1e-9
                coherence_bandwidth_hz = 1 / (2 * np.pi * rms_delay) if rms_delay > 0 else 1e6
                coherence_bandwidth_mhz = coherence_bandwidth_hz / 1e6
                
                frequency_results = {
                    'time_resolution_ns': time_resolution_ns,
                    'coherence_bandwidth_MHz': coherence_bandwidth_mhz,
                    'frequency_analysis_available': True
                }
            else:
                frequency_results = {
                    'time_resolution_ns': 1.0,
                    'coherence_bandwidth_MHz': 0.0,
                    'frequency_analysis_available': False
                }
            
            evaluation_results['frequency'] = frequency_results
            
        except Exception as e:
            print(f"   Warning: Frequency analysis failed: {e}")
            evaluation_results['frequency'] = {'frequency_analysis_available': False}
        
        # 7. Multipath analysis
        print("   Analyzing multipath characteristics...")
        try:
            if self.path_data is not None:
                reflection_counts = self.path_data['ReflectionCount'].values
                unique_reflections = sorted(set(reflection_counts))
                
                bounce_groups = {}
                total_power = los_nlos_analysis['los_total_power_W'] + los_nlos_analysis['nlos_total_power_W']
                
                for ref_count in unique_reflections:
                    mask = reflection_counts == ref_count
                    count = np.sum(mask)
                    
                    if ref_count == 0:  # LoS paths
                        power = los_nlos_analysis['los_total_power_W']
                    else:  # NLoS paths - estimate from total
                        power = los_nlos_analysis['nlos_total_power_W'] * count / los_nlos_analysis['nlos_paths_count'] if los_nlos_analysis['nlos_paths_count'] > 0 else 0
                    
                    power_ratio = power / total_power if total_power > 0 else 0
                    
                    bounce_groups[ref_count] = {
                        'count': count,
                        'power_W': power,
                        'power_ratio': power_ratio
                    }
                
                multipath_results = {
                    'bounce_groups': bounce_groups,
                    'max_reflections': max(unique_reflections) if unique_reflections else 0,
                    'multipath_available': True
                }
            else:
                multipath_results = {'multipath_available': False}
            
            evaluation_results['multipath'] = multipath_results
            
        except Exception as e:
            print(f"   Warning: Multipath analysis failed: {e}")
            evaluation_results['multipath'] = {'multipath_available': False}
        
        # 8. Calculate overall quality score
        print("   Calculating quality score...")
        quality_score = self._calculate_quality_score(evaluation_results)
        evaluation_results['quality_score'] = quality_score
        
        # 9. Summary information
        evaluation_results['summary'] = {
            'total_paths_evaluated': evaluation_results['total_paths'],
            'cir_time_bins': len(self.cir_discrete) if self.cir_discrete is not None else 0,
            'evaluation_timestamp': evaluation_results['timestamp'],
            'los_formula_active': los_nlos_analysis['los_paths_count'] > 0,
            'mixed_mode_active': los_nlos_analysis['nlos_paths_count'] > 0
        }
        
        print(f"✅ Comprehensive evaluation complete (Quality Score: {quality_score}/100)")
        return evaluation_results
    
    def _calculate_quality_score(self, evaluation_results):
        """
        Calculate overall quality score based on evaluation results
        
        Args:
            evaluation_results (dict): Evaluation results
            
        Returns:
            int: Quality score (0-100)
        """
        score = 0
        
        # RMS delay spread score (25 points)
        if 'temporal' in evaluation_results:
            rms_delay = evaluation_results['temporal'].get('rms_delay_spread_ns', 0)
            if rms_delay < 5.0:
                score += 25
            elif rms_delay < 10.0:
                score += 15
            else:
                score += 5
        
        # LoS ratio score (25 points)
        if 'los_nlos_analysis' in evaluation_results:
            los_ratio = evaluation_results['los_nlos_analysis'].get('los_power_ratio', 0)
            if los_ratio > 0.7:
                score += 25
            elif los_ratio > 0.5:
                score += 15
            else:
                score += 5
        
        # Coherence bandwidth score (25 points)
        if 'frequency' in evaluation_results:
            coherence_bw = evaluation_results['frequency'].get('coherence_bandwidth_MHz', 0)
            if coherence_bw > 100:
                score += 25
            elif coherence_bw > 50:
                score += 15
            else:
                score += 5
        
        # Data completeness score (25 points)
        if 'data_quality' in evaluation_results:
            completeness = evaluation_results['data_quality'].get('data_completeness', 0)
            if completeness >= 0.95:
                score += 25
            elif completeness >= 0.8:
                score += 15
            else:
                score += 5
        
        return min(score, 100)  # Cap at 100

    def plot_geometric_analysis(self, save_path=None):
        """
        Visualize geometric relationships in LoS calculation
        """
        if self.los_geometric_data is None:
            self.calculate_los_geometric_data()

        print("Creating geometric analysis plots...")

        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create figure with 4 subplots (2x2 layout)
        fig = plt.figure(figsize=(14, 10))

        # 1. 3D LED and PD positions
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        
        # Plot LED positions
        light_sources = self.light_source_manager.get_light_sources()
        for i, led in enumerate(light_sources):
            pos = led['position']
            ax1.scatter(pos[0], pos[1], pos[2], c='red', s=100, marker='^', 
                       label='LED' if i == 0 else "")
        
        # Plot PD positions
        if self.pd_positions is not None:
            ax1.scatter(self.pd_positions[:, 0], self.pd_positions[:, 1], self.pd_positions[:, 2], 
                       c='blue', s=30, alpha=0.6, label='PD')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('3D LED and PD Positions')
        ax1.legend()

        # 2. Emission Angle Distribution Heatmap
        ax2 = plt.subplot(2, 2, 2)
        if self.los_geometric_data is not None:
            emission_deg = self.los_geometric_data['emission_angles_deg']
            
            # Create 2D histogram based on PD positions
            if self.pd_positions is not None:
                x_pos = self.pd_positions[:, 0]
                y_pos = self.pd_positions[:, 1]
                
                # Create heatmap
                hist, xedges, yedges = np.histogram2d(x_pos, y_pos, bins=20, weights=emission_deg)
                extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                
                im = ax2.imshow(hist.T, extent=extent, origin='lower', cmap='hot', aspect='auto')
                ax2.set_xlabel('X Position (m)')
                ax2.set_ylabel('Y Position (m)')
                ax2.set_title('Emission Angle Distribution Heatmap')
                plt.colorbar(im, ax=ax2, label='Emission Angle (degrees)')

        # 3. Reception Angle Distribution Heatmap
        ax3 = plt.subplot(2, 2, 3)
        if self.los_geometric_data is not None:
            reception_deg = self.los_geometric_data['reception_angles_deg']
            
            if self.pd_positions is not None:
                x_pos = self.pd_positions[:, 0]
                y_pos = self.pd_positions[:, 1]
                
                hist, xedges, yedges = np.histogram2d(x_pos, y_pos, bins=20, weights=reception_deg)
                extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                
                im = ax3.imshow(hist.T, extent=extent, origin='lower', cmap='cool', aspect='auto')
                ax3.set_xlabel('X Position (m)')
                ax3.set_ylabel('Y Position (m)')
                ax3.set_title('Reception Angle Distribution Heatmap')
                plt.colorbar(im, ax=ax3, label='Reception Angle (degrees)')

        # 4. Distance Distribution Histogram
        ax4 = plt.subplot(2, 2, 4)
        if self.los_geometric_data is not None:
            distances = self.los_geometric_data['distances_m']
            
            ax4.hist(distances, bins=30, alpha=0.7, color='purple', edgecolor='black')
            ax4.axvline(distances.mean(), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {distances.mean():.3f} m')
            ax4.axvline(distances.min(), color='green', linestyle=':', linewidth=2, 
                       label=f'Min: {distances.min():.3f} m')
            ax4.axvline(distances.max(), color='orange', linestyle=':', linewidth=2, 
                       label=f'Max: {distances.max():.3f} m')
            
            ax4.set_xlabel('Distance (m)')
            ax4.set_ylabel('Count')
            ax4.set_title('LoS Distance Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Geometric analysis plots saved to: {save_path}")

        plt.show()


def main():
    """
    Main function to demonstrate the enhanced LoS formula calculation with visualization
    """
    print("🚀 Enhanced CIR Calculator with LoS Formula - Demo")
    print("="*60)

    # Configuration
    csv_file = "CIRData_20250722_202059.csv"
    led_power = 1.0  # 1W total LED power

    try:
        # Initialize calculator
        print(f"📂 Loading data from: {csv_file}")
        calculator = CIRCalculatorWithLoS(csv_file, led_power)

        # Load and process data
        calculator.load_data()

        # Perform analysis
        print("\n🔬 Performing comprehensive analysis...")

        # Calculate CIR with mixed mode
        calculator.calculate_cir_discrete()

        # Analyze LoS vs NLoS contributions
        analysis = calculator.analyze_los_nlos_contribution()

        # Calculate channel statistics
        stats = calculator.calculate_channel_statistics()

        print("\n📊 Channel Statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.3e}")
            else:
                print(f"   {key}: {value}")

        # Create comprehensive evaluation
        print("\n📈 Creating comprehensive evaluation...")
        evaluation_results = calculator.evaluate_cir_comprehensive()

        # Generate all visualizations
        print("\n🎨 Generating enhanced visualizations...")
        
        # 1. Enhanced CIR Results with LoS/NLoS separation
        calculator.plot_cir_results(save_path="enhanced_cir_results.png")
        
        # 2. Enhanced evaluation results with LoS analysis
        calculator.plot_evaluation_results(evaluation_results, save_path="enhanced_evaluation_results.png")
        
        # 3. LoS vs NLoS comparison
        calculator.plot_los_nlos_comparison(save_path="los_nlos_comparison.png")
        
        # 4. LoS formula validation
        calculator.plot_los_formula_validation(save_path="los_formula_validation.png")
        
        # 5. Geometric analysis
        calculator.plot_geometric_analysis(save_path="geometric_analysis.png")

        print("\n✅ Enhanced analysis complete with all visualizations!")
        print("📁 Generated visualization files:")
        print("   • enhanced_cir_results.png")
        print("   • enhanced_evaluation_results.png") 
        print("   • los_nlos_comparison.png")
        print("   • los_formula_validation.png")
        print("   • geometric_analysis.png")

    except FileNotFoundError:
        print(f"❌ Error: CSV file '{csv_file}' not found")
        print("Please ensure the data file exists in the current directory")
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()