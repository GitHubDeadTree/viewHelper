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

        # Calculate power for each LoS path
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


def main():
    """
    Main function to demonstrate the LoS formula calculation
    """
    print("🚀 CIR Calculator with LoS Formula - Demo")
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

        print("\n✅ Analysis complete!")

    except FileNotFoundError:
        print(f"❌ Error: CSV file '{csv_file}' not found")
        print("Please ensure the data file exists in the current directory")
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()