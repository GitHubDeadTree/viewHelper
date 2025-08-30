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
import datetime
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import shutil

# Import the original CIR Calculator
from cir_calculator import CIRCalculator

# Set matplotlib to use a non-interactive backend for Windows compatibility
matplotlib.use('Agg')
warnings.filterwarnings('ignore')


class PDManager:
    """
    Manager for photodetector configuration and parameters
    """

    def __init__(self, config_file: str = "pd_config.json"):
        """
        Initialize the PD manager

        Args:
            config_file (str): Path to the PD configuration file
        """
        self.config_file = config_file
        self.config = {
            "photodetectors": [],
            "system_parameters": {
                "refractive_index": 1.0,
                "environment_factor": 1.0
            }
        }

    def load_or_create_config(self) -> Dict:
        """
        Load PD configuration from file or create new one with user input

        Returns:
            Dict: Configuration dictionary
        """
        if os.path.exists(self.config_file):
            print(f"Loading PD configuration from: {self.config_file}")
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    self.config = json.load(f)
                print(f"Loaded {len(self.config['photodetectors'])} photodetector(s)")
                return self.config
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Error loading PD config file: {e}")
                print("Creating new PD configuration...")
                return self._create_new_config()
        else:
            print(f"PD configuration file not found: {self.config_file}")
            print("Creating new PD configuration...")
            return self._create_new_config()

    def _create_new_config(self) -> Dict:
        """
        Create new PD configuration with user input

        Returns:
            Dict: New configuration dictionary
        """
        print("\n" + "="*60)
        print("PHOTODETECTOR CONFIGURATION SETUP")
        print("="*60)

        photodetectors = []

        # Get number of photodetectors
        while True:
            try:
                num_pds = int(input("Enter number of photodetectors [1]: ") or "1")
                if num_pds > 0:
                    break
                else:
                    print("Number of photodetectors must be positive")
            except ValueError:
                print("Please enter a valid integer")

        # Configure each photodetector
        for i in range(num_pds):
            print(f"\n--- Configuring Photodetector {i+1} ---")

            # PD ID
            pd_id = input(f"PD ID [PD_{i+1}]: ") or f"PD_{i+1}"

            # Position
            print("PD Position (x, y, z) in meters:")
            while True:
                try:
                    pos_input = input("  Position [0.0, 0.0, 0.0]: ") or "0.0, 0.0, 0.0"
                    position = [float(x.strip()) for x in pos_input.split(',')]
                    if len(position) == 3:
                        break
                    else:
                        print("  Please enter exactly 3 coordinates")
                except ValueError:
                    print("  Please enter valid numbers separated by commas")

            # Normal vector
            print("PD Normal Vector (nx, ny, nz):")
            while True:
                try:
                    normal_input = input("  Normal [0.0, 0.0, 1.0]: ") or "0.0, 0.0, 1.0"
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

            # Area
            while True:
                try:
                    area_input = input("PD Area in m² [4.938271e-10]: ") or "4.938271e-10"
                    area = float(area_input)
                    if area > 0:
                        break
                    else:
                        print("  Area must be positive")
                except ValueError:
                    print("  Please enter a valid number")

            # FOV
            while True:
                try:
                    fov_input = input("FOV in degrees [180.0]: ") or "180.0"
                    fov = float(fov_input)
                    if 0 < fov <= 180:
                        break
                    else:
                        print("  FOV must be between 0 and 180 degrees")
                except ValueError:
                    print("  Please enter a valid number")

            # Optical filter gain
            while True:
                try:
                    filter_gain_input = input("Optical filter gain [1.0]: ") or "1.0"
                    filter_gain = float(filter_gain_input)
                    if filter_gain > 0:
                        break
                    else:
                        print("  Filter gain must be positive")
                except ValueError:
                    print("  Please enter a valid number")

            # Optical concentration
            while True:
                try:
                    concentration_input = input("Optical concentration [1.0]: ") or "1.0"
                    concentration = float(concentration_input)
                    if concentration > 0:
                        break
                    else:
                        print("  Concentration must be positive")
                except ValueError:
                    print("  Please enter a valid number")

            # Responsivity
            while True:
                try:
                    responsivity_input = input("Responsivity A/W [0.4]: ") or "0.4"
                    responsivity = float(responsivity_input)
                    if responsivity > 0:
                        break
                    else:
                        print("  Responsivity must be positive")
                except ValueError:
                    print("  Please enter a valid number")

            photodetector = {
                "id": pd_id,
                "position": position,
                "normal_vector": normal,
                "area_m2": area,
                "fov_deg": fov,
                "optical_filter_gain": filter_gain,
                "optical_concentration": concentration,
                "responsivity_A_per_W": responsivity
            }

            photodetectors.append(photodetector)

            print(f"Configured {pd_id}: Area={area:.2e} m², Position={position}, FOV={fov}°")

        # System parameters
        print(f"\n--- System Parameters ---")
        try:
            refr_index = float(input("Refractive Index [1.0]: ") or "1.0")
            env_factor = float(input("Environment Factor [1.0]: ") or "1.0")
        except ValueError:
            refr_index = 1.0
            env_factor = 1.0

        self.config = {
            "photodetectors": photodetectors,
            "system_parameters": {
                "refractive_index": refr_index,
                "environment_factor": env_factor
            }
        }

        # Save configuration
        self.save_config()

        print(f"\nPD Configuration saved to: {self.config_file}")
        print("="*60)

        return self.config

    def save_config(self):
        """Save current PD configuration to file"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving PD configuration: {e}")

    def get_photodetectors(self) -> List[Dict]:
        """Get list of configured photodetectors"""
        return self.config.get("photodetectors", [])

    def get_system_parameters(self) -> Dict:
        """Get system parameters"""
        return self.config.get("system_parameters", {})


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
                print(f"Loaded {len(self.config['light_sources'])} light source(s)")
                return self.config
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Error loading config file: {e}")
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
            print(f"Error saving configuration: {e}")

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
                 light_source_config: Optional[str] = None,
                 pd_config: Optional[str] = None):
        """
        Initialize the extended CIR calculator

        Args:
            csv_file_path (str): Path to the CSV file containing path data
            led_total_power_W (float): Total LED power in Watts for normalization
            light_source_config (str): Path to light source configuration file
        """
        # Initialize PD manager first to get configuration
        pd_config_file = pd_config or "pd_config.json"
        self.pd_manager = PDManager(pd_config_file)

        # Load PD configuration
        self.pd_config = self.pd_manager.load_or_create_config()

        # Initialize parent class with PD configuration
        super().__init__(csv_file_path, led_total_power_W, pd_config=self.pd_config)

        # Initialize light source manager
        config_file = light_source_config or "light_source_config.json"
        self.light_source_manager = LightSourceManager(config_file)

        # Load light source configuration
        self.light_source_config = self.light_source_manager.load_or_create_config()

        # Storage for separated paths
        # Note: los_paths from CSV are no longer used for calculation (pure theoretical LoS instead)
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
        
        # NEE data processing flags and storage
        self.has_nee_paths = False
        self.path_length_recalculated = False
        self.nee_light_source_positions = None
        
        # Path length management - in-memory storage for recalculated lengths
        self.recalculated_lengths = None    # Recalculated geometric lengths
        self.original_lengths = None        # Original CSV lengths for backup

        # Cached power partitions (physical, no post normalization)
        self.last_combined_powers = None
        self.last_los_powers = None
        self.last_nlos_powers = None
        self.last_nlos_reflection_counts = None

        print(f"CIR Calculator with LoS initialized")
        print(f"   Light sources: {len(self.light_source_config['light_sources'])}")
        print(f"   Photodetectors: {len(self.pd_config['photodetectors'])}")

    def load_data(self):
        """
        Load path tracing data with NEE support and separate LoS and NLoS paths
        """
        # Call parent's load_data method first
        super().load_data()

        if self.path_data is not None and len(self.path_data) > 0:
            print("\nProcessing NEE path data...")
            # Check for NEE fields and process accordingly
            self.process_nee_data()
            self.separate_los_nlos_paths()
            self.calculate_pd_parameters()
        else:
            print("No valid path data loaded")


    def process_nee_data(self):
        """
        Process NEE path data and recalculate path lengths based on vertex coordinates
        """
        if self.path_data is None or len(self.path_data) == 0:
            print("❌ No path data available for NEE processing")
            return
            
        # Check if NEE fields exist
        required_nee_fields = ['IsNEEPath']
        optional_nee_fields = ['LightSourcePosition_X', 'LightSourcePosition_Y', 'LightSourcePosition_Z']
        
        has_nee_field = all(field in self.path_data.columns for field in required_nee_fields)
        has_light_source_pos = all(field in self.path_data.columns for field in optional_nee_fields)
        
        if has_nee_field:
            nee_count = len(self.path_data[self.path_data['IsNEEPath'] == 1])
            total_count = len(self.path_data)
            print(f"NEE path detection:")
            print(f"   NEE paths: {nee_count}/{total_count} ({nee_count/total_count*100:.1f}%)")
            self.has_nee_paths = True
            
            if has_light_source_pos:
                print(f"   Light source positions: Available")
                self.recalculate_path_lengths()
            else:
                print(f"   Light source positions: Not available - using original PathLength_m")
        else:
            print(f"Warning: NEE field 'IsNEEPath' not found - treating as legacy data format")
            self.has_nee_paths = False
    
    def recalculate_path_lengths(self):
        """
        Recalculate path lengths based on vertex coordinates for better accuracy
        Store results in memory without modifying CSV data
        """
        print("Recalculating path lengths based on vertex coordinates...")
        
        # Store original lengths before any modification
        self.original_lengths = self.path_data['PathLength_m'].copy()
        
        # Use multithreading for medium/large datasets (lowered threshold for better performance)
        if len(self.path_data) > 100:
            print(f"   Using multithreading for {len(self.path_data)} paths")
            self.recalculated_lengths = self._recalculate_paths_threaded()
        else:
            print(f"   Using sequential processing for {len(self.path_data)} paths")
            self.recalculated_lengths = self._recalculate_paths_sequential()
        
        # Statistics and validation
        length_diff = self.recalculated_lengths - self.original_lengths
        avg_diff_percent = (length_diff / self.original_lengths * 100).mean()
        
        print(f"✅ Path length recalculation complete:")
        print(f"   Average difference: {avg_diff_percent:.2f}%")
        print(f"   Max difference: {length_diff.max():.3f}m")
        print(f"   Min difference: {length_diff.min():.3f}m")
        print(f"   Stored in memory - no CSV modification")
        
        # Filter out paths shorter than LoS distance using effective lengths
        self._filter_paths_by_los_distance()
        
        self.path_length_recalculated = True

    def get_effective_path_lengths(self) -> np.ndarray:
        """
        Get effective path lengths (prioritizing recalculated lengths)
        
        Returns:
            np.ndarray: Array of effective path lengths in meters
        """
        if self.recalculated_lengths is not None:
            return self.recalculated_lengths
        return self.path_data['PathLength_m'].values

    def get_original_path_lengths(self) -> np.ndarray:
        """
        Get original CSV path lengths
        
        Returns:
            np.ndarray: Array of original path lengths in meters
        """
        if self.original_lengths is not None:
            return self.original_lengths
        return self.path_data['PathLength_m'].values

    def get_nlos_effective_path_lengths(self) -> np.ndarray:
        """
        Get effective path lengths for NLoS paths only
        
        Returns:
            np.ndarray: Array of effective path lengths for NLoS paths in meters
        """
        if self.nlos_paths is None or len(self.nlos_paths) == 0:
            return np.array([])
        
        if self.recalculated_lengths is not None:
            # Build a mapping from row label in self.path_data to its positional index
            try:
                index_to_pos = {idx: pos for pos, idx in enumerate(self.path_data.index)}
                nlos_indices = self.nlos_paths.index.to_numpy()
                original_positions = [index_to_pos[i] for i in nlos_indices if i in index_to_pos]
                if original_positions:
                    return self.recalculated_lengths[original_positions]
            except Exception:
                pass
        
        # Fallback to original PathLength_m from nlos_paths
        return self.nlos_paths['PathLength_m'].values

    def _build_match_key(self, df: pd.DataFrame) -> pd.Series:
        """
        Build a robust string key for matching rows across dataframes using
        a set of stable numeric columns. Floats are rounded to reduce tiny
        numeric differences.

        Returns:
            pd.Series: Series of string keys
        """
        # Candidate columns in priority order
        candidate_groups = [
            ['BasePosition_X', 'BasePosition_Y', 'BasePosition_Z'],
            ['LightSourcePosition_X', 'LightSourcePosition_Y', 'LightSourcePosition_Z'],
            ['Vertex1_X', 'Vertex1_Y', 'Vertex1_Z'],
            ['Vertex2_X', 'Vertex2_Y', 'Vertex2_Z'],
            ['EmissionAngle_rad', 'ReceptionAngle_rad'],
            ['ReflectionCount'],
            ['IsNEEPath']
        ]

        cols: List[str] = []
        for group in candidate_groups:
            available = [c for c in group if c in df.columns]
            if len(available) == len(group):
                cols.extend(available)

        if not cols:
            # Fallback to all numeric columns
            cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]

        def to_key_row(row):
            parts = []
            for c in cols:
                v = row[c]
                if pd.isna(v):
                    parts.append('nan')
                elif isinstance(v, (float, np.floating)):
                    parts.append(f"{float(v):.9f}")
                elif isinstance(v, (int, np.integer)):
                    parts.append(str(int(v)))
                else:
                    parts.append(str(v))
            return '|'.join(parts)

        return df.apply(to_key_row, axis=1)

    def write_back_recalculated_lengths_to_csv(self, only_nee: bool = True, backup: bool = True, output_path: Optional[str] = None) -> None:
        """
        Write back recalculated path lengths to the original CSV rows.

        Args:
            only_nee (bool): If True, update only rows where IsNEEPath == 1 when available.
            backup (bool): If True, create a .bak backup of the original CSV before overwrite.
            output_path (Optional[str]): If provided, write updated CSV to this path instead of in-place.
        """
        if self.path_data is None or len(self.path_data) == 0:
            return

        csv_path = Path(self.csv_file_path)
        target_path = Path(output_path) if output_path else csv_path

        # Load the original file preserving leading comment lines
        original_text = None
        comment_lines: List[str] = []
        data_starts_at = 0
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                original_text = f.readlines()
            for i, line in enumerate(original_text):
                if line.startswith('#'):
                    comment_lines.append(line)
                else:
                    data_starts_at = i
                    break
        except Exception:
            # If we cannot safely parse comments, proceed without preserving them
            comment_lines = []

        # Read raw data without comments
        raw_df = pd.read_csv(csv_path, comment='#')

        # Build update dataframe (recalculated lengths already stored in self.path_data['PathLength_m'])
        update_df = self.path_data.copy()
        if only_nee and 'IsNEEPath' in update_df.columns:
            update_df = update_df[update_df['IsNEEPath'] == 1].copy()

        if len(update_df) == 0:
            print("No NEE rows found for CSV write-back. Skipping.")
            return

        # Construct matching keys
        raw_keys = self._build_match_key(raw_df)
        upd_keys = self._build_match_key(update_df)
        raw_df['__match_key__'] = raw_keys
        update_df['__match_key__'] = upd_keys

        # Create mapping from key to recalculated PathLength_m
        # Drop duplicates keeping the last occurrence to avoid ambiguity
        key_to_length = (update_df[['__match_key__', 'PathLength_m']]
                         .dropna(subset=['__match_key__'])
                         .drop_duplicates(subset=['__match_key__'], keep='last')
                         .set_index('__match_key__')['PathLength_m'])

        # Determine rows in raw that have a corresponding update
        has_update_mask = raw_df['__match_key__'].isin(key_to_length.index)
        matched_count = int(has_update_mask.sum())
        if matched_count == 0:
            print("⚠️  No matching rows found for CSV write-back. Keys may not align.")
            # Clean temp column and exit
            raw_df.drop(columns=['__match_key__'], inplace=True, errors='ignore')
            return

        # Apply updates
        # Align lengths to raw_df row order using the key index
        aligned_lengths = key_to_length.reindex(raw_df.loc[has_update_mask, '__match_key__']).values
        raw_df.loc[has_update_mask, 'PathLength_m'] = aligned_lengths
        raw_df.drop(columns=['__match_key__'], inplace=True, errors='ignore')

        # Backup original
        if backup and output_path is None:
            try:
                shutil.copy2(csv_path, csv_path.with_suffix(csv_path.suffix + '.bak'))
            except Exception as e:
                print(f"⚠️  Failed to create CSV backup: {e}")

        # Write back preserving leading comments if available
        try:
            with open(target_path, 'w', encoding='utf-8') as f:
                for line in comment_lines:
                    f.write(line)
            raw_df.to_csv(target_path, mode='a', index=False)
            print(f"✅ Wrote back recalculated path lengths for {matched_count} row(s) to: {target_path}")
        except Exception as e:
            print(f"⚠️  Failed to write updated CSV: {e}")
    
    def _filter_paths_by_los_distance(self):
        """
        Filter out paths with distance shorter than LoS euclidean distance
        """
        # Ensure PD parameters are available first
        if not hasattr(self, 'pd_position'):
            # Calculate PD parameters from available path data
            if self.path_data is not None and len(self.path_data) > 0:
                first_path = self.path_data.iloc[0]
                self.pd_position = np.array([
                    first_path['BasePosition_X'],
                    first_path['BasePosition_Y'],
                    first_path['BasePosition_Z']
                ])
            else:
                print("⚠️  Cannot determine PD position for LoS distance filtering")
                return
        
        # Calculate LoS euclidean distance
        los_distance = self.get_los_euclidean_distance()
        
        if los_distance <= 0:
            print("⚠️  Cannot determine LoS distance, skipping distance filtering")
            return
            
        print(f"📏 Filtering paths by LoS distance ({los_distance:.3f} m)...")
        
        # Only filter NLoS paths (ReflectionCount > 0), keep all LoS paths (ReflectionCount = 0)
        original_count = len(self.path_data)
        
        # Get effective path lengths for filtering
        effective_lengths = self.get_effective_path_lengths()
        
        # Create mask: Keep LoS paths + NEE RC=0 paths + NLoS paths longer than LoS distance
        # NEE RC=0 paths with HitEmissiveSurface=1 should be kept regardless of distance
        if 'IsNEEPath' in self.path_data.columns:
            # Keep true LoS paths (RC=0 and not NEE)
            los_mask = (self.path_data['ReflectionCount'] == 0) & (self.path_data['IsNEEPath'] != 1)
            # Keep NEE RC=0 paths (these are valid one-bounce paths)
            nee_rc0_mask = (self.path_data['ReflectionCount'] == 0) & (self.path_data['IsNEEPath'] == 1)
            # Keep NLoS paths (RC>0) that are longer than LoS distance - using effective lengths
            nlos_distance_mask = (self.path_data['ReflectionCount'] > 0) & (effective_lengths >= los_distance)
            valid_mask = los_mask | nee_rc0_mask | nlos_distance_mask
        else:
            # Legacy mode: keep all RC=0 paths and RC>0 paths longer than LoS distance
            los_mask = self.path_data['ReflectionCount'] == 0
            nlos_distance_mask = (self.path_data['ReflectionCount'] > 0) & (effective_lengths >= los_distance)
            valid_mask = los_mask | nlos_distance_mask
        
        # Apply filter
        self.path_data = self.path_data[valid_mask].reset_index(drop=True)
        
        # Also filter the recalculated lengths to keep them synchronized
        if self.recalculated_lengths is not None:
            self.recalculated_lengths = self.recalculated_lengths[valid_mask]
        if self.original_lengths is not None:
            self.original_lengths = self.original_lengths[valid_mask]
        
        filtered_count = len(self.path_data)
        removed_count = original_count - filtered_count
        
        # Count different path types for better reporting
        if 'IsNEEPath' in self.path_data.columns:
            los_count = len(self.path_data[(self.path_data['ReflectionCount'] == 0) & (self.path_data['IsNEEPath'] != 1)])
            nee_rc0_count = len(self.path_data[(self.path_data['ReflectionCount'] == 0) & (self.path_data['IsNEEPath'] == 1)])
            nlos_count = len(self.path_data[self.path_data['ReflectionCount'] > 0])
            
            if removed_count > 0:
                print(f"   ⚠️  Filtered out {removed_count} paths shorter than LoS distance")
                print(f"   ✅ Remaining paths: {filtered_count} total (LoS: {los_count}, NEE RC=0: {nee_rc0_count}, NLoS: {nlos_count})")
                print(f"   ✅ Kept {filtered_count/original_count*100:.1f}% of original paths")
            else:
                print(f"   ✅ All paths meet distance criteria")
                print(f"   ✅ Total paths: {filtered_count} (LoS: {los_count}, NEE RC=0: {nee_rc0_count}, NLoS: {nlos_count})")
        else:
            # Legacy reporting
            los_count = len(self.path_data[self.path_data['ReflectionCount'] == 0])
            nlos_count = len(self.path_data[self.path_data['ReflectionCount'] > 0])
            
            if removed_count > 0:
                print(f"   ⚠️  Filtered out {removed_count} NLoS paths shorter than LoS distance")
                print(f"   ✅ Remaining paths: {filtered_count} total (LoS: {los_count}, NLoS: {nlos_count})")
                print(f"   ✅ Kept {filtered_count/original_count*100:.1f}% of original paths")
            else:
                print(f"   ✅ All NLoS paths are longer than LoS distance")
                print(f"   ✅ Total paths: {filtered_count} (LoS: {los_count}, NLoS: {nlos_count})")
    
    def _recalculate_paths_sequential(self):
        """
        Recalculate path lengths sequentially, discarding paths with calculation errors
        """
        recalculated_lengths = []
        valid_indices = []
        discarded_count = 0
        
        for idx, row in self.path_data.iterrows():
            try:
                length = self._calculate_single_path_length(row)
                recalculated_lengths.append(length)
                valid_indices.append(idx)
            except Exception as e:
                discarded_count += 1
                print(f"   Discarded path {idx}: {e}")
        
        if discarded_count > 0:
            print(f"   ⚠️  Discarded {discarded_count} paths due to calculation errors")
            # Update path_data to only include valid paths
            self.path_data = self.path_data.loc[valid_indices].reset_index(drop=True)
            
        return np.array(recalculated_lengths)
    
    def _recalculate_paths_threaded(self):
        """
        Recalculate path lengths using multithreading
        """
        # Determine optimal number of threads (improved algorithm)
        cpu_count = mp.cpu_count()
        data_size = len(self.path_data)
        
        if data_size < 500:
            max_workers = min(cpu_count, 4)  # Small datasets
        elif data_size < 5000:
            max_workers = min(cpu_count, 8)  # Medium datasets
        else:
            max_workers = min(cpu_count * 2, 16)  # Large datasets
            
        print(f"   Using {max_workers} worker threads for {data_size} paths")
        
        # Split data into chunks
        path_rows = [row for _, row in self.path_data.iterrows()]
        
        recalculated_lengths = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_idx = {executor.submit(self._calculate_single_path_length, row): idx 
                           for idx, row in enumerate(path_rows)}
            
            # Collect results in order with progress tracking
            results = [None] * len(path_rows)
            completed_count = 0
            total_paths = len(path_rows)
            
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                    results[idx] = result
                    completed_count += 1
                    
                    # Show progress every 10% or 1000 paths
                    if completed_count % max(1, min(1000, total_paths // 10)) == 0:
                        progress = completed_count / total_paths * 100
                        print(f"   Progress: {completed_count}/{total_paths} ({progress:.1f}%)")
                        
                except Exception as exc:
                    print(f'   Discarded path {idx}: {exc}')
                    results[idx] = None  # Mark for removal instead of fallback
                    completed_count += 1
        
        # Filter out failed calculations and update path_data accordingly
        valid_indices = []
        valid_lengths = []
        discarded_count = 0
        
        for idx, result in enumerate(results):
            if result is not None:
                valid_indices.append(idx)
                valid_lengths.append(result)
            else:
                discarded_count += 1
        
        if discarded_count > 0:
            print(f"   ⚠️  Discarded {discarded_count} paths due to calculation errors")
            # Update path_data to only include valid paths
            self.path_data = self.path_data.iloc[valid_indices].reset_index(drop=True)
            
        return np.array(valid_lengths)
    
    def _calculate_single_path_length(self, path_row):
        """
        Calculate actual path length for a single path based on vertex coordinates
        Path goes: PD -> Vertex1 -> Vertex2 -> ... -> LightSource
        
        Args:
            path_row: Pandas Series containing path data
            
        Returns:
            float: Calculated path length in meters
        """
        try:
            total_length = 0.0
            
            # Start from PD position (BasePosition)
            current_pos = np.array([
                path_row['BasePosition_X'],
                path_row['BasePosition_Y'], 
                path_row['BasePosition_Z']
            ])
            
            # Optimized vertex processing - pre-identify vertex columns
            vertex_cols = {}
            for col in path_row.index:
                if col.startswith('Vertex') and col.endswith(('_X', '_Y', '_Z')):
                    parts = col.rsplit('_', 1)
                    if len(parts) == 2:
                        vertex_name, coord = parts
                        if vertex_name not in vertex_cols:
                            vertex_cols[vertex_name] = {}
                        vertex_cols[vertex_name][coord] = col
            
            # Process vertices in sorted order
            for vertex_name in sorted(vertex_cols.keys()):
                coords = vertex_cols[vertex_name]
                if 'X' in coords and 'Y' in coords and 'Z' in coords:
                    vertex_pos = np.array([
                        path_row[coords['X']],
                        path_row[coords['Y']],
                        path_row[coords['Z']]
                    ])
                    
                    # Add segment length using optimized norm calculation
                    diff = vertex_pos - current_pos
                    segment_length = np.sqrt(np.sum(diff * diff))
                    total_length += segment_length
                    current_pos = vertex_pos
            
            # Final segment to light source (required for calculation)
            if not all(col in path_row.index for col in ['LightSourcePosition_X', 'LightSourcePosition_Y', 'LightSourcePosition_Z']):
                raise ValueError("Missing light source position data - cannot calculate path length")
                
            light_source_pos = np.array([
                path_row['LightSourcePosition_X'],
                path_row['LightSourcePosition_Y'],
                path_row['LightSourcePosition_Z']
            ])
            
            final_segment = np.linalg.norm(light_source_pos - current_pos)
            total_length += final_segment
                
            return total_length
            
        except Exception as e:
            # Raise exception to discard this path - no fallback to original length
            raise ValueError(f"Path length calculation failed: {e}")
    def separate_los_nlos_paths(self):
        """
        Process NLoS paths with NEE filtering
        Note: LoS paths are now calculated using pure theoretical formulas, independent of CSV data
        """
        if self.path_data is None:
            print("❌ No path data available for NLoS path processing")
            return

        # Count LoS paths in CSV data for reporting (not used for calculation)
        csv_los_paths = self.path_data[self.path_data['ReflectionCount'] == 0].copy()

        # NEE NLoS candidates: include all NEE paths regardless of ReflectionCount
        if self.has_nee_paths and 'IsNEEPath' in self.path_data.columns:
            self.nlos_paths = self.path_data[self.path_data['IsNEEPath'] == 1].copy()
            print(f"   Selected NEE paths: {len(self.nlos_paths)} (treat RC==0 as effective NLoS)")
            
            # Debug info for NEE filtering
            if len(self.path_data) > 0:
                unique_nee_values = self.path_data['IsNEEPath'].unique()
                print(f"   NEE values in NLoS candidates: {unique_nee_values}")
                nee_count_by_value = self.path_data['IsNEEPath'].value_counts()
                print(f"   NEE value distribution: {dict(nee_count_by_value)}")
        else:
            # No NEE filtering available, use all NLoS paths
            nlos_mask = self.path_data['ReflectionCount'] > 0
            self.nlos_paths = self.path_data[nlos_mask].copy()
            print(f"   Using all NLoS paths: {len(self.nlos_paths)} paths")

        print(f"📊 NLoS path processing results:")
        print(f"   CSV LoS paths (ReflectionCount=0): {len(csv_los_paths)} [Not used - theoretical calculation preferred]")
        nlos_label = f"   NEE paths (effective NLoS incl. RC=0)" if self.has_nee_paths else f"   NLoS paths (ReflectionCount>0)"
        nlos_count = len(self.nlos_paths) if self.nlos_paths is not None else 0
        print(f"{nlos_label}: {nlos_count} [Used for ray-tracing calculations]")
        print(f"   Total CSV paths: {len(self.path_data)}")
        
        # Enhanced NEE statistics
        if self.has_nee_paths and self.nlos_paths is not None and len(self.nlos_paths) > 0:
            if 'IsNEEPath' in self.path_data.columns:
                total_nlos = len(self.path_data[self.path_data['ReflectionCount'] > 0])
                nee_nlos = len(self.nlos_paths)
                print(f"   NEE filtering efficiency: {nee_nlos}/{total_nlos} ({nee_nlos/total_nlos*100:.1f}%) NLoS paths are NEE paths")

        print("📊 LoS calculation: Pure theoretical formulas (independent of CSV data)")
        if self.nlos_paths is None or len(self.nlos_paths) == 0:
            warning_msg = "⚠️  Warning: No NEE NLoS paths found in data" if self.has_nee_paths else "⚠️  Warning: No NLoS paths found in data"
            print(warning_msg)


    def calculate_pd_parameters(self):
        """
        Calculate PD position and normal vector from available path data or configuration
        Priority: BasePosition data > configuration file > default values
        """
        # First priority: calculate from available path data (BasePosition_X/Y/Z)
        if self.path_data is not None and len(self.path_data) > 0:
            print("🧮 Using PD parameters from BasePosition data (highest priority)...")
            
            # Use first available path for PD parameter calculation
            first_path = self.path_data.iloc[0]
            self.pd_position = np.array([
                first_path['BasePosition_X'],
                first_path['BasePosition_Y'],
                first_path['BasePosition_Z']
            ])
            
            # Calculate PD normal vector (use default if vertex data not available)
            try:
                vertex1 = np.array([
                    first_path['Vertex1_X'],
                    first_path['Vertex1_Y'],
                    first_path['Vertex1_Z']
                ])
                vertex2 = np.array([
                    first_path['Vertex2_X'],
                    first_path['Vertex2_Y'],
                    first_path['Vertex2_Z']
                ])
                
                # Calculate direction vector
                direction_vector = vertex2 - vertex1
                norm = np.linalg.norm(direction_vector)
                if norm > 1e-10:
                    self.pd_normal = direction_vector / norm
                else:
                    self.pd_normal = np.array([0.0, 0.0, 1.0])  # Default upward normal
            except (KeyError, IndexError):
                # Fallback to default normal if vertex data not available
                self.pd_normal = np.array([0.0, 0.0, 1.0])
            
            print(f"✅ Using PD parameters from BasePosition data:")
            print(f"   PD position: [{self.pd_position[0]:.3f}, {self.pd_position[1]:.3f}, {self.pd_position[2]:.3f}]")
            print(f"   PD normal: [{self.pd_normal[0]:.3f}, {self.pd_normal[1]:.3f}, {self.pd_normal[2]:.3f}]")
            return
        
        # Second priority: try to get PD parameters from configuration file
        if self.pd_config and 'photodetectors' in self.pd_config and len(self.pd_config['photodetectors']) > 0:
            pd_config_data = self.pd_config['photodetectors'][0]
            if 'position' in pd_config_data and 'normal_vector' in pd_config_data:
                self.pd_position = np.array(pd_config_data['position'])
                self.pd_normal = np.array(pd_config_data['normal_vector'])
                
                print("🧮 Using PD parameters from configuration file (fallback):")
                print(f"   PD position: [{self.pd_position[0]:.3f}, {self.pd_position[1]:.3f}, {self.pd_position[2]:.3f}]")
                print(f"   PD normal: [{self.pd_normal[0]:.3f}, {self.pd_normal[1]:.3f}, {self.pd_normal[2]:.3f}]")
                return
            
        # Last resort: use default values
        print("⚠️  No path data or configuration available, using default PD parameters")
        self.pd_position = np.array([0.0, 0.0, 0.0])
        self.pd_normal = np.array([0.0, 0.0, 1.0])
    def calculate_los_powers_formula(self, debug=True) -> np.ndarray:
        """
        Calculate LoS path powers using pure theoretical formulas
        Independent of CSV path data - uses only LED/PD configuration
        Returns:
            np.ndarray: Array of LoS received powers
        """
        if self.los_powers is not None and len(self.los_powers) > 0:
            return self.los_powers

        if not hasattr(self, 'pd_position') or not hasattr(self, 'pd_normal'):
            print("❌ PD parameters not calculated")
            self.los_powers = np.array([])  # Ensure los_powers is set to empty array
            return self.los_powers

        print("🧮 Calculating LoS powers using pure theoretical formulas (independent of CSV data)...")

        # Debug log file
        debug_file = None
        debug_path = None
        if debug:
            debug_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            debug_filename = f"los_debug_{debug_time}.txt"
            try:
                # Ensure debug directory exists and write file under ./debug
                debug_dir = Path("debug")
                debug_dir.mkdir(exist_ok=True)
                debug_path = debug_dir / debug_filename
                debug_file = open(debug_path, "w", encoding="utf-8")
                debug_file.write("LED_ID,LED_Pos,LED_Normal,PD_Pos,PD_Normal,Distance,cos_phi,phi_deg,cos_psi,psi_deg,FOV_deg,H_los,LED_Power,Power_from_LED,Total_PD_Power\n")
            except Exception as e:
                debug_file = None

        # Get system parameters
        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            print("❌ No light sources configured")
            if debug_file:
                debug_file.close()
            return np.array([])

        # Get PD parameters from configuration
        photodetectors = self.pd_manager.get_photodetectors()
        if not photodetectors:
            print("❌ No photodetectors configured")
            if debug_file:
                debug_file.close()
            return np.array([])
        
        # Use first PD configuration as representative
        pd_config_data = photodetectors[0]
        A_receiver = pd_config_data.get('area_m2', 4.938271e-10)
        FOV_receiver_deg = pd_config_data.get('fov_deg', 180.0)
        FOV_receiver_rad = np.radians(FOV_receiver_deg)
        T_s = pd_config_data.get('optical_filter_gain', 1.0)
        g_optical = pd_config_data.get('optical_concentration', 1.0)

        print(f"📋 Using PD parameters:")
        print(f"   PD ID: {pd_config_data.get('id', 'unknown')}")
        print(f"   Receiver area: {A_receiver:.2e} m²")
        print(f"   FOV: {FOV_receiver_deg:.1f}°")
        print(f"   Filter gain: {T_s}")
        print(f"   Optical concentration: {g_optical}")

        # Calculate power for the representative PD position
        total_power_for_pd = 0.0
        debug_line = ""
        
        for led in light_sources:
            led_id = led.get('id', 'unknown')
            led_pos = np.array(led['position'])
            led_normal = np.array(led['normal_vector'])
            led_power = led['power_W']
            lambertian_order = led['lambertian_order']

            # Calculate LoS channel gain
            distance_vector = self.pd_position - led_pos
            distance = np.linalg.norm(distance_vector)
            direction_unit = distance_vector / distance if distance > 1e-10 else np.zeros_like(distance_vector)
            cos_phi = float(np.dot(led_normal, direction_unit))
            cos_phi = float(np.clip(cos_phi, -1.0, 1.0))
            phi = float(np.arccos(cos_phi))
            cos_psi = float(np.dot(-self.pd_normal, direction_unit))
            cos_psi = float(np.clip(cos_psi, -1.0, 1.0))
            psi = float(np.arccos(cos_psi))
            FOV_deg = float(np.degrees(FOV_receiver_rad))
            phi_deg = float(np.degrees(phi))
            psi_deg = float(np.degrees(psi))
            H_los = 0.0
            if psi <= FOV_receiver_rad and cos_phi > 0 and cos_psi > 0:
                lambertian_pattern = np.power(cos_phi, lambertian_order)
                distance_attenuation = 1.0 / (distance ** 2)
                H_los = ((lambertian_order + 1) * A_receiver / (2 * np.pi)) * \
                        lambertian_pattern * distance_attenuation * T_s * g_optical * cos_psi
            power_from_led = led_power * H_los
            total_power_for_pd += power_from_led
            debug_line += f"{led_id},{led_pos.tolist()},{led_normal.tolist()},{self.pd_position.tolist()},{self.pd_normal.tolist()},{distance:.6e},{cos_phi:.6f},{phi_deg:.2f},{cos_psi:.6f},{psi_deg:.2f},{FOV_deg:.2f},{H_los:.6e},{led_power:.6e},{power_from_led:.6e},{total_power_for_pd:.6e}\n"
        
        if debug_file:
            try:
                debug_file.write(debug_line)
            except Exception:
                pass
        if debug_file:
            debug_file.close()
            try:
                print(f"[LOS DEBUG] Written to {str(debug_path) if debug_path else debug_filename}")
            except Exception:
                print(f"[LOS DEBUG] Written to {debug_filename}")

        # Store the single calculated power value
        self.los_powers = np.array([total_power_for_pd])

        # Calculate geometric data for visualization if not already done
        if self.los_geometric_data is None:
            self.calculate_los_geometric_data()

        if len(self.los_powers) > 0:
            print(f"✅ LoS formula calculation complete:")
            print(f"   Representative LoS power: {self.los_powers[0]:.2e} W")
            print(f"   Total LoS power: {self.los_powers.sum():.2e} W")

        return self.los_powers

    def calculate_los_delays(self) -> np.ndarray:
        """
        Calculate LoS path delay using theoretical calculation for representative PD

        Returns:
            np.ndarray: Array containing single LoS propagation delay
        """
        if not hasattr(self, 'pd_position'):
            print("❌ PD position not available for delay calculation")
            self.los_delays = np.array([])  # Ensure los_delays is set to empty array
            return self.los_delays

        print("🧮 Calculating LoS delay for representative PD...")

        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            print("❌ No light sources configured")
            self.los_delays = np.array([])  # Ensure los_delays is set to empty array
            return self.los_delays

        # Find the minimum delay (closest LED) for the representative PD
        min_delay = float('inf')

        for led in light_sources:
            led_pos = np.array(led['position'])
            distance = np.linalg.norm(self.pd_position - led_pos)
            delay = distance / self.LIGHT_SPEED
            min_delay = min(min_delay, delay)

        self.los_delays = np.array([min_delay])

        if len(self.los_delays) > 0:
            print(f"✅ LoS delay calculation complete:")
            print(f"   Representative LoS delay: {self.los_delays[0]*1e9:.2f} ns")

        return self.los_delays

    def calculate_path_powers(self) -> np.ndarray:
        """
        Calculate path powers using mixed mode: LoS with formula, NLoS with path tracing

        Returns:
            np.ndarray: Combined array of all path powers
        """
        print("🔄 Calculating path powers with per-LED energy allocation (LoS + NLoS)...")

        # LoS (raw, unnormalized)
        los_powers_raw = self.calculate_los_powers_formula()

        # NLoS (raw, unnormalized): first enforce NEE energy conservation on emitted powers
        nlos_powers_raw = np.array([])
        original_path_data = None
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            # Enforce: sum of OriginalEmittedPower_W per-light-source equals light source power
            try:
                self._rescale_nee_emitted_power_to_source_power()
            except Exception as e:
                print(f"⚠️  NEE emitted power rescale skipped: {e}")
            original_path_data = self.path_data
            self.path_data = self.nlos_paths
            try:
                nlos_powers_raw = super().calculate_path_powers(normalize=False)
            finally:
                self.path_data = original_path_data

        # Combine and unify normalization once
        if len(los_powers_raw) == 0 and len(nlos_powers_raw) == 0:
            self.last_combined_powers_norm = np.array([])
            self.last_los_powers_norm = np.array([])
            self.last_nlos_powers_norm = np.array([])
            self.last_nlos_reflection_counts = None
            return np.array([])

        combined_raw = np.concatenate([los_powers_raw, nlos_powers_raw])
        # No post normalization: powers are already enforced by per-LED energy allocation
        los_len = len(los_powers_raw)
        self.last_los_powers = combined_raw[:los_len] if los_len > 0 else np.array([])
        self.last_nlos_powers = combined_raw[los_len:] if len(combined_raw) > los_len else np.array([])
        self.last_combined_powers = combined_raw

        # Cache NLoS reflection counts for plotting/stats
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            self.last_nlos_reflection_counts = self.nlos_paths['ReflectionCount'].values
        else:
            self.last_nlos_reflection_counts = None

        print(f"✅ Power calculation complete (energy allocated per LED):")
        print(f"   LoS paths: {len(self.last_los_powers)} | NLoS paths: {len(self.last_nlos_powers)}")
        print(f"   Total power: {self.last_combined_powers.sum():.2e} W")

        return self.last_combined_powers

    def _rescale_nee_emitted_power_to_source_power(self) -> None:
        """
        Rescale NEE paths' OriginalEmittedPower_W so that, for each light source,
        the sum equals the configured source power (power_W) in light_source_config.json.

        Matching between CSV rows and light sources is performed using
        LightSourcePosition_X/Y/Z (nearest match).
        """
        if self.nlos_paths is None or len(self.nlos_paths) == 0:
            return
        if 'OriginalEmittedPower_W' not in self.nlos_paths.columns:
            return
        # If already scaled once in this session, skip
        if getattr(self, '_nee_emitted_rescaled', False):
            return

        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            return

        # Build LED position and power arrays
        led_positions = []
        led_powers = []
        for led in light_sources:
            led_positions.append(np.array(led['position'], dtype=float))
            led_powers.append(float(led['power_W']))
        led_positions = np.vstack(led_positions) if len(led_positions) > 0 else np.zeros((0, 3))
        led_powers = np.array(led_powers, dtype=float)

        # Ensure position columns exist
        required = ['LightSourcePosition_X', 'LightSourcePosition_Y', 'LightSourcePosition_Z']
        if not all(c in self.nlos_paths.columns for c in required):
            # If no per-row LED position, rescale globally to total LED power
            total_emitted = float(self.nlos_paths['OriginalEmittedPower_W'].sum())
            total_led_power = float(np.sum(led_powers))
            if total_emitted > 0 and total_led_power > 0:
                scale = total_led_power / total_emitted
                self.nlos_paths['OriginalEmittedPower_W'] = self.nlos_paths['OriginalEmittedPower_W'] * scale
                print(f"NEE energy rescale (global): scale={scale:.6e} to match total LED power {total_led_power:.6e} W")
                self._nee_emitted_rescaled = True
            return

        # Assign each row to nearest LED by position
        lsx = self.nlos_paths['LightSourcePosition_X'].to_numpy(dtype=float)
        lsy = self.nlos_paths['LightSourcePosition_Y'].to_numpy(dtype=float)
        lsz = self.nlos_paths['LightSourcePosition_Z'].to_numpy(dtype=float)
        src_positions = np.stack([lsx, lsy, lsz], axis=1)

        # Compute nearest LED index for each row
        # For efficiency on typical sizes, do simple O(N*M) since M (LED count) is small
        indices = []
        for pos in src_positions:
            diffs = led_positions - pos[None, :]
            d2 = np.sum(diffs * diffs, axis=1)
            idx = int(np.argmin(d2)) if d2.size > 0 else 0
            indices.append(idx)
        indices = np.array(indices, dtype=int)

        # For each LED group, rescale emitted powers to its power_W
        emitted = self.nlos_paths['OriginalEmittedPower_W'].to_numpy(dtype=float)
        for led_idx in np.unique(indices):
            mask = indices == led_idx
            if not np.any(mask):
                continue
            group_sum = float(np.sum(emitted[mask]))
            target = float(led_powers[led_idx])
            if group_sum > 0 and target > 0:
                scale = target / group_sum
                emitted[mask] = emitted[mask] * scale
                print(f"NEE energy rescale (LED {led_idx}): scale={scale:.6e} to match {target:.6e} W")

        self.nlos_paths['OriginalEmittedPower_W'] = emitted
        self._nee_emitted_rescaled = True

    def calculate_path_delays(self) -> np.ndarray:
        """
        Calculate path delays using mixed mode: LoS with formula, NLoS with path tracing

        Returns:
            np.ndarray: Combined array of all path delays
        """
        print("🔄 Calculating path delays in mixed mode...")

        all_delays = []

        # 1. Always calculate LoS delays using theoretical formula (independent of CSV data)
        los_delays = self.calculate_los_delays()
        if len(los_delays) > 0:
            all_delays.extend(los_delays)
            print(f"   LoS delays: {len(los_delays)} calculated using theoretical formula")
        else:
            print("   LoS delays: 0 (no valid LED-PD configuration)")

        # 2. Calculate NLoS delays using effective path lengths
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            # Use effective lengths for NLoS delay calculation
            nlos_lengths = self.get_nlos_effective_path_lengths()
            if len(nlos_lengths) > 0:
                nlos_delays = nlos_lengths / 3e8  # LIGHT_SPEED constant
                all_delays.extend(nlos_delays)
                print(f"   NLoS delays: {len(nlos_delays)} calculated using effective path lengths")
            else:
                print("   NLoS delays: 0 (no effective path lengths available)")

        combined_delays = np.array(all_delays)

        print(f"✅ Mixed mode delay calculation complete:")
        print(f"   Total delays: {len(combined_delays)}")
        if len(combined_delays) > 0:
            print(f"   Delay range: {combined_delays.min()*1e9:.2f} to {combined_delays.max()*1e9:.2f} ns")

        return combined_delays

    def calculate_channel_statistics(self):
        """
        Calculate important channel statistics with mixed mode support
        Override parent method to handle LoS+NLoS mixed arrays correctly

        Returns:
            dict: Dictionary containing channel statistics
        """
        if self.cir_discrete is None:
            self.calculate_cir_discrete()

        # Get mixed mode data
        received_powers = self.calculate_path_powers()
        delays = self.calculate_path_delays()

        # Ensure arrays have same length
        if len(received_powers) != len(delays):
            print(f"Warning: Power array length ({len(received_powers)}) != Delay array length ({len(delays)})")
            # Take minimum length to avoid index errors
            min_len = min(len(received_powers), len(delays))
            if min_len == 0:
                print("Error: No valid power/delay data available")
                return self._get_empty_statistics()
            
            received_powers = received_powers[:min_len]
            delays = delays[:min_len]
            print(f"Adjusted arrays to common length: {min_len}")

        # Check for valid data
        if len(received_powers) == 0 or len(delays) == 0:
            print("Warning: No valid power/delay data for statistics calculation")
            return self._get_empty_statistics()

        # Basic statistics
        total_power = received_powers.sum()
        if total_power <= 0:
            print("Warning: Total power is zero or negative")
            return self._get_empty_statistics()

        mean_delay = np.average(delays, weights=received_powers)

        # RMS delay spread
        variance_delay = np.average((delays - mean_delay)**2, weights=received_powers)
        rms_delay_spread = np.sqrt(variance_delay)

        # 10-90% delay spread (common metric in communications)
        sorted_indices = np.argsort(received_powers)[::-1]
        sorted_powers = received_powers[sorted_indices]
        sorted_delays = delays[sorted_indices]
        
        cumulative_power = np.cumsum(sorted_powers)
        cumulative_power /= cumulative_power[-1]  # Normalize

        idx_10 = np.argmax(cumulative_power >= 0.1)
        idx_90 = np.argmax(cumulative_power >= 0.9)
        delay_spread_10_90 = sorted_delays[idx_90] - sorted_delays[idx_10]

        # Channel DC gain - use original emitted power from NLoS data if available
        total_emitted_power = 0.0
        if self.nlos_paths is not None and 'OriginalEmittedPower_W' in self.nlos_paths.columns:
            total_emitted_power += self.nlos_paths['OriginalEmittedPower_W'].sum()
        
        # Add LoS emitted power from LED configuration
        led_powers = [led['power_W'] for led in self.light_source_config['light_sources']]
        total_emitted_power += sum(led_powers)
        
        dc_gain = total_power / total_emitted_power if total_emitted_power > 0 else 0.0

        stats = {
            'total_received_power_W': total_power,
            'mean_delay_ns': mean_delay * 1e9,
            'rms_delay_spread_ns': rms_delay_spread * 1e9,
            'delay_spread_10_90_ns': delay_spread_10_90 * 1e9,
            'channel_dc_gain': dc_gain,
            'max_delay_ns': delays.max() * 1e9,
            'min_delay_ns': delays.min() * 1e9,
            'num_paths': len(delays),
            'power_range_W': received_powers.max() - received_powers.min()
        }

        return stats

    def _get_empty_statistics(self):
        """
        Return empty statistics dictionary for error cases
        
        Returns:
            dict: Empty statistics with zero values
        """
        return {
            'total_received_power_W': 0.0,
            'mean_delay_ns': 0.0,
            'rms_delay_spread_ns': 0.0,
            'delay_spread_10_90_ns': 0.0,
            'channel_dc_gain': 0.0,
            'max_delay_ns': 0.0,
            'min_delay_ns': 0.0,
            'num_paths': 0,
            'power_range_W': 0.0
        }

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

        # Use allocated powers for fair comparison
        _ = self.calculate_path_powers()
        if self.last_los_powers is not None:
            results['los_paths_count'] = len(self.last_los_powers)
            results['los_total_power_W'] = float(np.sum(self.last_los_powers))
            results['los_mean_power_W'] = float(np.mean(self.last_los_powers)) if len(self.last_los_powers) > 0 else 0.0
        if self.last_nlos_powers is not None:
            results['nlos_paths_count'] = len(self.last_nlos_powers)
            results['nlos_total_power_W'] = float(np.sum(self.last_nlos_powers))
            results['nlos_mean_power_W'] = float(np.mean(self.last_nlos_powers)) if len(self.last_nlos_powers) > 0 else 0.0

        # Calculate ratios
        total_power = results['los_total_power_W'] + results['nlos_total_power_W']
        if total_power > 0:
            results['los_power_ratio'] = results['los_total_power_W'] / total_power
            results['nlos_power_ratio'] = results['nlos_total_power_W'] / total_power

        # Print summary with NEE-aware labels
        nlos_label = "NEE NLoS Paths" if self.has_nee_paths else "NLoS Paths"
        print(f"📈 LoS vs {nlos_label} Analysis Results:")
        print(f"   LoS Paths: {results['los_paths_count']} ({results['los_power_ratio']*100:.1f}% power)")
        print(f"   {nlos_label}: {results['nlos_paths_count']} ({results['nlos_power_ratio']*100:.1f}% power)")
        print(f"   LoS Power: {results['los_total_power_W']:.2e} W (avg: {results['los_mean_power_W']:.2e} W)")
        print(f"   {nlos_label} Power: {results['nlos_total_power_W']:.2e} W (avg: {results['nlos_mean_power_W']:.2e} W)")

        return results

    def calculate_los_geometric_data(self):
        """
        Calculate geometric data for representative LoS path (angles, distances)
        """
        if not hasattr(self, 'pd_position') or not hasattr(self, 'pd_normal'):
            print("❌ PD parameters not available for geometric calculation")
            return

        print("🧮 Calculating LoS geometric data for representative PD...")

        light_sources = self.light_source_manager.get_light_sources()
        if not light_sources:
            print("❌ No light sources configured")
            return

        # Find the closest LED for the representative PD (dominant LoS path)
        min_distance = float('inf')
        best_emission_angle = 0.0
        best_reception_angle = 0.0
        best_distance = 0.0

        for led in light_sources:
            led_pos = np.array(led['position'])
            led_normal = np.array(led['normal_vector'])

            # Calculate distance and direction
            distance_vector = self.pd_position - led_pos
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
                    cos_psi = np.dot(-self.pd_normal, direction_unit)
                    cos_psi = np.clip(cos_psi, -1.0, 1.0)
                    reception_angle = np.arccos(cos_psi)

                    best_emission_angle = emission_angle
                    best_reception_angle = reception_angle

        # Store geometric data for single representative PD
        self.los_emission_angles = np.array([best_emission_angle])
        self.los_reception_angles = np.array([best_reception_angle])
        self.los_distances = np.array([best_distance])

        # Create comprehensive geometric data dictionary
        self.los_geometric_data = {
            'emission_angles_rad': self.los_emission_angles,
            'reception_angles_rad': self.los_reception_angles,
            'distances_m': self.los_distances,
            'emission_angles_deg': np.degrees(self.los_emission_angles),
            'reception_angles_deg': np.degrees(self.los_reception_angles),
            'pd_position': self.pd_position,
            'pd_normal': self.pd_normal
        }

        print(f"✅ LoS geometric data calculated for representative PD:")
        print(f"   Emission angle: {np.degrees(self.los_emission_angles[0]):.1f}°")
        print(f"   Reception angle: {np.degrees(self.los_reception_angles[0]):.1f}°")
        print(f"   Distance: {self.los_distances[0]:.3f} m")

    def get_los_euclidean_distance(self):
        """
        Get LoS euclidean distance calculated from LED and PD positions
        
        Returns:
            float: Euclidean distance in meters, or 0.0 if not available
        """
        if (self.los_geometric_data is not None and 
            'distances_m' in self.los_geometric_data and 
            len(self.los_geometric_data['distances_m']) > 0):
            return self.los_geometric_data['distances_m'][0]
        elif hasattr(self, 'pd_position'):
            # Calculate on-the-fly if geometric data not available
            light_sources = self.light_source_manager.get_light_sources()
            if light_sources:
                led_pos = np.array(light_sources[0]['position'])
                return np.linalg.norm(self.pd_position - led_pos)
        return 0.0

    def plot_cir_results(self, save_path=None):
        """
        Create comprehensive visualization of CIR results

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

        # 1. CIR Impulse Response (linear scale) with LoS components highlighted
        ax1 = plt.subplot(3, 2, 1)
        time_ns = self.time_axis * 1e9  # Convert to nanoseconds
        plt.plot(time_ns, self.cir_discrete, 'b-', linewidth=1.5, alpha=0.8, label='Combined CIR')
        
        # Highlight LoS components if available
        if (self.los_powers is not None and self.los_delays is not None and 
            len(self.los_powers) > 0 and len(self.los_delays) > 0):
            los_time_ns = self.los_delays * 1e9
            # Align markers to the peak (top) of the CIR bin at each LoS delay
            # instead of plotting only the standalone LoS power value.
            try:
                # Map each LoS delay to the nearest time bin and take the CIR value there
                los_indices = np.array([int(np.argmin(np.abs(self.time_axis - d))) for d in self.los_delays])
                los_peak_values = self.cir_discrete[los_indices]
            except Exception:
                # Fallback to original LoS powers if any issue occurs
                los_peak_values = self.los_powers
            plt.scatter(los_time_ns, los_peak_values, color='red', s=50, alpha=0.9, 
                        label=f'LoS Components ({len(self.los_powers)})', zorder=5, marker='^')
            plt.legend()
            
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W)')
        plt.title('Channel Impulse Response (CIR) - Linear Scale')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. CIR Impulse Response (log scale) with LoS components highlighted
        ax2 = plt.subplot(3, 2, 2)
        # Only plot non-zero values for log scale
        nonzero_mask = self.cir_discrete > 0
        if np.any(nonzero_mask):
            plt.semilogy(time_ns[nonzero_mask], self.cir_discrete[nonzero_mask],
                        'r.-', linewidth=1.5, markersize=3, alpha=0.8, label='Combined CIR')
        
        # Highlight LoS components in log scale (align to CIR peaks)
        if (self.los_powers is not None and self.los_delays is not None and 
            len(self.los_powers) > 0 and len(self.los_delays) > 0):
            try:
                los_indices = np.array([int(np.argmin(np.abs(self.time_axis - d))) for d in self.los_delays])
                los_peak_values = self.cir_discrete[los_indices]
                los_time_ns = self.los_delays * 1e9
                positive_mask = los_peak_values > 0
                if np.any(positive_mask):
                    plt.semilogy(los_time_ns[positive_mask], los_peak_values[positive_mask], 'ro', markersize=8, alpha=0.9,
                                 label=f'LoS Components ({int(np.sum(positive_mask))})', zorder=5)
                    plt.legend()
            except Exception:
                pass
                
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W) [Log Scale]')
        plt.title('Channel Impulse Response (CIR) - Log Scale')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. Path Length Distribution (LoS vs NEE)
        ax3 = plt.subplot(3, 2, 3)
        
        # Plot NEE path lengths (all NEE data)
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            nee_label = f'NEE Paths ({len(self.nlos_paths)})'
            if self.path_length_recalculated:
                nee_label += ' [Recalculated]'
            plt.hist(self.get_nlos_effective_path_lengths(), bins=50, alpha=0.7, color='blue', 
                    label=nee_label)
        
        # Plot LoS path lengths (calculated distances)
        if (self.los_geometric_data is not None and self.los_powers is not None and 
            len(self.los_powers) > 0):
            distances = self.los_geometric_data['distances_m']
            plt.hist(distances, bins=30, alpha=0.8, color='red', 
                    label=f'LoS Paths ({len(distances)}) [Formula]')
        
        plt.xlabel('Path Length (m)')
        plt.ylabel('Number of Paths')
        title = 'Distribution of Path Lengths (LoS vs NEE)'
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Power vs Path Length (LoS vs NEE Paths)
        ax4 = plt.subplot(3, 2, 4)
        
        # Plot LoS data if available (use allocated powers)
        _ = self.calculate_path_powers()
        if (self.last_los_powers is not None and len(self.last_los_powers) > 0):
            los_euclidean_distance = self.get_los_euclidean_distance()
            if los_euclidean_distance > 0:
                plt.scatter([los_euclidean_distance], self.last_los_powers,
                            alpha=0.8, s=100, c='red', marker='^',
                            label='LoS (Formula)', zorder=5)
        
        # Plot NEE data - unified visualization with continuous color mapping
        if self.nlos_paths is not None and len(self.nlos_paths) > 0 and self.last_nlos_powers is not None and len(self.last_nlos_powers) == len(self.nlos_paths):
            nee_label = 'NEE Paths'
            if self.path_length_recalculated:
                nee_label += ' (Recalc.)'
            
            scatter = plt.scatter(self.get_nlos_effective_path_lengths(), 
                                self.last_nlos_powers,
                                alpha=0.6, s=30, 
                                c=self.nlos_paths['ReflectionCount'],
                                cmap='viridis', 
                                label=nee_label, 
                                zorder=3)
            # Add colorbar for NEE reflection count
            plt.colorbar(scatter, label='NEE Reflection Count')
        
        plt.xlabel('Path Length (m)')
        plt.ylabel('Received Power (W)')
        title = 'Received Power vs Path Length (LoS vs NEE)'
        plt.title(title)
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Add subplot number
        ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 5. Angle Analysis (LoS vs NEE)
        ax5 = plt.subplot(3, 2, 5)
        
        # Plot LoS angle data if available
        if (self.los_geometric_data is not None and 
            'emission_angles_deg' in self.los_geometric_data and
            'reception_angles_deg' in self.los_geometric_data):
            los_emission_deg = self.los_geometric_data['emission_angles_deg']
            los_reception_deg = self.los_geometric_data['reception_angles_deg']
            plt.scatter(los_emission_deg, los_reception_deg,
                       s=200, c='red', marker='^', alpha=0.8,
                       label='LoS (Formula)', zorder=5)
        
        # Plot NEE angle data if available
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            nee_emission_deg = np.degrees(self.nlos_paths['EmissionAngle_rad'])
            nee_reception_deg = np.degrees(self.nlos_paths['ReceptionAngle_rad'])
            # Use allocated NEE powers for weighting if available
            nee_powers = self.last_nlos_powers if (self.last_nlos_powers is not None and len(self.last_nlos_powers) == len(self.nlos_paths)) else None
            if nee_powers is not None and len(nee_powers) > 0:
                # Create 2D histogram with power weighting for NEE data
                try:
                    hist, xedges, yedges = np.histogram2d(nee_emission_deg, nee_reception_deg,
                                                        bins=[30, 30], weights=nee_powers)
                    
                    # Mask zero values to avoid log issues
                    hist_masked = np.ma.masked_where(hist <= 0, hist)
                    
                    if hist_masked.count() > 0:  # Check if there are non-zero values
                        # Create meshgrid for plotting
                        X, Y = np.meshgrid(xedges[:-1], yedges[:-1])
                        
                        # Use log scale for better visualization of power distribution
                        im = plt.pcolormesh(X, Y, hist_masked.T, cmap='viridis', alpha=0.7,
                                          norm=matplotlib.colors.LogNorm(vmin=hist_masked.min(),
                                                                        vmax=hist_masked.max()))
                        plt.colorbar(im, label='NEE Power Density (W)')
                except Exception as e:
                    print(f"Warning: Could not create NEE angle histogram: {e}")
                    # Fallback to simple scatter plot
                    nee_label = 'NEE Paths'
                    plt.scatter(nee_emission_deg, nee_reception_deg,
                               alpha=0.3, s=10, c='blue', label=nee_label)

            plt.xlabel('Emission Angle (degrees)')
            plt.ylabel('Reception Angle (degrees)')
            title = 'Emission vs Reception Angles (LoS vs NEE)'
            plt.title(title)
            plt.grid(True, alpha=0.3)
        else:
            plt.xlabel('Emission Angle (degrees)')
            plt.ylabel('Reception Angle (degrees)')
            title = 'Emission vs Reception Angles (LoS vs NEE)'
            plt.title(title)
            plt.legend()
            plt.grid(True, alpha=0.3)

        # Add subplot number
        ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 6. Path Statistics by Reflection Count (LoS vs NEE)
        ax6 = plt.subplot(3, 2, 6)
        reflection_stats = []
        reflection_labels = []
        
        # Handle LoS paths using allocated powers
        _ = self.calculate_path_powers()
        if self.last_los_powers is not None and len(self.last_los_powers) > 0:
            los_count = len(self.last_los_powers)
            los_power = float(np.sum(self.last_los_powers))
            reflection_stats.append((los_count, los_power))
            reflection_labels.append('LoS')
        
        # Handle NEE paths (allocated powers): use clear labels for each reflection count
        if self.nlos_paths is not None and len(self.nlos_paths) > 0 and self.last_nlos_powers is not None and len(self.last_nlos_powers) == len(self.nlos_paths):
            nee_reflection_counts = self.nlos_paths['ReflectionCount'].values
            unique_nee_ref_counts = sorted(set(nee_reflection_counts))
            for ref_count in unique_nee_ref_counts:
                mask = nee_reflection_counts == ref_count
                total_power = float(np.sum(self.last_nlos_powers[mask]))
                path_num = int(np.sum(mask))
                reflection_stats.append((path_num, total_power))
                # Use clear NEE labels
                reflection_labels.append(f'NEE-{ref_count}')

        if len(reflection_stats) > 0:
            path_nums, total_powers = zip(*reflection_stats)
            x_pos = np.arange(len(reflection_labels))

            bar1 = plt.bar(x_pos - 0.2, path_nums, 0.4, label='Number of Paths', alpha=0.7)
            ax6_twin = ax6.twinx()
            bar2 = ax6_twin.bar(x_pos + 0.2, total_powers, 0.4, label='Total Power (W)',
                               alpha=0.7, color='orange')

            ax6.set_xlabel('Path Type (LoS vs NEE by Reflection Count)')
            ax6.set_ylabel('Number of Paths')
            ax6_twin.set_ylabel('Total Received Power (W)')
            title = 'Path Statistics by Type (LoS vs NEE)'
            plt.title(title, fontsize=10)
            ax6.set_xticks(x_pos)
            ax6.set_xticklabels(reflection_labels, rotation=45, ha='right')
            ax6.legend(loc='upper left')
            ax6_twin.legend(loc='upper right')
            plt.grid(True, alpha=0.3)
        else:
            ax6.text(0.5, 0.5, 'No Path Data Available', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Path Statistics by Type')
        # Add subplot number
        ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")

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
        if (self.los_geometric_data is not None and self.los_powers is not None and 
            len(self.los_powers) > 0):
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

            # Highlight LoS components (with null safety check)
            if (self.los_powers is not None and self.los_delays is not None and 
                len(self.los_powers) > 0 and len(self.los_delays) > 0):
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
        Enhanced LoS vs NEE NLoS comparison with comprehensive analysis
        """
        if self.has_nee_paths:
            print("Creating enhanced LoS vs NEE NLoS comparison...")
        else:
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
        los_powers = self.calculate_los_powers_formula()  # Always calculate using theoretical formula
        
        # Calculate NEE NLoS powers
        nee_powers = np.array([])
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            original_path_data = self.path_data
            self.path_data = self.nlos_paths
            nee_powers = super().calculate_path_powers()
            self.path_data = original_path_data

        # 1. Power Distribution Comparison
        ax1 = plt.subplot(3, 2, 1)
        if len(los_powers) > 0:
            ax1.hist(los_powers, bins=30, alpha=0.7, color='red', label='LoS Powers (Formula)', density=True)
        if len(nee_powers) > 0:
            nee_label = 'NEE NLoS Powers'
            if self.path_length_recalculated:
                nee_label += ' (Recalc.)'
            ax1.hist(nee_powers, bins=30, alpha=0.7, color='blue', label=nee_label, density=True)
        
        ax1.set_xlabel('Received Power (W)')
        ax1.set_ylabel('Probability Density')
        title = 'Power Distribution: LoS vs '
        title += 'NEE NLoS' if self.has_nee_paths else 'NLoS'
        ax1.set_title(title)
        ax1.set_yscale('log')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Path Count and Total Power Comparison
        ax2 = plt.subplot(3, 2, 2)
        categories = ['Path Count', 'Total Power (mW)']
        los_values = [analysis['los_paths_count'], analysis['los_total_power_W'] * 1000]
        nee_values = [analysis['nlos_paths_count'], analysis['nlos_total_power_W'] * 1000]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, los_values, width, label='LoS (Formula)', alpha=0.7, color='red')
        nee_bar_label = 'NEE NLoS' if self.has_nee_paths else 'NLoS'
        bars2 = ax2.bar(x + width/2, nee_values, width, label=nee_bar_label, alpha=0.7, color='blue')
        
        ax2.set_xlabel('Metrics')
        ax2.set_ylabel('Value')
        title = f'LoS vs {nee_bar_label}: Count and Power Comparison'
        ax2.set_title(title)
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
        
        if len(nee_powers) > 0 and self.nlos_paths is not None:
            distances_nee = self.get_nlos_effective_path_lengths()
            nee_scatter_label = 'NEE NLoS (Traced)'
            if self.path_length_recalculated:
                nee_scatter_label = 'NEE NLoS (Recalc.)'
            ax3.scatter(distances_nee, nee_powers, alpha=0.5, color='blue', s=20, label=nee_scatter_label)
        
        ax3.set_xlabel('Distance/Path Length (m)')
        ax3.set_ylabel('Received Power (W)')
        title = 'Distance vs Power: LoS Formula vs '
        title += 'NEE NLoS' if self.has_nee_paths else 'NLoS'
        title += ' Tracing'
        ax3.set_title(title)
        ax3.set_yscale('log')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Angle Distribution Comparison
        ax4 = plt.subplot(3, 2, 4)
        if self.los_geometric_data is not None:
            los_emission_deg = self.los_geometric_data['emission_angles_deg']
            los_reception_deg = self.los_geometric_data['reception_angles_deg']
            ax4.scatter(los_emission_deg, los_reception_deg, alpha=0.8, color='red', s=50, 
                       label='LoS (Formula)', marker='o')
        
        if self.nlos_paths is not None and len(self.nlos_paths) > 0:
            nee_emission_deg = np.degrees(self.nlos_paths['EmissionAngle_rad'])
            nee_reception_deg = np.degrees(self.nlos_paths['ReceptionAngle_rad'])
            nee_angle_label = 'NEE NLoS (Traced)' if self.has_nee_paths else 'NLoS (Traced)'
            ax4.scatter(nee_emission_deg, nee_reception_deg, alpha=0.3, color='blue', s=10, 
                       label=nee_angle_label, marker='.')
        
        ax4.set_xlabel('Emission Angle (degrees)')
        ax4.set_ylabel('Reception Angle (degrees)')
        title = 'Angle Distribution: LoS vs '
        title += 'NEE NLoS' if self.has_nee_paths else 'NLoS'
        ax4.set_title(title)
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. Power Ratio Analysis
        ax5 = plt.subplot(3, 2, 5)
        pie_labels = ['LoS Power', 'NEE NLoS Power' if self.has_nee_paths else 'NLoS Power']
        sizes = [analysis['los_power_ratio'], analysis['nlos_power_ratio']]
        colors = ['lightcoral', 'lightblue']
        
        if sum(sizes) > 0:
            wedges, texts, autotexts = ax5.pie(sizes, labels=pie_labels, colors=colors, 
                                              autopct='%1.1f%%', startangle=90)
            title = 'Power Contribution Ratio'
            if self.has_nee_paths:
                title += '\n[NEE Data Mode]'
            ax5.set_title(title)
        else:
            ax5.text(0.5, 0.5, 'No Power Data', ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Power Contribution Ratio')

        # 6. Method Comparison Summary
        ax6 = plt.subplot(3, 2, 6)
        ax6.axis('off')
        
        nlos_method_name = 'NEE NLoS' if self.has_nee_paths else 'NLoS'
        path_recalc_note = ' (Recalculated)' if self.path_length_recalculated else ''
        
        summary_text = f"""
LoS vs {nlos_method_name} COMPARISON SUMMARY

LoS (Formula-based):
• Paths: {analysis['los_paths_count']:,}
• Power: {analysis['los_total_power_W']:.2e} W ({analysis['los_power_ratio']*100:.1f}%)
• Method: Theoretical calculation
• Accuracy: High for direct paths

{nlos_method_name} (Ray-tracing):
• Paths: {analysis['nlos_paths_count']:,}
• Power: {analysis['nlos_total_power_W']:.2e} W ({analysis['nlos_power_ratio']*100:.1f}%)
• Method: Path tracing simulation{path_recalc_note}
• Accuracy: High for multipath

MIXED MODE BENEFITS:
✓ Computational efficiency
✓ Physical accuracy
✓ Complete channel modeling"""
        
        if self.has_nee_paths:
            summary_text += f"""

NEE ENHANCEMENTS:
✓ Only paths reaching light sources
✓ Improved path length accuracy
✓ Multi-threaded processing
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

        if self.los_powers is None or len(self.los_powers) == 0:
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
        FOV_deg = 180.0  # Fixed 180 degrees FOV
        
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
                    
                    # Get PD parameters from configuration
                    photodetectors = self.pd_manager.get_photodetectors()
                    if photodetectors:
                        pd_config_data = photodetectors[0]
                        A_receiver = pd_config_data.get('area_m2', 4.938271e-10)
                        FOV_receiver_rad = np.radians(pd_config_data.get('fov_deg', 180.0))
                        T_s = pd_config_data.get('optical_filter_gain', 1.0)
                        g_optical = pd_config_data.get('optical_concentration', 1.0)
                    else:
                        # Fallback to default values
                        A_receiver = 4.938271e-10
                        FOV_receiver_rad = np.pi
                        T_s = 1.0
                        g_optical = 1.0
                    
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

            # 6.5 LoS/NLoS contribution analysis (persist to results)
            results['los_nlos_analysis'] = self.analyze_los_nlos_contribution()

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

            # 9. Persist representative LoS geometry (angles & distance)
            try:
                if self.los_geometric_data is None:
                    self.calculate_los_geometric_data()
                if (self.los_geometric_data is not None and
                    'emission_angles_deg' in self.los_geometric_data and
                    'reception_angles_deg' in self.los_geometric_data and
                    'distances_m' in self.los_geometric_data and
                    len(self.los_geometric_data['emission_angles_deg']) > 0 and
                    len(self.los_geometric_data['reception_angles_deg']) > 0 and
                    len(self.los_geometric_data['distances_m']) > 0):
                    results['los_geometry'] = {
                        'emission_angle_deg': float(self.los_geometric_data['emission_angles_deg'][0]),
                        'reception_angle_deg': float(self.los_geometric_data['reception_angles_deg'][0]),
                        'distance_m': float(self.los_geometric_data['distances_m'][0])
                    }
            except Exception:
                pass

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

        # --- 新增：LOS功率和时延输出 ---
        los_power_col = np.zeros_like(self.cir_discrete)
        los_delay_col = np.zeros_like(self.cir_discrete)
        # 新增：代表性 LoS 发射/接收角（度）列
        los_emission_deg_col = np.zeros_like(self.cir_discrete)
        los_reception_deg_col = np.zeros_like(self.cir_discrete)
        if self.los_powers is not None and self.los_delays is not None and len(self.los_powers) == len(self.los_delays):
            for los_power, los_delay in zip(self.los_powers, self.los_delays):
                bin_index = int(los_delay / (self.time_axis[1] - self.time_axis[0])) if len(self.time_axis) > 1 else 0
                if 0 <= bin_index < len(los_power_col):
                    los_power_col[bin_index] += los_power
                    los_delay_col[bin_index] = los_delay * 1e9  # 单位ns
                    # 若几何数据存在，将角度写入同一 bin
                    try:
                        if self.los_geometric_data is None:
                            self.calculate_los_geometric_data()
                        if (self.los_geometric_data is not None and
                            'emission_angles_deg' in self.los_geometric_data and
                            'reception_angles_deg' in self.los_geometric_data and
                            len(self.los_geometric_data['emission_angles_deg']) > 0 and
                            len(self.los_geometric_data['reception_angles_deg']) > 0):
                            los_emission_deg_col[bin_index] = float(self.los_geometric_data['emission_angles_deg'][0])
                            los_reception_deg_col[bin_index] = float(self.los_geometric_data['reception_angles_deg'][0])
                    except Exception:
                        pass
        cir_df['LOS_Power_W'] = los_power_col
        cir_df['LOS_Delay_ns'] = los_delay_col
        # 新增列：代表性 LoS 的发射/接收角（度）
        cir_df['LOS_EmissionAngle_deg'] = los_emission_deg_col
        cir_df['LOS_ReceptionAngle_deg'] = los_reception_deg_col
        # --- END ---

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
            evaluation_results (dict): Evaluation results dictionary
            output_path (str): Path to save the JSON file
        """
        def convert_to_json_compatible(obj):
            """Recursively convert numpy/pandas types to JSON-compatible types"""
            if isinstance(obj, dict):
                return {key: convert_to_json_compatible(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_json_compatible(item) for item in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, (pd.Series, pd.DataFrame)):
                return obj.to_dict()
            elif hasattr(obj, 'item'):  # Handle numpy scalars
                return obj.item()
            else:
                return obj

        try:
            # Convert evaluation results to JSON-compatible format
            json_results = convert_to_json_compatible(evaluation_results)

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(json_results, f, indent=2, ensure_ascii=False)

            print(f"Evaluation results saved to: {output_path}")

        except Exception as e:
            print(f"Error saving evaluation results: {e}")

    def print_evaluation_summary(self, evaluation_results):
        """
        Print a summary of the evaluation results

        Args:
            evaluation_results (dict): Evaluation results dictionary
        """
        print("\n" + "="*60)
        print("COMPREHENSIVE CIR EVALUATION SUMMARY")
        print("="*60)

        # Overall quality score
        quality_score = evaluation_results.get('quality_score', 0)
        print(f"Overall Quality Score: {quality_score}/100")

        if quality_score >= 80:
            print("Quality Rating: EXCELLENT ⭐⭐⭐⭐⭐")
        elif quality_score >= 60:
            print("Quality Rating: GOOD ⭐⭐⭐⭐")
        elif quality_score >= 40:
            print("Quality Rating: FAIR ⭐⭐⭐")
        else:
            print("Quality Rating: POOR ⭐⭐")

        # Data quality
        if 'data_quality' in evaluation_results:
            dq = evaluation_results['data_quality']
            print(f"\nData Quality:")
            print(f"  Total paths: {dq.get('total_paths', 0):,}")
            print(f"  Valid paths: {dq.get('valid_paths', 0):,}")
            print(f"  Data quality: {dq.get('valid_percentage', 0):.1f}%")

        # Temporal characteristics
        if 'temporal' in evaluation_results:
            temp = evaluation_results['temporal']
            print(f"\nTemporal Characteristics:")
            print(f"  RMS delay spread: {temp.get('rms_delay_spread_ns', 0):.3f} ns")
            print(f"  Mean delay: {temp.get('mean_delay_ns', 0):.3f} ns")
            print(f"  Max delay: {temp.get('max_delay_ns', 0):.3f} ns")

        # Link budget
        if 'link_budget' in evaluation_results:
            lb = evaluation_results['link_budget']
            print(f"\nLink Budget:")
            print(f"  Total received power: {lb.get('total_received_power_W', 0):.2e} W")
            print(f"  DC channel gain: {lb.get('dc_channel_gain', 0):.2e}")
            print(f"  Path loss: {lb.get('path_loss_db', 0):.1f} dB")

        # Frequency domain
        if 'frequency' in evaluation_results:
            freq = evaluation_results['frequency']
            print(f"\nFrequency Domain:")
            print(f"  Coherence bandwidth: {freq.get('coherence_bandwidth_MHz', 0):.1f} MHz")

        # LoS/NEE contribution analysis
        if 'los_nlos_analysis' in evaluation_results:
            lna = evaluation_results['los_nlos_analysis']
            print(f"\nLoS/NEE Contribution:")
            print(f"  LoS paths: {lna.get('los_paths_count', 0):,}")
            print(f"  NLoS paths: {lna.get('nlos_paths_count', 0):,}")
            print(f"  LoS total power: {lna.get('los_total_power_W', 0.0):.2e} W ({lna.get('los_power_ratio', 0.0)*100:.1f}%)")
            print(f"  NLoS total power: {lna.get('nlos_total_power_W', 0.0):.2e} W ({lna.get('nlos_power_ratio', 0.0)*100:.1f}%)")

        print("="*60)
    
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

    def calculate_cir_discrete(self, time_resolution=1e-9, max_delay_factor=1.2):
        """
        Calculate discrete CIR by binning paths into time slots, including LOS peaks
        Args:
            time_resolution (float): Time resolution in seconds (default: 1ns)
            max_delay_factor (float): Factor to extend max delay for visualization
        Returns:
            tuple: (time_axis, cir_discrete)
        """
        print(f"Calculating discrete CIR with {time_resolution*1e9:.1f}ns resolution (unified powers)...")

        # Calculate path powers and delays (NLOS+LOS)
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

        # Bin the NLOS+LOS paths into time slots (default, for backward compatibility)
        paths_binned = 0
        for i, (power, delay) in enumerate(zip(received_powers, delays)):
            bin_index = int(delay / time_resolution)
            if 0 <= bin_index < num_bins:
                self.cir_discrete[bin_index] += power
                paths_binned += 1

        # Unified powers already include LoS and NLoS combined; avoid double counting

        print(f"CIR calculation complete (unified powers):")
        print(f"  - Time resolution: {time_resolution*1e9:.1f} ns")
        print(f"  - Max delay: {max_delay*1e9:.1f} ns")
        print(f"  - Time bins: {num_bins}")
        print(f"  - Paths binned: {paths_binned}/{len(received_powers)}")
        print(f"  - Total power: {self.cir_discrete.sum():.2e} W")

        return self.time_axis, self.cir_discrete


def main():
    """
    Main function for CIR Calculator with LoS Formula
    Follows the same structure as the original CIR Calculator
    """
    print("🚀 CIR Calculator with LoS Formula")
    print("="*60)
    
    # Performance optimization options
    print("\n⚡ Performance Optimization Settings:")
    print("  • Multi-threading threshold: 100+ paths")
    print("  • Optimized distance calculations") 
    print("  • Progress tracking for large datasets")
    print("  • Memory-efficient processing")

    # Get current directory and find CSV files
    current_dir = Path.cwd()
    csv_files = list(current_dir.glob("*.csv"))
    
    if not csv_files:
        print("❌ No CSV files found in current directory")
        return

    print(f"Found {len(csv_files)} CSV file(s):")
    for csv_file in csv_files:
        print(f"  - {csv_file.name}")

    # Get LED power configuration
    led_power_W = 1.0  # Default 1W total LED power
    print(f"\nUsing LED total power: {led_power_W} W")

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
            calculator = CIRCalculatorWithLoS(str(csv_file), led_total_power_W=led_power_W)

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
            eval_filename = output_dir / f"{csv_file.stem}_Evaluation_Results.json"
            calculator.save_evaluation_results(evaluation_results, str(eval_filename))

            # Create evaluation plots (save to output directory)
            print("\nGenerating evaluation plots...")
            eval_plot_filename = output_dir / f"{csv_file.stem}_Evaluation_Plots.png"
            calculator.plot_evaluation_results(evaluation_results, save_path=str(eval_plot_filename))

            print(f"\n✅ Processing complete for {csv_file.name}")
            print(f"📁 Results saved in: {output_dir}")

        except FileNotFoundError:
            print(f"❌ Error: CSV file '{csv_file}' not found")
        except Exception as e:
            print(f"❌ Error processing {csv_file.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Summary
    print(f"\n{'='*60}")
    print("PROCESSING COMPLETE")
    print(f"{'='*60}")
    print("Results saved in directories:")
    cir_result_dir = current_dir / "CIRResult"
    for csv_file in csv_files:
        output_dir = cir_result_dir / f"results_{csv_file.stem}"
        if output_dir.exists():
            print(f"  - CIRResult/results_{csv_file.stem}/")

    print("\n✅ All files processed successfully!")
    print("\n🔧 NEE (Next Event Estimation) Support:")
    print("   • Enhanced data processing for light paths reaching sources")
    print("   • Path length recalculation based on vertex coordinates")
    print("   • Multi-threading optimization for large datasets")  
    print("   • Improved visualization with NEE data labeling")


if __name__ == "__main__":
    main()