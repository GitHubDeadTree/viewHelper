#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch PD Power Analyzer
Specialized tool for processing 72 PD configurations and generating power distribution visualizations

This module provides automated batch processing of photodetector power calculations
combining NEE (Non-line-of-sight Extensive Effects) and LoS (Line-of-Sight) components
for comprehensive VLC channel power analysis.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
import re
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
from datetime import datetime
import warnings

# Import from existing codebase (simplified to avoid dependency issues)
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

# Define simplified configurations for standalone operation
@dataclass
class SimpleLEDConfig:
    """Simplified LED configuration for standalone operation"""
    id: str
    position: np.ndarray
    normal_vector: np.ndarray
    power_W: float
    lambertian_order: float = 1.0
    half_power_angle_deg: float = 60.0

    @property
    def lambertian_order_calculated(self) -> float:
        """Calculate Lambertian order from half-power angle"""
        if hasattr(self, '_lambertian_order_calculated'):
            return self._lambertian_order_calculated

        half_angle_rad = np.radians(self.half_power_angle_deg)
        self._lambertian_order_calculated = -np.log(2) / np.log(np.cos(half_angle_rad))
        return self._lambertian_order_calculated

@dataclass
class SimplePDConfig:
    """Simplified PD configuration for standalone operation"""
    id: str
    position: np.ndarray
    normal_vector: np.ndarray
    area_m2: float
    fov_deg: float
    optical_filter_gain: float = 1.0
    optical_concentration: float = 1.0
    responsivity: float = 0.4

    @property
    def fov_rad(self) -> float:
        """Field of view in radians"""
        return np.radians(self.fov_deg)

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

logger = logging.getLogger(__name__)

@dataclass
class PDPosition:
    """Photodetector position and orientation with coordinate system handling"""
    index: int
    position: np.ndarray  # [x, y, z] where y is height
    target: np.ndarray   # Target point for calculating normal vector
    normal_vector: np.ndarray = field(init=False)

    def __post_init__(self):
        """Calculate normal vector from position and target with coordinate validation"""
        # Validate coordinate system (y should be height)
        if self.position[1] < 0 or self.position[1] > 5:  # Reasonable height range 0-5m
            logger.warning(f"PD {self.index}: Unusual height value y={self.position[1]:.3f}m")

        # Calculate direction vector from position to target
        direction = self.target - self.position
        direction_magnitude = np.linalg.norm(direction)

        if direction_magnitude < 1e-10:
            logger.error(f"PD {self.index}: Invalid direction vector (zero magnitude)")
            self.normal_vector = np.array([0, 0, 1])  # Default upward facing
        else:
            self.normal_vector = direction / direction_magnitude

    def get_standardized_position(self) -> np.ndarray:
        """Get position in standardized coordinate system"""
        # Current analysis suggests the coordinate system is already correct
        # Y is height (0.925m consistently), which matches VLC convention
        return self.position.copy()

    def get_elevation_angle_deg(self) -> float:
        """Calculate elevation angle of PD orientation"""
        # Angle between normal vector and horizontal plane (x-z plane)
        horizontal_component = np.sqrt(self.normal_vector[0]**2 + self.normal_vector[2]**2)
        elevation_rad = np.arctan2(self.normal_vector[1], horizontal_component)
        return np.degrees(elevation_rad)

    def get_azimuth_angle_deg(self) -> float:
        """Calculate azimuth angle of PD orientation"""
        # Angle in x-z plane from positive x-axis
        azimuth_rad = np.arctan2(self.normal_vector[2], self.normal_vector[0])
        azimuth_deg = np.degrees(azimuth_rad)
        return azimuth_deg % 360  # Normalize to 0-360 degrees

@dataclass
class NEEData:
    """NEE (path tracing) data from CSV file"""
    path_lengths: np.ndarray
    powers: np.ndarray
    total_power: float
    file_path: str
    static_params: Dict[str, float] = field(default_factory=dict)

@dataclass
class PowerResult:
    """Combined power calculation result"""
    pd_index: int
    position: np.ndarray
    los_power: float
    nee_power: float
    total_power: float
    normal_vector: np.ndarray

class PositionParser:
    """Parser for power_Rotation.txt file"""

    @staticmethod
    def parse_transform_line(line: str, line_number: int) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
        """Parse a single transform line from power_Rotation.txt"""
        # The file format is simply: "1.0, Transform(position = ..., target = ..., up = ...)"
        # We use the line number as the index
        try:
            # Extract position coordinates
            pos_match = re.search(r'position\s*=\s*float3\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', line)
            if not pos_match:
                return None

            position = np.array([float(pos_match.group(1)), float(pos_match.group(2)), float(pos_match.group(3))])

            # Extract target coordinates
            target_match = re.search(r'target\s*=\s*float3\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', line)
            if not target_match:
                return None

            target = np.array([float(target_match.group(1)), float(target_match.group(2)), float(target_match.group(3))])

            return line_number, position, target

        except (ValueError, AttributeError) as e:
            logger.debug(f"Failed to parse line: {line[:50]}... Error: {e}")

        return None

    @classmethod
    def load_positions(cls, file_path: str) -> Dict[int, PDPosition]:
        """Load all PD positions from power_Rotation.txt"""
        positions = {}

        try:
            # Try different encodings
            for encoding in ['utf-8', 'utf-8-sig', 'latin1', 'cp1252']:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        lines = f.readlines()
                        logger.info(f"Successfully opened file with {encoding} encoding, {len(lines)} lines")
                        break
                except UnicodeDecodeError:
                    continue
            else:
                logger.error(f"Could not decode file {file_path} with any encoding")
                return {}

            # Process lines with proper indexing
            pd_index = 1  # Start from 1 and increment for each valid Transform
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:  # Skip empty lines
                    continue

                parsed = cls.parse_transform_line(line, pd_index)  # Use pd_index instead of line_num
                if parsed:
                    index, position, target = parsed
                    positions[pd_index] = PDPosition(pd_index, position, target)  # Use pd_index consistently
                    logger.debug(f"Loaded PD {pd_index}: pos={position}, target={target}")
                    pd_index += 1  # Increment only for successful parses
                else:
                    # Log parsing failures for debugging
                    if 'Transform' in line:
                        logger.debug(f"Failed to parse line {line_num}: {line[:100]}...")

        except FileNotFoundError:
            logger.error(f"Position file not found: {file_path}")
            return {}
        except Exception as e:
            logger.error(f"Error reading position file {file_path}: {e}")
            return {}

        logger.info(f"Loaded {len(positions)} PD positions from {file_path}")
        return positions

class NEEDataLoader:
    """Loader for NEE CSV data files"""

    @staticmethod
    def parse_static_params(file_path: str) -> Dict[str, float]:
        """Parse static parameters from CSV header comments"""
        static_params = {}

        with open(file_path, 'r') as f:
            for line in f:
                if line.startswith('#') and ',' in line:
                    parts = line[1:].strip().split(',')
                    if len(parts) == 2:
                        param_name = parts[0].strip()
                        try:
                            param_value = float(parts[1].strip())
                            static_params[param_name] = param_value
                        except ValueError:
                            pass
                elif not line.startswith('#'):
                    break

        return static_params

    @classmethod
    def calculate_nee_powers(cls, df: pd.DataFrame, static_params: Dict[str, float]) -> Tuple[np.ndarray, float]:
        """Calculate NEE powers using VLC channel model"""
        if len(df) == 0:
            return np.array([]), 0.0

        # Get channel parameters from static params
        receiver_area_m2 = static_params.get('A_receiver_area_m2', 9e-6)
        lambertian_order = static_params.get('m_led_lambertian_order', 1.0)
        optical_filter_gain = static_params.get('T_s_optical_filter_gain', 1.0)
        optical_concentration = static_params.get('g_s_optical_concentration', 1.0)
        led_power_W = static_params.get('P_led_power_W', 1.2)

        # Extract path data
        path_lengths = df['PathLength_m'].values
        emission_angles = df.get('EmissionAngle_rad', np.zeros(len(df))).values
        reception_angles = df.get('ReceptionAngle_rad', np.zeros(len(df))).values
        reflection_counts = df.get('ReflectionCount', np.zeros(len(df))).values

        # Calculate distance attenuation
        distance_attenuation = 1.0 / (path_lengths ** 2)

        # Calculate Lambertian radiation pattern
        lambertian_pattern = np.power(np.cos(emission_angles), lambertian_order)

        # Calculate reception angle factor
        cos_reception = np.cos(reception_angles)

        # Reflectance factor (assuming default reflectance for multi-bounce paths)
        reflectance_products = np.power(0.7, reflection_counts)  # 0.7 typical wall reflectance

        # Complete path gain calculation
        path_gains = (
            receiver_area_m2 *
            (lambertian_order + 1) *
            lambertian_pattern *
            cos_reception *
            reflectance_products *
            distance_attenuation
        ) / (2 * np.pi)

        # Apply optical components
        path_gains *= optical_filter_gain * optical_concentration

        # Calculate received powers
        received_powers = led_power_W * path_gains

        # Remove invalid powers (NaN, inf, negative)
        valid_mask = np.isfinite(received_powers) & (received_powers >= 0)
        received_powers = received_powers[valid_mask]

        total_power = np.sum(received_powers)

        return received_powers, total_power

    @classmethod
    def load_nee_data(cls, file_path: str) -> NEEData:
        """Load NEE data from a single CSV file"""
        static_params = cls.parse_static_params(file_path)

        # Load CSV data (skip comment lines)
        df = pd.read_csv(file_path, comment='#')

        # Calculate powers using proper VLC channel model
        powers, total_power = cls.calculate_nee_powers(df, static_params)
        path_lengths = df['PathLength_m'].values

        return NEEData(
            path_lengths=path_lengths,
            powers=powers,
            total_power=total_power,
            file_path=file_path,
            static_params=static_params
        )

class HybridPowerCalculator:
    """Hybrid calculator combining LoS and NEE calculations with simplified implementation"""

    def __init__(self, config_path: str, nee_scaling_factor: float = 0.064775, override_los_map: Optional[Dict[int, float]] = None):
        """Initialize with system configuration and NEE scaling factor

        Args:
            config_path: Path to configuration file
            nee_scaling_factor: Scaling factor for NEE power (default: 0.064775 from optimization)
            override_los_map: Optional map of PD_Index -> LOS power to override internal LOS calculations
        """
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        self.nee_scaling_factor = nee_scaling_factor
        self.override_los_map: Dict[int, float] = override_los_map or {}
        logger.info(f"NEE scaling factor set to: {self.nee_scaling_factor:.6f}")
        self._setup_led_configurations()

    def _setup_led_configurations(self):
        """Setup LED configurations from config file"""
        self.led_configs = []

        for led_data in self.config['led_sources']:
            led_config = SimpleLEDConfig(
                id=led_data['id'],
                position=np.array(led_data['position']),
                normal_vector=np.array(led_data['normal_vector']),
                power_W=led_data['power_W'],
                lambertian_order=led_data.get('lambertian_order', 1.0),
                half_power_angle_deg=led_data.get('half_power_angle_deg', 60.0)
            )
            self.led_configs.append(led_config)

    def calculate_los_power(self, pd_position: PDPosition) -> float:
        """Calculate LoS power for a single PD using theoretical VLC channel model"""
        # Create PD configuration from config file defaults
        pd_config_data = self.config['photodetectors'][0]
        pd_config = SimplePDConfig(
            id=f"PD_{pd_position.index}",
            position=pd_position.get_standardized_position(),
            normal_vector=pd_position.normal_vector,
            area_m2=pd_config_data['area_m2'],
            fov_deg=pd_config_data['fov_deg'],
            optical_filter_gain=pd_config_data.get('optical_filter_gain', 1.0),
            optical_concentration=pd_config_data.get('optical_concentration', 1.0),
            responsivity=pd_config_data.get('responsivity', 0.4)
        )

        # Calculate LoS power for all LEDs
        total_los_power = 0.0

        for led_config in self.led_configs:
            los_power = self._calculate_single_led_los(led_config, pd_config)
            total_los_power += los_power

        return total_los_power

    def _calculate_single_led_los(self, led_config: SimpleLEDConfig, pd_config: SimplePDConfig) -> float:
        """Calculate LoS power between a single LED and PD"""
        # Calculate geometric parameters
        led_to_pd = pd_config.position - led_config.position
        distance = np.linalg.norm(led_to_pd)

        if distance < 1e-6:  # Too close, avoid division by zero
            return 0.0

        # Unit vectors
        led_to_pd_unit = led_to_pd / distance
        pd_to_led_unit = -led_to_pd_unit

        # Calculate emission angle (angle between LED normal and LED-to-PD vector)
        cos_emission = np.clip(np.dot(led_config.normal_vector, led_to_pd_unit), -1, 1)
        emission_angle = np.arccos(cos_emission)

        # Calculate reception angle (angle between PD normal and PD-to-LED vector)
        cos_reception = np.clip(np.dot(pd_config.normal_vector, pd_to_led_unit), -1, 1)
        reception_angle = np.arccos(cos_reception)

        # Check field of view constraint
        if reception_angle > pd_config.fov_rad / 2:
            return 0.0

        # Check if LED is within emission cone (optional constraint)
        max_emission_angle = np.radians(led_config.half_power_angle_deg * 2)  # Conservative estimate
        if emission_angle > max_emission_angle:
            return 0.0

        # Calculate channel gain components

        # 1. Geometric gain: (A * cos(reception_angle)) / (pi * distance^2)
        geometric_gain = (pd_config.area_m2 * cos_reception) / (np.pi * distance**2)

        # 2. Lambertian radiation pattern: (m+1) * cos^m(emission_angle) / (2*pi)
        m = led_config.lambertian_order_calculated
        lambertian_gain = (m + 1) * np.power(cos_emission, m) / (2 * np.pi)

        # 3. Optical components gain
        optical_gain = pd_config.optical_filter_gain * pd_config.optical_concentration

        # Total channel gain
        channel_gain = geometric_gain * lambertian_gain * optical_gain

        # Received optical power
        received_power = led_config.power_W * channel_gain

        return max(0.0, received_power)  # Ensure non-negative

    def calculate_hybrid_power(self, pd_position: PDPosition, nee_data: NEEData) -> PowerResult:
        """Calculate combined LoS + NEE power with validation and NEE scaling"""
        try:
            # Use override LOS power if provided; otherwise compute
            los_power = self.override_los_map.get(pd_position.index)
            if los_power is None:
                los_power = self.calculate_los_power(pd_position)
            # Apply NEE scaling factor
            nee_power_original = nee_data.total_power
            nee_power = nee_power_original * self.nee_scaling_factor

            # Basic validation
            if los_power < 0:
                logger.warning(f"PD {pd_position.index}: Negative LoS power {los_power:.2e}W, setting to 0")
                los_power = 0.0

            if nee_power < 0:
                logger.warning(f"PD {pd_position.index}: Negative NEE power {nee_power:.2e}W, setting to 0")
                nee_power = 0.0

            total_power = los_power + nee_power

            # Log scaling information for first few PDs
            if pd_position.index <= 5:
                logger.info(f"PD {pd_position.index}: NEE scaled from {nee_power_original:.2e}W to {nee_power:.2e}W (factor: {self.nee_scaling_factor:.6f})")

            return PowerResult(
                pd_index=pd_position.index,
                position=pd_position.position,
                los_power=los_power,
                nee_power=nee_power,
                total_power=total_power,
                normal_vector=pd_position.normal_vector
            )

        except Exception as e:
            logger.error(f"Error calculating power for PD {pd_position.index}: {e}")
            # Return zero power result as fallback
            return PowerResult(
                pd_index=pd_position.index,
                position=pd_position.position,
                los_power=0.0,
                nee_power=0.0,
                total_power=0.0,
                normal_vector=pd_position.normal_vector
            )

class PowerVisualization:
    """High-quality visualization system for power distribution"""

    def __init__(self, results: List[PowerResult]):
        """Initialize with power calculation results"""
        self.results = results
        self._organize_results()

    def _organize_results(self):
        """Organize results by position and rotation angle"""
        # Group results by position (every 8-9 measurements represent different orientations at same position)
        self.position_groups = {}

        # Sort results by index for consistent processing
        sorted_results = sorted(self.results, key=lambda x: x.pd_index)

        # Analyze the pattern in the data
        positions_seen = {}
        for result in sorted_results:
            pos_key = tuple(np.round(result.position, 3))  # Round for grouping
            if pos_key not in positions_seen:
                positions_seen[pos_key] = []
            positions_seen[pos_key].append(result)

        # Group by unique positions (each position should have 8 orientations)
        group_id = 0
        for pos_key, pos_results in positions_seen.items():
            if len(pos_results) > 0:  # Only include positions with data
                # Sort by index to maintain rotation order
                pos_results.sort(key=lambda x: x.pd_index)
                self.position_groups[group_id] = pos_results
                group_id += 1

        logger.info(f"Organized {len(self.results)} results into {len(self.position_groups)} position groups")

    def _calculate_rotation_angles(self, group_results: List[PowerResult]) -> np.ndarray:
        """Calculate rotation angles for a group of PD measurements"""
        angles = []
        for result in group_results:
            # Calculate azimuth angle from normal vector
            normal = result.normal_vector
            azimuth_rad = np.arctan2(normal[2], normal[0])
            azimuth_deg = np.degrees(azimuth_rad)
            # Normalize to 0-360 range
            azimuth_deg = azimuth_deg % 360
            # Apply global azimuth offset to align coordinate systems
            azimuth_deg = (azimuth_deg + 180) % 360
            angles.append(azimuth_deg)

        return np.array(angles)

    def create_power_distribution_plot(self, output_path: str):
        """Create multi-subplot power distribution visualization similar to reference image"""
        # Calculate subplot layout (3 columns as in reference image)
        n_groups = len(self.position_groups)
        n_cols = 3
        n_rows = (n_groups + n_cols - 1) // n_cols

        # Create figure with appropriate size
        fig_width = 15
        fig_height = 5 * n_rows
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))

        # Handle single row/column cases
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)

        # Standard rotation angles for reference (0, 45, 90, 135, 180, 225, 270, 315 degrees)
        standard_angles = np.arange(0, 360, 45)

        # Process each position group
        for i, (group_id, group_results) in enumerate(self.position_groups.items()):
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col]

            # Calculate actual rotation angles from normal vectors
            actual_angles = self._calculate_rotation_angles(group_results)
            powers = [result.total_power for result in group_results]

            # Map to standard 8-direction grid
            mapped_powers = np.zeros(8)
            for j, angle in enumerate(actual_angles):
                # Find closest standard angle
                angle_diffs = np.abs(standard_angles - angle)
                closest_idx = np.argmin(angle_diffs)
                if angle_diffs[closest_idx] < 30:  # Within 30 degrees tolerance
                    mapped_powers[closest_idx] = max(mapped_powers[closest_idx], powers[j])

            # Create bar plot with enhanced styling
            bars = ax.bar(standard_angles, mapped_powers, width=40, alpha=0.8,
                         edgecolor='black', linewidth=0.8)

            # Customize plot appearance
            ax.set_title(f'Receiver {group_id + 1}', fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel('Rotation Angle (degrees)', fontsize=10)
            ax.set_ylabel('Received Power (W)', fontsize=10)
            ax.set_xlim(-22.5, 337.5)
            ax.set_xticks(standard_angles)
            ax.grid(True, alpha=0.3, linestyle='--')

            # Use scientific notation for y-axis
            ax.ticklabel_format(style='scientific', axis='y', scilimits=(-4,-4))

            # Color bars based on power level with blue color scheme (like reference)
            if np.max(mapped_powers) > 0:
                max_power = np.max(mapped_powers)
                for bar, power in zip(bars, mapped_powers):
                    if power > 0:
                        # Blue color intensity based on power level
                        color_intensity = 0.3 + 0.7 * (power / max_power)
                        bar.set_color(plt.cm.Blues(color_intensity))
                    else:
                        bar.set_color('lightgray')

            # Add value labels on bars for clarity
            for j, (bar, power) in enumerate(zip(bars, mapped_powers)):
                if power > 0:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{power:.1e}', ha='center', va='bottom', fontsize=8, rotation=0)

        # Hide empty subplots
        for i in range(n_groups, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            axes[row, col].set_visible(False)

        # Overall figure formatting
        plt.suptitle('Power Distribution Analysis - 8 Rotation Directions per Position',
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        # Save with high quality
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white',
                   edgecolor='none', format='png')
        plt.close()

        logger.info(f"High-quality power distribution plot saved to {output_path}")

    def create_summary_statistics_plot(self, output_path: str):
        """Create additional summary statistics visualization"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

        # Extract all power data
        total_powers = [r.total_power for r in self.results]
        los_powers = [r.los_power for r in self.results]
        nee_powers = [r.nee_power for r in self.results]
        positions = np.array([r.position for r in self.results])

        # 1. Power distribution histogram
        ax1.hist([los_powers, nee_powers, total_powers], bins=20, alpha=0.7,
                label=['LoS Power', 'NEE Power', 'Total Power'],
                color=['orange', 'green', 'blue'])
        ax1.set_xlabel('Power (W)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Power Distribution Histogram')
        ax1.legend()
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3)

        # 2. LoS vs NEE power comparison
        ax2.scatter(los_powers, nee_powers, alpha=0.6, s=30)
        ax2.set_xlabel('LoS Power (W)')
        ax2.set_ylabel('NEE Power (W)')
        ax2.set_title('LoS vs NEE Power Comparison')
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)

        # Add diagonal line for reference
        min_power = min(min(los_powers), min(nee_powers))
        max_power = max(max(los_powers), max(nee_powers))
        ax2.plot([min_power, max_power], [min_power, max_power],
                'r--', alpha=0.5, label='Equal Power Line')
        ax2.legend()

        # 3. Spatial power distribution (top view)
        x_coords = positions[:, 0]
        z_coords = positions[:, 2]
        scatter = ax3.scatter(x_coords, z_coords, c=total_powers, s=50,
                            cmap='viridis', alpha=0.7)
        ax3.set_xlabel('X Position (m)')
        ax3.set_ylabel('Z Position (m)')
        ax3.set_title('Spatial Power Distribution (Top View)')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Total Power (W)')

        # 4. Power vs PD index
        pd_indices = [r.pd_index for r in self.results]
        ax4.plot(pd_indices, total_powers, 'b-o', markersize=4, linewidth=1, label='Total Power')
        ax4.plot(pd_indices, los_powers, 'r-s', markersize=3, linewidth=1, label='LoS Power')
        ax4.plot(pd_indices, nee_powers, 'g-^', markersize=3, linewidth=1, label='NEE Power')
        ax4.set_xlabel('PD Index')
        ax4.set_ylabel('Power (W)')
        ax4.set_title('Power vs PD Index')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_yscale('log')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        logger.info(f"Summary statistics plot saved to {output_path}")

class BatchPDAnalyzer:
    """Main batch analyzer class"""

    def __init__(self, nee_data_dir: str, position_file: str, config_file: str, nee_scaling_factor: float = 0.064775, override_los_file: Optional[str] = None):
        """Initialize batch analyzer with NEE scaling factor

        Args:
            nee_data_dir: Directory containing NEE CSV files
            position_file: Path to position file
            config_file: Path to configuration file
            nee_scaling_factor: NEE scaling factor (default: 0.064775 from optimization)
            override_los_file: Optional CSV file providing LOS overrides with columns PD_Index, LOS_Power_W
        """
        self.nee_data_dir = Path(nee_data_dir)
        self.position_file = position_file
        self.config_file = config_file
        self.nee_scaling_factor = nee_scaling_factor

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )

        # Initialize components
        self.positions = PositionParser.load_positions(position_file)
        override_map: Dict[int, float] = {}
        if override_los_file and Path(override_los_file).exists():
            try:
                df_override = pd.read_csv(override_los_file)
                if 'PD_Index' in df_override.columns and 'LOS_Power_W' in df_override.columns:
                    # Normalize angles in source file; if missing, assume 0° start then 45° step
                    if 'Azimuth_Angle_deg' in df_override.columns:
                        src_angles = ((df_override['Azimuth_Angle_deg'].astype(float) + 360) % 360)
                    else:
                        # Build default angle series aligned with PD_Index groups of 8
                        src_angles = df_override['PD_Index'].astype(int).apply(lambda k: ((k - 1) % 8) * 45.0)
                    df_src = df_override.copy()
                    df_src['StdAngle'] = (np.round(src_angles / 45.0) * 45.0) % 360.0

                    # Expected angle order per receiver in this analyzer
                    expected_angles = np.array([180.0, 225.0, 270.0, 315.0, 0.0, 45.0, 90.0, 135.0])

                    # Remap per receiver group to expected PD order
                    tmp_map: Dict[int, float] = {}
                    for _, row in df_src.iterrows():
                        pd_idx = int(row['PD_Index'])
                        group_id = (pd_idx - 1) // 8  # 0-based receiver index
                        # Within group, store by standardized angle
                        # Create per-group dict
                        if f'_g{group_id}' not in tmp_map:
                            tmp_map[f'_g{group_id}'] = {}
                        tmp_map[f'_g{group_id}'][float(row['StdAngle'])] = float(row['LOS_Power_W'])

                    # Build final PD_Index -> LOS mapping in expected order
                    final_map: Dict[int, float] = {}
                    for group_id in range(len(self.positions) // 8):
                        angle_to_los = tmp_map.get(f'_g{group_id}', {})
                        start_pd = group_id * 8 + 1
                        for offset, ang in enumerate(expected_angles):
                            pd_idx = start_pd + offset
                            if ang in angle_to_los:
                                final_map[pd_idx] = angle_to_los[ang]
                            else:
                                # Fallback: if missing exact angle, try closest standard angle
                                if angle_to_los:
                                    keys = np.array(list(angle_to_los.keys()))
                                    diffs = np.abs(keys - ang)
                                    diffs = np.minimum(diffs, 360.0 - diffs)
                                    nearest = keys[int(np.argmin(diffs))]
                                    final_map[pd_idx] = angle_to_los[float(nearest)]
                    override_map = final_map
                    logger.info(f"Loaded LOS overrides for {len(override_map)} PDs from {override_los_file} (remapped to expected angle order)")
                else:
                    logger.warning(f"LOS override file {override_los_file} missing required columns; ignoring.")
            except Exception as e:
                logger.warning(f"Failed to load LOS override file {override_los_file}: {e}")

        self.calculator = HybridPowerCalculator(config_file, nee_scaling_factor, override_map)

        logger.info(f"Initialized batch analyzer with NEE scaling factor: {nee_scaling_factor:.6f}")
        logger.info(f"Total positions loaded: {len(self.positions)}")

    def load_all_nee_data(self) -> Dict[int, NEEData]:
        """Load all NEE data files"""
        nee_data = {}

        # Find all CSV files in the directory
        csv_files = sorted(
            self.nee_data_dir.glob("CIR_viewpoint_*.csv"),
            key=lambda p: int(re.search(r'viewpoint_(\d+)', p.name).group(1)) if re.search(r'viewpoint_(\d+)', p.name) else 0
        )

        for csv_file in csv_files:
            # Extract viewpoint number from filename
            match = re.search(r'viewpoint_(\d+)', csv_file.name)
            if match:
                viewpoint_id = int(match.group(1))
                if viewpoint_id in self.positions:
                    try:
                        nee_data[viewpoint_id] = NEEDataLoader.load_nee_data(str(csv_file))
                        logger.info(f"Loaded NEE data for viewpoint {viewpoint_id}")
                    except Exception as e:
                        logger.error(f"Failed to load NEE data for viewpoint {viewpoint_id}: {e}")

        logger.info(f"Loaded NEE data for {len(nee_data)} viewpoints")
        return nee_data

    def calculate_all_powers(self) -> List[PowerResult]:
        """Calculate powers for all PD configurations"""
        nee_data = self.load_all_nee_data()
        results = []

        logger.info("Starting power calculations...")
        start_time = time.time()

        for pd_index in sorted(self.positions.keys()):
            position = self.positions[pd_index]
            if pd_index in nee_data:
                try:
                    result = self.calculator.calculate_hybrid_power(position, nee_data[pd_index])
                    results.append(result)
                    logger.info(f"Calculated power for PD {pd_index}: LOS={result.los_power:.2e}W, NEE={result.nee_power:.2e}W, Total={result.total_power:.2e}W")
                except Exception as e:
                    logger.error(f"Failed to calculate power for PD {pd_index}: {e}")

        calculation_time = time.time() - start_time
        logger.info(f"Completed power calculations for {len(results)} PDs in {calculation_time:.2f} seconds")

        return results

    def generate_visualization(self, results: List[PowerResult], output_dir: str = "BatchPowerAnalysis"):
        """Generate comprehensive visualization and save results"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Create main power distribution plot (similar to reference image)
        visualizer = PowerVisualization(results)
        main_plot_path = output_path / f"power_distribution_{timestamp}.png"
        visualizer.create_power_distribution_plot(str(main_plot_path))

        # Create additional summary statistics plot
        summary_plot_path = output_path / f"power_summary_{timestamp}.png"
        visualizer.create_summary_statistics_plot(str(summary_plot_path))

        # Save detailed results to CSV
        results_data = []
        for result in results:
            # Create PDPosition object to get angle calculations
            pd_pos = PDPosition(result.pd_index, result.position, result.position + result.normal_vector)

            results_data.append({
                'PD_Index': result.pd_index,
                'Position_X_m': result.position[0],
                'Position_Y_m': result.position[1],
                'Position_Z_m': result.position[2],
                'Normal_X': result.normal_vector[0],
                'Normal_Y': result.normal_vector[1],
                'Normal_Z': result.normal_vector[2],
                'Azimuth_Angle_deg': (pd_pos.get_azimuth_angle_deg() + 180) % 360,
                'Elevation_Angle_deg': pd_pos.get_elevation_angle_deg(),
                'LOS_Power_W': result.los_power,
                'NEE_Power_W': result.nee_power,
                'Total_Power_W': result.total_power,
                'LOS_Fraction': result.los_power / result.total_power if result.total_power > 0 else 0.0
            })

        results_df = pd.DataFrame(results_data)
        csv_path = output_path / f"power_results_{timestamp}.csv"
        results_df.to_csv(csv_path, index=False)

        # Generate analysis summary
        summary_path = output_path / f"analysis_summary_{timestamp}.json"
        self._generate_analysis_summary(results, str(summary_path))

        logger.info(f"Detailed results saved to {csv_path}")
        logger.info(f"Analysis summary saved to {summary_path}")

        return main_plot_path, summary_plot_path, csv_path, summary_path

    def _generate_analysis_summary(self, results: List[PowerResult], output_path: str):
        """Generate comprehensive analysis summary"""
        total_powers = [r.total_power for r in results]
        los_powers = [r.los_power for r in results]
        nee_powers = [r.nee_power for r in results]

        # Calculate statistics
        summary = {
            "analysis_info": {
                "timestamp": datetime.now().isoformat(),
                "total_pds_processed": len(results),
                "data_sources": {
                    "nee_data_dir": str(self.nee_data_dir),
                    "position_file": self.position_file,
                    "config_file": self.config_file
                }
            },
            "power_statistics": {
                "total_power": {
                    "mean_W": float(np.mean(total_powers)),
                    "std_W": float(np.std(total_powers)),
                    "min_W": float(np.min(total_powers)),
                    "max_W": float(np.max(total_powers)),
                    "median_W": float(np.median(total_powers))
                },
                "los_power": {
                    "mean_W": float(np.mean(los_powers)),
                    "std_W": float(np.std(los_powers)),
                    "min_W": float(np.min(los_powers)),
                    "max_W": float(np.max(los_powers)),
                    "fraction_of_total": float(np.sum(los_powers) / np.sum(total_powers))
                },
                "nee_power": {
                    "mean_W": float(np.mean(nee_powers)),
                    "std_W": float(np.std(nee_powers)),
                    "min_W": float(np.min(nee_powers)),
                    "max_W": float(np.max(nee_powers)),
                    "fraction_of_total": float(np.sum(nee_powers) / np.sum(total_powers))
                }
            },
            "spatial_analysis": {
                "position_count": len(set(tuple(r.position) for r in results)),
                "height_range_m": {
                    "min": float(np.min([r.position[1] for r in results])),
                    "max": float(np.max([r.position[1] for r in results]))
                },
                "x_range_m": {
                    "min": float(np.min([r.position[0] for r in results])),
                    "max": float(np.max([r.position[0] for r in results]))
                },
                "z_range_m": {
                    "min": float(np.min([r.position[2] for r in results])),
                    "max": float(np.max([r.position[2] for r in results]))
                }
            },
            "validation": {
                "zero_power_count": sum(1 for p in total_powers if p == 0),
                "negative_power_count": sum(1 for p in total_powers if p < 0),
                "invalid_power_count": sum(1 for p in total_powers if not np.isfinite(p))
            }
        }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)

    def run_analysis(self):
        """Run complete batch analysis with comprehensive reporting"""
        logger.info("Starting batch PD power analysis...")
        start_time = time.time()

        # Calculate all powers
        results = self.calculate_all_powers()

        if not results:
            logger.error("No results generated. Check input data and configuration.")
            return None, None, None, None

        # Generate visualization and save results
        main_plot, summary_plot, csv_file, summary_file = self.generate_visualization(results)

        # Generate comprehensive analysis report
        analysis_time = time.time() - start_time

        # Summary statistics
        total_powers = [r.total_power for r in results]
        los_powers = [r.los_power for r in results]
        nee_powers = [r.nee_power for r in results]

        logger.info("=== BATCH PD POWER ANALYSIS COMPLETE ===")
        logger.info(f"Analysis completed in {analysis_time:.2f} seconds")
        logger.info(f"Total PDs processed: {len(results)}")
        logger.info("")
        logger.info("Power Statistics:")
        logger.info(f"  Average total power: {np.mean(total_powers):.2e} W")
        logger.info(f"  Power range: {np.min(total_powers):.2e} to {np.max(total_powers):.2e} W")
        logger.info(f"  Average LOS power: {np.mean(los_powers):.2e} W")
        logger.info(f"  Average NEE power: {np.mean(nee_powers):.2e} W")
        logger.info(f"  LOS/Total ratio: {np.sum(los_powers)/np.sum(total_powers)*100:.1f}%")
        logger.info(f"  NEE/Total ratio: {np.sum(nee_powers)/np.sum(total_powers)*100:.1f}%")
        logger.info("")
        logger.info("Output Files:")
        logger.info(f"  Main power distribution plot: {main_plot}")
        logger.info(f"  Summary statistics plot: {summary_plot}")
        logger.info(f"  Detailed results CSV: {csv_file}")
        logger.info(f"  Analysis summary JSON: {summary_file}")

        return results, main_plot, summary_plot, csv_file

def main():
    """Main function for running the batch analyzer"""
    # Configuration paths
    nee_data_dir = "BatchExport_20250917_204044"
    position_file = "power_Rotation.txt"
    config_file = "cir_config_classroom.json"
    los_override_file = "师兄的LOS/los_power_results.csv"

    # NEE scaling factor from optimization (0.064775)
    nee_scaling_factor = 0.064775

    try:
        # Create and run analyzer with NEE scaling
        analyzer = BatchPDAnalyzer(nee_data_dir, position_file, config_file, nee_scaling_factor, los_override_file)
        results, main_plot, summary_plot, csv_file = analyzer.run_analysis()

        print(f"\nNEE Scaling Factor Applied: {nee_scaling_factor:.6f}")
        print(f"This reduces NEE power by {(1-nee_scaling_factor)*100:.1f}% to match experimental data")

        if results:
            print(f"\n{'='*60}")
            print("BATCH PD POWER ANALYSIS COMPLETE!")
            print(f"{'='*60}")
            print(f"Successfully processed {len(results)} PD configurations")
            print(f"\nOutput files generated:")
            print(f"  【Main Power Plot】: {main_plot}")
            print(f"  【Summary Plot】: {summary_plot}")
            print(f"  【Results CSV】: {csv_file}")
            print(f"\nYou can now view the power distribution visualization")
            print("which shows 8 rotation directions for each PD position,")
            print("similar to the reference image you provided.")
            print(f"{'='*60}")
        else:
            print("【ERROR】 Analysis failed. Check the log messages above.")

    except FileNotFoundError as e:
        print(f"【ERROR】 Required file not found: {e}")
        print("Please ensure the following files exist:")
        print(f"  - {nee_data_dir}/ (directory with CSV files)")
        print(f"  - {position_file}")
        print(f"  - {config_file}")
    except Exception as e:
        print(f"【ERROR】 Analysis failed with exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()