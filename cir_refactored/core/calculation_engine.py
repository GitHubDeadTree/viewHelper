#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculation Engine for CIR Calculator
Core computational logic separated from data processing and visualization

This module provides high-performance calculation engines for VLC channel
impulse response computation, including both traditional path-tracing and 
theoretical LoS calculations.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Protocol, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp

logger = logging.getLogger(__name__)

@dataclass
class ChannelParameters:
    """Enhanced VLC channel parameters with static parameter support"""
    led_power_W: float
    receiver_area_m2: float
    optical_filter_gain: float
    optical_concentration: float
    lambertian_order: float
    refractive_index: float = 1.0
    light_speed: float = 3e8
    
    # NEW: Support for static parameters from CSV header
    static_params: Optional[Dict[str, float]] = None
    
    def __post_init__(self):
        """Initialize and validate parameters using static parameters if available"""
        if self.static_params is None:
            self.static_params = {}
        
        # Override individual parameters with static parameters if available
        # This allows CSV header parameters to take precedence
        if 'A_receiver_area_m2' in self.static_params:
            self.receiver_area_m2 = self.static_params['A_receiver_area_m2']
            
        if 'T_s_optical_filter_gain' in self.static_params:
            self.optical_filter_gain = self.static_params['T_s_optical_filter_gain']
            
        if 'g_optical_concentration' in self.static_params:
            self.optical_concentration = self.static_params['g_optical_concentration']
            
        if 'm_led_lambertian_order' in self.static_params:
            self.lambertian_order = self.static_params['m_led_lambertian_order']
            
        if 'c_light_speed_ms' in self.static_params:
            self.light_speed = self.static_params['c_light_speed_ms']
        
        # Add total LED power to static_params for validation if not present
        if 'total_led_power' not in self.static_params:
            self.static_params['total_led_power'] = self.led_power_W
        
        # Validate critical parameters
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate parameter ranges and consistency"""
        if self.receiver_area_m2 <= 0:
            raise ValueError(f"Invalid receiver area: {self.receiver_area_m2} m². Must be positive.")
        
        if self.optical_filter_gain < 0 or self.optical_filter_gain > 1:
            logger.warning(f"Unusual optical filter gain: {self.optical_filter_gain}. "
                          f"Typically in [0,1] range.")
        
        if self.optical_concentration < 1:
            logger.warning(f"Optical concentration < 1: {self.optical_concentration}. "
                          f"Values < 1 indicate loss rather than concentration.")
        
        if self.lambertian_order < 0:
            raise ValueError(f"Invalid Lambertian order: {self.lambertian_order}. Must be non-negative.")
        
        if self.light_speed <= 0:
            raise ValueError(f"Invalid light speed: {self.light_speed} m/s. Must be positive.")
        
        # Validate FOV if present in static params
        if 'FOV_receiver_rad' in self.static_params:
            fov_rad = self.static_params['FOV_receiver_rad']
            if fov_rad <= 0 or fov_rad > np.pi:
                raise ValueError(f"Invalid FOV: {fov_rad} rad. Must be in (0, π).")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all parameters for logging and debugging"""
        summary = {
            'led_power_W': self.led_power_W,
            'receiver_area_m2': self.receiver_area_m2,
            'optical_filter_gain': self.optical_filter_gain,
            'optical_concentration': self.optical_concentration,
            'lambertian_order': self.lambertian_order,
            'refractive_index': self.refractive_index,
            'light_speed': self.light_speed,
            'has_static_params': self.static_params is not None,
            'static_params_count': len(self.static_params) if self.static_params else 0
        }
        
        # Add key static parameters to summary
        if self.static_params:
            for key in ['FOV_receiver_rad', 'total_led_power']:
                if key in self.static_params:
                    summary[key] = self.static_params[key]
        
        return summary

@dataclass
class CalculationResult:
    """Container for calculation results"""
    received_powers: np.ndarray
    propagation_delays: np.ndarray
    path_gains: np.ndarray
    computation_time_ms: float
    paths_processed: int
    
    @property
    def total_power(self) -> float:
        return np.sum(self.received_powers)
    
    @property
    def mean_delay(self) -> float:
        if len(self.propagation_delays) == 0:
            return 0.0
        weights = self.received_powers / self.total_power if self.total_power > 0 else None
        return np.average(self.propagation_delays, weights=weights)

class CalculationEngine(Protocol):
    """Protocol for calculation engines"""
    
    def calculate_powers(self, path_data: pd.DataFrame, params: ChannelParameters) -> np.ndarray:
        """Calculate received powers for all paths"""
        ...
    
    def calculate_delays(self, path_data: pd.DataFrame, params: ChannelParameters) -> np.ndarray:
        """Calculate propagation delays for all paths"""
        ...
    
    def calculate_cir(self, path_data: pd.DataFrame, params: ChannelParameters, 
                     time_resolution: float = 1e-9) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate discrete CIR"""
        ...

class VectorizedPathEngine:
    """
    High-performance vectorized calculation engine for path-tracing based CIR
    
    Uses NumPy vectorization and broadcasting for maximum performance
    """
    
    def __init__(self, normalize_power: bool = True, num_workers: Optional[int] = None):
        self.normalize_power = normalize_power
        self.num_workers = num_workers or min(mp.cpu_count(), 8)
        self.LIGHT_SPEED = 3e8
    
    def calculate_powers(self, path_data: pd.DataFrame, params: ChannelParameters) -> np.ndarray:
        """
        UPDATED: Calculate received powers using unbiased normalization when possible
        
        This method automatically detects the data format and chooses the appropriate
        calculation method:
        - New format (with PrimaryRayPdfW + Radiance_RGB): Complete unbiased calculation
        - Legacy format: Falls back to old VLC channel model with deprecation warning
        
        Args:
            path_data: DataFrame with path information
            params: Enhanced channel parameters with static_params support
            
        Returns:
            Array of received powers for each path (W)
        """
        if len(path_data) == 0:
            return np.array([])
        
        import time
        start_time = time.time()
        
        # Preferred unbiased joint fields (area-domain)
        has_joint_linear = all(field in path_data.columns for field in ['JointPdfA', 'GeomProduct'])
        has_joint_log = all(field in path_data.columns for field in ['LogJointPdfA', 'LogGeomProduct'])

        # New-format radiance+pdf fallback
        required_new_fields = ['PrimaryRayPdfW', 'Radiance_R', 'Radiance_G', 'Radiance_B']
        has_new_fields = all(field in path_data.columns for field in required_new_fields)
        
        # Check if static parameters are available
        has_static_params = hasattr(params, 'static_params') and params.static_params is not None
        
        if (has_joint_linear or has_joint_log) and has_static_params:
            logger.info("Using unbiased joint estimator with area-domain joint PDF and geometric product")
            received_powers = self.calculate_unbiased_powers_joint(path_data, params.static_params)
        elif has_new_fields and has_static_params:
            # Use complete unbiased calculation (PREFERRED)
            logger.info("Using complete unbiased normalization with exact PDF and radiance")
            received_powers = self.calculate_unbiased_powers_complete(
                path_data, params.static_params
            )
            
            # Validate the unbiased calculation
            validation_results = self.validate_unbiased_calculation(
                received_powers, path_data, params.static_params
            )
            
            # Log key validation metrics
            if 'pdf_integration' in validation_results:
                pdf_ratio = validation_results['pdf_integration']['integration_ratio']
                logger.info(f"PDF integration check: ratio = {pdf_ratio:.3f} (should be ~1.0)")
            
        else:
            # Fallback to legacy method with warnings
            if not has_new_fields:
                logger.warning("New normalization fields not available. "
                              f"Missing: {[f for f in required_new_fields if f not in path_data.columns]}")
            if not has_static_params:
                logger.warning("Static parameters not available in ChannelParameters")
            
            logger.warning("Falling back to DEPRECATED legacy calculation method")
            received_powers = self._calculate_powers_legacy(path_data, params)
        
        computation_time = (time.time() - start_time) * 1000
        total_power = np.sum(received_powers)
        logger.info(f"Power calculation: {len(path_data)} paths in {computation_time:.1f}ms, "
                   f"total: {total_power:.2e} W")
        
        return received_powers

    def calculate_unbiased_powers_joint(self, path_data: pd.DataFrame, static_params: Dict[str, float]) -> np.ndarray:
        """
        Unbiased power calculation using joint area-domain PDF and geometric product (preferred).

        Implements contribution per path:
            contrib = (M * LED_term * ReflectanceProduct * GeomProduct) / JointPdfA

        Where:
            M = A * T_s * g * chi_FOV (optional PD cosine can be applied by config upstream)
            LED_term = ((m+1)/(2*pi)) * P_LED * cos(emission)^m

        Returns an array of per-path contributions (W), suitable for CIR binning.
        """
        if len(path_data) == 0:
            return np.array([])

        # Static parameters
        A = static_params.get('A_receiver_area_m2', 1e-4)
        T_s = static_params.get('T_s_optical_filter_gain', 1.0)
        g = static_params.get('g_optical_concentration', 1.0)
        m = static_params.get('m_led_lambertian_order', 1.0)
        fov = static_params.get('FOV_receiver_rad', np.pi)
        led_power = static_params.get('total_led_power', static_params.get('led_power_W', 1.0))

        # Required columns
        emission_angles = path_data['EmissionAngle_rad'].astype(np.float64).values
        reception_angles = path_data['ReceptionAngle_rad'].astype(np.float64).values if 'ReceptionAngle_rad' in path_data.columns else np.zeros(len(path_data))
        reflectance = path_data['ReflectanceProduct'].astype(np.float64).values if 'ReflectanceProduct' in path_data.columns else np.ones(len(path_data))

        # Prefer linear fields; else use log and exp safely
        if 'JointPdfA' in path_data.columns:
            joint_pdf = path_data['JointPdfA'].astype(np.float64).values
        elif 'LogJointPdfA' in path_data.columns:
            with np.errstate(over='ignore'):
                joint_pdf = np.exp(path_data['LogJointPdfA'].astype(np.float64).values)
        else:
            logger.warning("JointPdfA/LogJointPdfA not found; returning zeros")
            return np.zeros(len(path_data))

        if 'GeomProduct' in path_data.columns:
            geom_prod = path_data['GeomProduct'].astype(np.float64).values
        elif 'LogGeomProduct' in path_data.columns:
            with np.errstate(over='ignore'):
                geom_prod = np.exp(path_data['LogGeomProduct'].astype(np.float64).values)
        else:
            logger.warning("GeomProduct/LogGeomProduct not found; returning zeros")
            return np.zeros(len(path_data))

        # Guards
        eps = 1e-15
        joint_pdf = np.maximum(joint_pdf, eps)
        geom_prod = np.maximum(geom_prod, 0.0)
        reflectance = np.clip(reflectance, 0.0, 1.0)

        # LED term
        cos_e = np.clip(np.cos(emission_angles), 0.0, 1.0)
        led_term = ((m + 1.0) / (2.0 * np.pi)) * float(led_power) * np.power(cos_e, m)

        # Measurement function M with FOV mask
        in_fov = (reception_angles <= float(fov)).astype(np.float64)
        M = float(A) * float(T_s) * float(g) * in_fov

        # Contribution per path
        contrib = (M * led_term * reflectance * geom_prod) / joint_pdf

        # Clean invalid
        contrib = np.where(np.isfinite(contrib), contrib, 0.0)
        return contrib

    def _calculate_powers_legacy(self, path_data: pd.DataFrame, params: ChannelParameters) -> np.ndarray:
        """
        DEPRECATED: Legacy power calculation for backward compatibility
        
        This method implements the old VLC channel model with optional empirical normalization.
        It is kept for compatibility but should be replaced with unbiased calculation.
        """
        logger.warning("Using DEPRECATED legacy power calculation method")
        
        # Extract path parameters (vectorized) - old method
        distances = path_data['PathLength_m'].values
        emission_angles = path_data['EmissionAngle_rad'].values  
        reception_angles = path_data['ReceptionAngle_rad'].values
        reflectance_products = path_data['ReflectanceProduct'].values
        emitted_powers = path_data['OriginalEmittedPower_W'].values
        
        # Vectorized VLC channel calculation (old method)
        # H_i = (A * (m+1) * cos^m(phi_i) * cos(theta_i) * R_i) / (2*pi * d_i^2)
        
        # Lambertian emission pattern: cos^m(phi_i) 
        cos_emission = np.cos(emission_angles)
        lambertian_pattern = np.power(cos_emission, params.lambertian_order)
        
        # Reception angle factor: cos(theta_i)
        cos_reception = np.cos(reception_angles) 
        
        # Distance attenuation: 1/d^2
        distance_attenuation = 1.0 / (distances ** 2)
        
        # Complete path gain calculation (vectorized)
        path_gains = (
            params.receiver_area_m2 * 
            (params.lambertian_order + 1) *
            lambertian_pattern *
            cos_reception *
            reflectance_products * 
            distance_attenuation
        ) / (2 * np.pi)
        
        # Apply optical components
        path_gains *= params.optical_filter_gain * params.optical_concentration
        
        # Calculate received powers
        received_powers = emitted_powers * path_gains
        
        # Apply power normalization if enabled
        if self.normalize_power:
            received_powers = self._apply_normalization(received_powers, params.led_power_W)
        
        computation_time = (time.time() - start_time) * 1000
        logger.debug(f"Vectorized power calculation: {len(path_data)} paths in {computation_time:.1f}ms")
        
        return received_powers
    
    def calculate_delays(self, path_data: pd.DataFrame, params: ChannelParameters) -> np.ndarray:
        """
        Calculate propagation delays using vectorized operations
        
        Args:
            path_data: DataFrame with path information
            params: Channel parameters
            
        Returns:
            Array of propagation delays in seconds
        """
        if len(path_data) == 0:
            return np.array([])
        
        # Vectorized delay calculation
        distances = path_data['PathLength_m'].values
        delays = distances / params.light_speed
        
        return delays
    
    def calculate_cir(self, path_data: pd.DataFrame, params: ChannelParameters,
                     time_resolution: float = 1e-10, max_delay_factor: float = 1.2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate discrete CIR using efficient binning
        
        Args:
            path_data: DataFrame with path information
            params: Channel parameters
            time_resolution: Time resolution in seconds
            max_delay_factor: Factor to extend max delay
            
        Returns:
            Tuple of (time_axis, cir_discrete)
        """
        if len(path_data) == 0:
            return np.array([0]), np.array([0])
        
        import time
        start_time = time.time()
        
        # Calculate powers and delays
        received_powers = self.calculate_powers(path_data, params)
        delays = self.calculate_delays(path_data, params)
        
        if len(received_powers) == 0 or len(delays) == 0:
            return np.array([0]), np.array([0])
        
        # Create time axis
        max_delay = delays.max() * max_delay_factor
        num_bins = int(max_delay / time_resolution) + 1
        time_axis = np.arange(num_bins) * time_resolution
        
        # Efficient binning using numpy digitize
        bin_indices = np.digitize(delays, time_axis) - 1
        valid_mask = (bin_indices >= 0) & (bin_indices < num_bins)
        
        # Use bincount for fast aggregation
        cir_discrete = np.bincount(
            bin_indices[valid_mask], 
            weights=received_powers[valid_mask], 
            minlength=num_bins
        )
        
        computation_time = (time.time() - start_time) * 1000
        logger.debug(f"CIR calculation: {num_bins} bins in {computation_time:.1f}ms")

        return time_axis, cir_discrete

    def calculate_cir_by_reflection_count(self, path_data: pd.DataFrame, params: ChannelParameters,
                                        time_resolution: float = 1e-10, max_delay_factor: float = 1.2,
                                        max_reflections: Optional[int] = None) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """
        Calculate CIR separated by reflection count for detailed multipath analysis

        This method enables detailed analysis of different propagation mechanisms:
        - Reflection count 0: Line-of-Sight (LoS) paths
        - Reflection count 1: Single-bounce paths
        - Reflection count 2+: Multiple-bounce paths

        Args:
            path_data: DataFrame with path information including ReflectionCount
            params: Channel parameters
            time_resolution: Time resolution in seconds (default: 0.1ns)
            max_delay_factor: Factor to extend max delay for time axis
            max_reflections: Maximum reflection count to process (None = auto-detect)

        Returns:
            Dictionary mapping reflection_count -> (time_axis, cir_discrete)
        """
        if len(path_data) == 0:
            return {0: (np.array([0]), np.array([0]))}

        import time
        start_time = time.time()

        # Validate ReflectionCount column exists
        if 'ReflectionCount' not in path_data.columns:
            logger.error("ReflectionCount column not found in path data")
            raise ValueError("ReflectionCount column is required for reflection-count-based CIR calculation")

        # Get unique reflection counts and validate
        reflection_counts = path_data['ReflectionCount'].unique()
        reflection_counts = reflection_counts[np.isfinite(reflection_counts)]  # Remove NaN values
        reflection_counts = reflection_counts[reflection_counts >= 0]  # Remove negative values
        reflection_counts = np.sort(reflection_counts.astype(int))

        if len(reflection_counts) == 0:
            logger.warning("No valid reflection counts found in data")
            return {0: (np.array([0]), np.array([0]))}

        # Apply max_reflections limit if specified
        if max_reflections is not None:
            reflection_counts = reflection_counts[reflection_counts <= max_reflections]

        logger.info(f"Processing CIR for reflection counts: {reflection_counts}")

        # Calculate powers and delays for all paths (vectorized)
        received_powers = self.calculate_powers(path_data, params)
        delays = self.calculate_delays(path_data, params)

        if len(received_powers) == 0 or len(delays) == 0:
            return {0: (np.array([0]), np.array([0]))}

        # Determine global time axis to ensure consistency across all reflection counts
        max_delay = delays.max() * max_delay_factor
        num_bins = int(max_delay / time_resolution) + 1
        global_time_axis = np.arange(num_bins) * time_resolution

        logger.info(f"Global time axis: {num_bins} bins, resolution: {time_resolution*1e9:.1f} ns, "
                   f"max delay: {max_delay*1e9:.1f} ns")

        # Process each reflection count separately
        cir_results = {}
        total_power_all = np.sum(received_powers)

        for refl_count in reflection_counts:
            # Filter paths for this reflection count
            refl_mask = (path_data['ReflectionCount'] == refl_count)
            refl_powers = received_powers[refl_mask]
            refl_delays = delays[refl_mask]

            if len(refl_powers) == 0:
                # No paths for this reflection count
                cir_results[refl_count] = (global_time_axis, np.zeros(num_bins))
                logger.debug(f"Reflection count {refl_count}: 0 paths")
                continue

            # Efficient binning using numpy digitize
            bin_indices = np.digitize(refl_delays, global_time_axis) - 1
            valid_mask = (bin_indices >= 0) & (bin_indices < num_bins)

            # Use bincount for fast aggregation
            cir_discrete = np.bincount(
                bin_indices[valid_mask],
                weights=refl_powers[valid_mask],
                minlength=num_bins
            )

            # Apply 1/N_k averaging for NLoS reflection counts (k > 0)
            if refl_count > 0:
                n_k = np.sum(refl_mask)
                if n_k > 0:
                    cir_discrete = cir_discrete / float(n_k)

            cir_results[refl_count] = (global_time_axis, cir_discrete)

            # Log statistics for this reflection count
            refl_total_power = np.sum(refl_powers)
            power_percentage = (refl_total_power / total_power_all * 100) if total_power_all > 0 else 0

            logger.info(f"Reflection count {refl_count}: {len(refl_powers)} paths, "
                       f"power: {refl_total_power:.2e} W ({power_percentage:.1f}%)")

        computation_time = (time.time() - start_time) * 1000
        logger.info(f"Reflection-count CIR calculation completed in {computation_time:.1f} ms")

        return cir_results

    def get_reflection_count_statistics(self, path_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive statistics for reflection count distribution

        Args:
            path_data: DataFrame with ReflectionCount column

        Returns:
            Dictionary with reflection count statistics
        """
        if 'ReflectionCount' not in path_data.columns:
            return {'error': 'ReflectionCount column not found'}

        refl_counts = path_data['ReflectionCount']
        valid_counts = refl_counts[np.isfinite(refl_counts) & (refl_counts >= 0)]

        if len(valid_counts) == 0:
            return {'error': 'No valid reflection counts found'}

        # Basic statistics
        unique_counts = np.unique(valid_counts.astype(int))
        count_distribution = {}

        for count in unique_counts:
            mask = (refl_counts == count)
            count_distribution[int(count)] = {
                'path_count': int(np.sum(mask)),
                'percentage': float(np.sum(mask) / len(path_data) * 100)
            }

        stats = {
            'total_paths': len(path_data),
            'valid_reflection_paths': len(valid_counts),
            'invalid_reflection_paths': len(path_data) - len(valid_counts),
            'unique_reflection_counts': len(unique_counts),
            'min_reflection_count': int(np.min(unique_counts)),
            'max_reflection_count': int(np.max(unique_counts)),
            'mean_reflection_count': float(np.mean(valid_counts)),
            'median_reflection_count': float(np.median(valid_counts)),
            'reflection_distribution': count_distribution
        }

        return stats
    
    def calculate_luminance_from_rgb(self, radiance_r: np.ndarray, 
                                   radiance_g: np.ndarray, 
                                   radiance_b: np.ndarray,
                                   method: str = 'photometric') -> np.ndarray:
        """
        Calculate luminance from RGB radiance values
        
        Args:
            radiance_r, radiance_g, radiance_b: RGB radiance components (W/(m²·sr))
            method: 'photometric' (ITU-R BT.709), 'average', or 'max'
        
        Returns:
            Luminance array (W/(m²·sr))
        """
        if method == 'photometric':
            # Standard photometric weights (ITU-R BT.709)
            luminance = 0.2126 * radiance_r + 0.7152 * radiance_g + 0.0722 * radiance_b
        elif method == 'average':
            luminance = (radiance_r + radiance_g + radiance_b) / 3.0
        elif method == 'max':
            luminance = np.maximum(np.maximum(radiance_r, radiance_g), radiance_b)
        else:
            raise ValueError(f"Unknown luminance method: {method}")
        
        return luminance
    
    def calculate_led_theoretical_solid_angle(self, static_params: Dict[str, float]) -> float:
        """
        Calculate theoretical LED emission solid angle based on Lambertian order
        
        Args:
            static_params: Static parameters containing lambertian_order
            
        Returns:
            Theoretical emission solid angle (steradians)
        """
        lambertian_order = static_params.get('m_led_lambertian_order', 1.0)
        
        # For Lambertian emitter: Omega = 2*pi * (1 - cos(theta_half))
        # where theta_half is the half-power angle
        # Relationship: m = -ln(2) / ln(cos(theta_half))
        # Solve for theta_half: theta_half = arccos(exp(-ln(2)/m)) = arccos(2^(-1/m))
        
        if lambertian_order <= 0:
            logger.warning(f"Invalid Lambertian order: {lambertian_order}, using 1.0")
            lambertian_order = 1.0
        
        # Calculate half-power angle from Lambertian order
        cos_half_angle = np.power(0.5, 1.0 / lambertian_order)
        
        # Theoretical solid angle for Lambertian emitter
        theoretical_solid_angle = 2 * np.pi * (1 - cos_half_angle)
        
        logger.debug(f"LED theoretical solid angle: {theoretical_solid_angle:.4f} sr "
                    f"(m={lambertian_order:.2f}, half-angle={np.degrees(np.arccos(cos_half_angle)):.1f}°)")
        
        return theoretical_solid_angle

    def calculate_unbiased_powers_complete(self, path_data: pd.DataFrame, 
                                         static_params: Dict[str, float],
                                         luminance_method: str = 'photometric') -> np.ndarray:
        """
        Complete unbiased power calculation using exact Monte Carlo formula
        
        Implements the exact formula from normalization guide:
        P_i = (A × L_i × cos(θ_i) × T_s × g) / PrimaryRayPdfW_i
        
        Args:
            path_data: DataFrame with all required fields including new normalization data
            static_params: Static parameters extracted from CSV header
            luminance_method: Method for RGB to luminance conversion
        
        Returns:
            Array of unbiased received powers (W)
        """
        if len(path_data) == 0:
            return np.array([])
        
        logger.info("Using complete unbiased normalization with exact PDF and radiance")
        
        # Extract required fields
        reception_angles = path_data['ReceptionAngle_rad'].values
        primary_ray_pdf = path_data['PrimaryRayPdfW'].values
        radiance_r = path_data['Radiance_R'].values
        radiance_g = path_data['Radiance_G'].values
        radiance_b = path_data['Radiance_B'].values
        
        # Extract static parameters
        A = static_params['A_receiver_area_m2']
        T_s = static_params['T_s_optical_filter_gain']
        g = static_params['g_optical_concentration']
        
        # Calculate luminance from RGB radiance
        luminance = self.calculate_luminance_from_rgb(
            radiance_r, radiance_g, radiance_b, method=luminance_method
        )
        
        # Geometric factor: cos(reception_angle)
        cos_reception = np.cos(reception_angles)
        
        # Numerical stability: avoid division by very small PDF values
        stable_pdf = np.maximum(primary_ray_pdf, 1e-12)
        
        # Standard Monte Carlo unbiased estimation formula
        # This is the core formula from the normalization guide
        unbiased_powers = (A * luminance * cos_reception * T_s * g) / stable_pdf
        
        # Validate results
        if not np.all(np.isfinite(unbiased_powers)):
            invalid_count = np.sum(~np.isfinite(unbiased_powers))
            logger.warning(f"Found {invalid_count} invalid power values, setting to zero")
            unbiased_powers = np.where(np.isfinite(unbiased_powers), unbiased_powers, 0.0)
        
        # Log computation summary
        total_power = np.sum(unbiased_powers)
        mean_power = np.mean(unbiased_powers)
        logger.info(f"Unbiased calculation: {len(path_data)} paths, "
                   f"total power: {total_power:.2e} W, mean: {mean_power:.2e} W")
        
        # SOLID ANGLE CONSTRAINT CHECK (using mean of 1/pdf)
        # Monte Carlo estimator: E[1/pdf] = domain measure (solid angle)
        # Use sample mean instead of sum to avoid implicit multiplication by N
        solid_angle_weights = 1.0 / stable_pdf
        observed_solid_angle = float(np.mean(solid_angle_weights))
        sample_count = len(solid_angle_weights)
        
        # Get LED theoretical emission solid angle limit
        theoretical_solid_angle = self.calculate_led_theoretical_solid_angle(static_params)
        
        # Check if solid angle constraint is violated with small tolerance
        solid_angle_ratio = observed_solid_angle / theoretical_solid_angle if theoretical_solid_angle > 0 else 1.0
        tolerance = 1e-3
        
        if solid_angle_ratio > 1.0 + tolerance:
            # Apply solid angle normalization
            normalization_factor = 1.0 / solid_angle_ratio
            unbiased_powers = unbiased_powers * normalization_factor
            
            logger.warning(
                f"Solid angle constraint violated! Observed(mean 1/pdf): {observed_solid_angle:.4f} sr, "
                f"LED theoretical: {theoretical_solid_angle:.4f} sr (ratio: {solid_angle_ratio:.3f}, "
                f"samples: {sample_count})"
            )
            logger.info(f"Applied solid angle normalization factor: {normalization_factor:.4f}")
            
            # Update power statistics after normalization
            normalized_total_power = np.sum(unbiased_powers)
            logger.info(f"Power after solid angle normalization: {normalized_total_power:.2e} W")
        else:
            logger.info(
                f"Solid angle constraint satisfied: observed(mean 1/pdf) {observed_solid_angle:.4f} sr / "
                f"theoretical {theoretical_solid_angle:.4f} sr (ratio: {solid_angle_ratio:.3f}, "
                f"samples: {sample_count})"
            )
        
        return unbiased_powers

    def validate_unbiased_calculation(self, powers: np.ndarray, 
                                    path_data: pd.DataFrame,
                                    static_params: Dict[str, float]) -> Dict[str, Any]:
        """
        Comprehensive validation of unbiased calculation results
        
        Args:
            powers: Calculated power array
            path_data: Original path data
            static_params: Static parameters
            
        Returns:
            Dictionary with validation results and statistics
        """
        validation_results = {
            'total_paths': len(powers),
            'finite_powers': np.sum(np.isfinite(powers)),
            'positive_powers': np.sum(powers > 0),
            'zero_powers': np.sum(powers == 0),
            'total_received_power': np.sum(powers),
            'max_power': np.max(powers) if len(powers) > 0 else 0,
            'mean_power': np.mean(powers) if len(powers) > 0 else 0,
            'power_std': np.std(powers) if len(powers) > 0 else 0
        }
        
        # Validate PDF integration (should approximate FOV solid angle)
        if 'PrimaryRayPdfW' in path_data.columns and len(path_data) > 0:
            pdf_values = path_data['PrimaryRayPdfW'].values
            pdf_reciprocal_mean = np.mean(1.0 / pdf_values)
            fov_rad = static_params.get('FOV_receiver_rad', 1.22)
            theoretical_solid_angle = 2 * np.pi * (1 - np.cos(fov_rad / 2))
            
            validation_results['pdf_integration'] = {
                'observed_solid_angle_approx': pdf_reciprocal_mean,
                'theoretical_solid_angle': theoretical_solid_angle,
                'integration_ratio': pdf_reciprocal_mean / theoretical_solid_angle,
                'pdf_min': np.min(pdf_values),
                'pdf_max': np.max(pdf_values),
                'pdf_mean': np.mean(pdf_values)
            }
        
        # Energy conservation check (if total LED power is known)
        led_power_estimate = static_params.get('total_led_power', None)
        if led_power_estimate:
            energy_ratio = validation_results['total_received_power'] / led_power_estimate
            validation_results['energy_conservation'] = {
                'led_power_estimate': led_power_estimate,
                'received_power': validation_results['total_received_power'],
                'energy_ratio': energy_ratio,
                'conservation_ok': 0.01 <= energy_ratio <= 1.0
            }
        
        # Radiance statistics
        if all(col in path_data.columns for col in ['Radiance_R', 'Radiance_G', 'Radiance_B']):
            radiance_r = path_data['Radiance_R'].values
            radiance_g = path_data['Radiance_G'].values
            radiance_b = path_data['Radiance_B'].values
            
            validation_results['radiance_stats'] = {
                'r_mean': np.mean(radiance_r),
                'g_mean': np.mean(radiance_g), 
                'b_mean': np.mean(radiance_b),
                'r_max': np.max(radiance_r),
                'g_max': np.max(radiance_g),
                'b_max': np.max(radiance_b),
                'total_radiance_paths': len(radiance_r)
            }
        
        # Log validation summary
        logger.info(f"Unbiased calculation validation:")
        logger.info(f"  - Total paths: {validation_results['total_paths']}")
        logger.info(f"  - Finite powers: {validation_results['finite_powers']}")
        logger.info(f"  - Positive powers: {validation_results['positive_powers']}")
        logger.info(f"  - Total received: {validation_results['total_received_power']:.2e} W")
        logger.info(f"  - Mean power: {validation_results['mean_power']:.2e} W")
        logger.info(f"  - Power std: {validation_results['power_std']:.2e} W")
        
        return validation_results
    
    def _apply_normalization(self, powers: np.ndarray, total_led_power: float) -> np.ndarray:
        """
        DEPRECATED: Old normalization method with unphysical scaling
        
        This method is kept for backward compatibility but should not be used.
        Use calculate_unbiased_powers_complete instead for proper physics-based calculation.
        
        WARNING: This method violates energy conservation and produces 
        sample-dependent results. It will be removed in future versions.
        """
        logger.warning("Using DEPRECATED normalization method. "
                      "Consider upgrading to unbiased calculation for physical accuracy.")
        
        total_received = np.sum(powers)
        
        if total_received <= 0:
            return powers
        
        if total_received > total_led_power:
            normalization_factor = total_led_power / total_received
            return powers * normalization_factor
        
        return powers

class LoSCalculationEngine:
    """
    Theoretical Line-of-Sight calculation engine
    
    Uses direct analytical formulas for LoS path calculation without
    requiring path-tracing data.
    """
    
    def __init__(self):
        self.LIGHT_SPEED = 3e8
    
    def calculate_los_power(self, led_positions: np.ndarray, led_normals: np.ndarray, 
                           led_powers: np.ndarray, pd_position: np.ndarray, 
                           pd_normal: np.ndarray, params: ChannelParameters) -> Tuple[float, Dict]:
        """
        Calculate LoS power using theoretical formulas
        
        Args:
            led_positions: Array of LED positions (N, 3)
            led_normals: Array of LED normal vectors (N, 3)
            led_powers: Array of LED powers (N,)
            pd_position: PD position (3,)
            pd_normal: PD normal vector (3,)
            params: Channel parameters
            
        Returns:
            Tuple of (total_los_power, geometric_data)
        """
        total_power = 0.0
        geometric_data = {
            'distances': [],
            'emission_angles': [],
            'reception_angles': [],
            'channel_gains': []
        }
        
        for i, (led_pos, led_normal, led_power) in enumerate(zip(led_positions, led_normals, led_powers)):
            # Calculate geometry
            distance_vector = pd_position - led_pos
            distance = np.linalg.norm(distance_vector)
            
            if distance <= 1e-10:
                continue
                
            direction_unit = distance_vector / distance
            
            # Calculate angles
            cos_emission = np.dot(led_normal, direction_unit)
            cos_emission = np.clip(cos_emission, -1.0, 1.0)
            emission_angle = np.arccos(cos_emission)
            
            cos_reception = np.dot(-pd_normal, direction_unit)  
            cos_reception = np.clip(cos_reception, -1.0, 1.0)
            reception_angle = np.arccos(cos_reception)
            
            # Check FOV constraint (assume 180 degree FOV)
            fov_limit = np.pi  # 180 degrees
            if reception_angle > fov_limit:
                continue
                
            # Calculate LoS channel gain
            if cos_emission > 0 and cos_reception > 0:
                lambertian_pattern = np.power(cos_emission, params.lambertian_order)
                distance_attenuation = 1.0 / (distance ** 2)
                
                channel_gain = (
                    (params.lambertian_order + 1) * params.receiver_area_m2 /
                    (2 * np.pi) * lambertian_pattern * distance_attenuation *
                    params.optical_filter_gain * params.optical_concentration * cos_reception
                )
                
                power_contribution = led_power * channel_gain
                total_power += power_contribution
                
                # Store geometric data
                geometric_data['distances'].append(distance)
                geometric_data['emission_angles'].append(emission_angle)
                geometric_data['reception_angles'].append(reception_angle)
                geometric_data['channel_gains'].append(channel_gain)
        
        # Convert lists to arrays
        for key in geometric_data:
            geometric_data[key] = np.array(geometric_data[key])
        
        return total_power, geometric_data
    
    def calculate_los_delay(self, led_positions: np.ndarray, pd_position: np.ndarray) -> float:
        """
        Calculate minimum LoS delay (from closest LED)
        
        Args:
            led_positions: Array of LED positions (N, 3)
            pd_position: PD position (3,)
            
        Returns:
            Minimum propagation delay in seconds
        """
        distances = np.linalg.norm(led_positions - pd_position, axis=1)
        min_distance = np.min(distances)
        return min_distance / self.LIGHT_SPEED

class HybridCalculationEngine:
    """
    Hybrid engine combining LoS theoretical calculations with NLoS path tracing
    
    Provides the best of both worlds: computational efficiency for dominant LoS paths
    and physical accuracy for complex multipath NLoS propagation.
    """
    
    def __init__(self, normalize_power: bool = True):
        self.los_engine = LoSCalculationEngine()
        self.path_engine = VectorizedPathEngine(normalize_power=normalize_power)
    
    def calculate_hybrid_cir(self, path_data: pd.DataFrame, led_config: Dict,
                            pd_config: Dict, params: ChannelParameters,
                            time_resolution: float = 1e-9) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Calculate CIR using hybrid LoS + NLoS approach
        
        Args:
            path_data: NLoS path data
            led_config: LED configuration data
            pd_config: PD configuration data  
            params: Channel parameters
            time_resolution: Time resolution for CIR
            
        Returns:
            Tuple of (time_axis, cir_discrete, analysis_data)
        """
        import time
        start_time = time.time()
        
        analysis_data = {
            'los_power': 0.0,
            'nlos_power': 0.0, 
            'los_delay': 0.0,
            'computation_time_ms': 0.0,
            'paths_processed': len(path_data)
        }
        
        # Extract LED and PD configuration
        led_positions = np.array([led['position'] for led in led_config['light_sources']])
        led_normals = np.array([led['normal_vector'] for led in led_config['light_sources']])
        led_powers = np.array([led['power_W'] for led in led_config['light_sources']])
        
        pd_position = np.array(pd_config['photodetectors'][0]['position'])
        pd_normal = np.array(pd_config['photodetectors'][0]['normal_vector'])
        
        # Calculate LoS power and delay
        los_power, los_geometry = self.los_engine.calculate_los_power(
            led_positions, led_normals, led_powers, pd_position, pd_normal, params
        )
        los_delay = self.los_engine.calculate_los_delay(led_positions, pd_position)
        
        analysis_data['los_power'] = los_power
        analysis_data['los_delay'] = los_delay
        
        # Calculate NLoS powers and delays
        if len(path_data) > 0:
            nlos_powers = self.path_engine.calculate_powers(path_data, params)
            nlos_delays = self.path_engine.calculate_delays(path_data, params)
            analysis_data['nlos_power'] = np.sum(nlos_powers)
        else:
            nlos_powers = np.array([])
            nlos_delays = np.array([])
        
        # Combine LoS and NLoS for CIR calculation
        if los_power > 0:
            combined_powers = np.concatenate([[los_power], nlos_powers])
            combined_delays = np.concatenate([[los_delay], nlos_delays])
        else:
            combined_powers = nlos_powers
            combined_delays = nlos_delays
        
        if len(combined_powers) == 0:
            return np.array([0]), np.array([0]), analysis_data
        
        # Calculate CIR using combined data
        max_delay = combined_delays.max() * 1.2
        num_bins = int(max_delay / time_resolution) + 1
        time_axis = np.arange(num_bins) * time_resolution
        
        # Efficient binning
        bin_indices = np.digitize(combined_delays, time_axis) - 1
        valid_mask = (bin_indices >= 0) & (bin_indices < num_bins)
        
        cir_discrete = np.bincount(
            bin_indices[valid_mask],
            weights=combined_powers[valid_mask],
            minlength=num_bins
        )
        
        analysis_data['computation_time_ms'] = (time.time() - start_time) * 1000
        
        logger.info(f"Hybrid CIR calculation complete: LoS={los_power:.2e}W, NLoS={analysis_data['nlos_power']:.2e}W")
        
        return time_axis, cir_discrete, analysis_data