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
from typing import Dict, List, Tuple, Optional, Union, Protocol
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp

logger = logging.getLogger(__name__)

@dataclass
class ChannelParameters:
    """VLC channel parameters for calculations"""
    led_power_W: float
    receiver_area_m2: float
    optical_filter_gain: float
    optical_concentration: float
    lambertian_order: float
    refractive_index: float = 1.0
    light_speed: float = 3e8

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
        Calculate received powers using vectorized VLC channel model
        
        Args:
            path_data: DataFrame with path information
            params: Channel parameters
            
        Returns:
            Array of received powers for each path
        """
        if len(path_data) == 0:
            return np.array([])
        
        import time
        start_time = time.time()
        
        # Extract path parameters (vectorized)
        distances = path_data['PathLength_m'].values
        emission_angles = path_data['EmissionAngle_rad'].values  
        reception_angles = path_data['ReceptionAngle_rad'].values
        reflectance_products = path_data['ReflectanceProduct'].values
        emitted_powers = path_data['OriginalEmittedPower_W'].values
        
        # Vectorized VLC channel calculation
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
                     time_resolution: float = 1e-9, max_delay_factor: float = 1.2) -> Tuple[np.ndarray, np.ndarray]:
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
    
    def _apply_normalization(self, powers: np.ndarray, total_led_power: float) -> np.ndarray:
        """Apply power normalization to ensure energy conservation"""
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