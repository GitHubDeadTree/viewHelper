#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Line-of-Sight (LoS) Calculator Module
Implements theoretical VLC channel calculations for direct line-of-sight paths

This module provides pure theoretical LoS calculations independent of path tracing data,
using geometric channel modeling and Lambertian radiation patterns for optimal
computational efficiency and physical accuracy.

Author: AI Assistant  
Date: 2025-01-22
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class LEDConfiguration:
    """LED light source configuration"""
    id: str
    position: np.ndarray
    normal_vector: np.ndarray
    power_W: float
    lambertian_order: float
    half_power_angle_deg: float = 60.0
    
    @property
    def lambertian_order_calculated(self) -> float:
        """Calculate Lambertian order from half-power angle"""
        if hasattr(self, '_lambertian_order_calculated'):
            return self._lambertian_order_calculated
        
        half_angle_rad = np.radians(self.half_power_angle_deg)
        cos_half_angle = np.cos(half_angle_rad)

        # Avoid log(0) and very small values that could cause numerical issues
        if cos_half_angle <= 1e-10 or cos_half_angle >= 1.0:
            # For very wide angles (close to 90°) or invalid angles, use a default order
            self._lambertian_order_calculated = 1.0
        else:
            self._lambertian_order_calculated = -np.log(2) / np.log(cos_half_angle)
        return self._lambertian_order_calculated

@dataclass
class PhotoDetectorConfiguration:
    """Photodetector configuration"""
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

@dataclass
class LoSGeometry:
    """Geometric parameters for LoS path"""
    distance_m: float
    emission_angle_rad: float
    reception_angle_rad: float
    led_id: str
    pd_id: str

@dataclass
class LoSChannelGain:
    """LoS channel gain components"""
    geometric_gain: float
    lambertian_gain: float
    receiver_gain: float
    total_gain: float
    attenuation_factor: float = 1.0

@dataclass
class LoSCalculationResult:
    """Results from LoS calculation"""
    received_powers: np.ndarray
    propagation_delays: np.ndarray
    channel_gains: np.ndarray
    geometric_data: List[LoSGeometry]
    computation_time_ms: float
    
    @property
    def total_power(self) -> float:
        """Total received power from all LoS paths"""
        return np.sum(self.received_powers)

class LoSCalculator:
    """
    High-performance Line-of-Sight calculator for VLC systems
    
    Implements theoretical channel calculations using:
    - Geometric channel modeling
    - Lambertian radiation patterns  
    - Photodetector field-of-view constraints
    - Multi-LED multi-PD configurations
    """
    
    def __init__(self, light_speed: float = 3e8, refractive_index: float = 1.0):
        """
        Initialize LoS calculator
        
        Args:
            light_speed: Speed of light in m/s
            refractive_index: Medium refractive index
        """
        self.light_speed = light_speed
        self.refractive_index = refractive_index
        
        # Cache for performance optimization
        self._geometry_cache: Dict[str, LoSGeometry] = {}
        self._gain_cache: Dict[str, LoSChannelGain] = {}
    
    def calculate_geometry(self, led: LEDConfiguration, 
                         pd: PhotoDetectorConfiguration) -> LoSGeometry:
        """
        Calculate geometric parameters for LED-PD pair
        
        Args:
            led: LED configuration
            pd: Photodetector configuration
            
        Returns:
            LoSGeometry: Geometric parameters
        """
        cache_key = f"{led.id}_{pd.id}"
        if cache_key in self._geometry_cache:
            return self._geometry_cache[cache_key]
        
        # Calculate distance and direction vector
        distance_vector = pd.position - led.position
        distance = np.linalg.norm(distance_vector)
        
        if distance < 1e-10:
            logger.warning(f"LED {led.id} and PD {pd.id} have identical positions")
            distance = 1e-10
        
        direction_unit = distance_vector / distance
        
        # Calculate emission angle (LED normal vs direction to PD)
        cos_phi = np.dot(led.normal_vector, direction_unit)
        cos_phi = np.clip(cos_phi, -1.0, 1.0)
        emission_angle = np.arccos(abs(cos_phi))
        
        # Calculate reception angle (PD normal vs direction from LED)
        cos_psi = np.dot(pd.normal_vector, -direction_unit)
        cos_psi = np.clip(cos_psi, -1.0, 1.0)
        reception_angle = np.arccos(abs(cos_psi))
        
        geometry = LoSGeometry(
            distance_m=distance,
            emission_angle_rad=emission_angle,
            reception_angle_rad=reception_angle,
            led_id=led.id,
            pd_id=pd.id
        )
        
        self._geometry_cache[cache_key] = geometry
        return geometry
    
    def calculate_channel_gain(self, led: LEDConfiguration,
                              pd: PhotoDetectorConfiguration,
                              geometry: LoSGeometry) -> LoSChannelGain:
        """
        Calculate VLC channel gain for LoS path
        
        Args:
            led: LED configuration
            pd: Photodetector configuration
            geometry: Geometric parameters
            
        Returns:
            LoSChannelGain: Channel gain components
        """
        cache_key = f"{led.id}_{pd.id}_{geometry.distance_m:.6f}"
        if cache_key in self._gain_cache:
            return self._gain_cache[cache_key]
        
        # Check field-of-view constraint
        if geometry.reception_angle_rad > pd.fov_rad / 2:
            # Outside PD field of view
            gain = LoSChannelGain(
                geometric_gain=0.0,
                lambertian_gain=0.0,
                receiver_gain=0.0,
                total_gain=0.0
            )
            self._gain_cache[cache_key] = gain
            return gain
        
        # Lambertian radiation pattern
        cos_phi = np.cos(geometry.emission_angle_rad)
        lambertian_order = led.lambertian_order_calculated
        lambertian_gain = (lambertian_order + 1) / (2 * np.pi) * (cos_phi ** lambertian_order)
        
        # Geometric factor
        cos_psi = np.cos(geometry.reception_angle_rad)
        geometric_gain = pd.area_m2 * cos_psi / (geometry.distance_m ** 2)
        
        # Receiver optical gains
        receiver_gain = pd.optical_filter_gain * pd.optical_concentration
        
        # Total channel gain
        total_gain = lambertian_gain * geometric_gain * receiver_gain
        
        gain = LoSChannelGain(
            geometric_gain=geometric_gain,
            lambertian_gain=lambertian_gain,
            receiver_gain=receiver_gain,
            total_gain=total_gain
        )
        
        self._gain_cache[cache_key] = gain
        return gain
    
    def calculate_received_power(self, led: LEDConfiguration,
                               pd: PhotoDetectorConfiguration) -> Tuple[float, LoSGeometry]:
        """
        Calculate received power for single LED-PD pair
        
        Args:
            led: LED configuration
            pd: Photodetector configuration
            
        Returns:
            Tuple of (received_power, geometry)
        """
        geometry = self.calculate_geometry(led, pd)
        gain = self.calculate_channel_gain(led, pd, geometry)
        
        received_power = led.power_W * gain.total_gain
        return received_power, geometry
    
    def calculate_propagation_delay(self, geometry: LoSGeometry) -> float:
        """
        Calculate propagation delay for LoS path
        
        Args:
            geometry: Geometric parameters
            
        Returns:
            Propagation delay in seconds
        """
        return geometry.distance_m / (self.light_speed / self.refractive_index)
    
    def calculate_multi_led_powers(self, leds: List[LEDConfiguration],
                                 pd: PhotoDetectorConfiguration) -> LoSCalculationResult:
        """
        Calculate received powers from multiple LEDs to single PD
        
        Args:
            leds: List of LED configurations
            pd: Photodetector configuration
            
        Returns:
            LoSCalculationResult: Complete calculation results
        """
        import time
        start_time = time.time()
        
        powers = []
        delays = []
        gains = []
        geometries = []
        
        for led in leds:
            power, geometry = self.calculate_received_power(led, pd)
            delay = self.calculate_propagation_delay(geometry)
            gain = self.calculate_channel_gain(led, pd, geometry)
            
            powers.append(power)
            delays.append(delay)
            gains.append(gain.total_gain)
            geometries.append(geometry)
        
        computation_time = (time.time() - start_time) * 1000
        
        return LoSCalculationResult(
            received_powers=np.array(powers),
            propagation_delays=np.array(delays),
            channel_gains=np.array(gains),
            geometric_data=geometries,
            computation_time_ms=computation_time
        )
    
    def calculate_full_system(self, leds: List[LEDConfiguration],
                            pds: List[PhotoDetectorConfiguration]) -> Dict[str, LoSCalculationResult]:
        """
        Calculate LoS channels for full LED-PD system
        
        Args:
            leds: List of LED configurations
            pds: List of photodetector configurations
            
        Returns:
            Dictionary mapping PD IDs to calculation results
        """
        results = {}
        
        for pd in pds:
            result = self.calculate_multi_led_powers(leds, pd)
            results[pd.id] = result
        
        return results
    
    def validate_configuration(self, leds: List[LEDConfiguration],
                             pds: List[PhotoDetectorConfiguration]) -> Dict[str, List[str]]:
        """
        Validate LED and PD configurations
        
        Args:
            leds: List of LED configurations
            pds: List of photodetector configurations
            
        Returns:
            Dictionary of validation issues by category
        """
        issues = {
            'led_issues': [],
            'pd_issues': [],
            'geometry_warnings': []
        }
        
        # Validate LEDs
        for led in leds:
            if led.power_W <= 0:
                issues['led_issues'].append(f"LED {led.id}: Invalid power {led.power_W}W")
            
            if np.linalg.norm(led.normal_vector) < 0.9:
                issues['led_issues'].append(f"LED {led.id}: Normal vector not normalized")
            
            if led.lambertian_order < 0:
                issues['led_issues'].append(f"LED {led.id}: Invalid Lambertian order")
        
        # Validate PDs
        for pd in pds:
            if pd.area_m2 <= 0:
                issues['pd_issues'].append(f"PD {pd.id}: Invalid area {pd.area_m2}m²")
            
            if pd.fov_deg <= 0 or pd.fov_deg > 180:
                issues['pd_issues'].append(f"PD {pd.id}: Invalid FOV {pd.fov_deg}°")
            
            if np.linalg.norm(pd.normal_vector) < 0.9:
                issues['pd_issues'].append(f"PD {pd.id}: Normal vector not normalized")
        
        # Check geometric feasibility
        for led in leds:
            for pd in pds:
                geometry = self.calculate_geometry(led, pd)
                if geometry.distance_m < 0.01:  # 1cm minimum
                    issues['geometry_warnings'].append(
                        f"LED {led.id} - PD {pd.id}: Very short distance {geometry.distance_m:.3f}m"
                    )
                
                if geometry.distance_m > 100:  # 100m maximum
                    issues['geometry_warnings'].append(
                        f"LED {led.id} - PD {pd.id}: Very long distance {geometry.distance_m:.1f}m"
                    )
        
        return issues
    
    def clear_cache(self):
        """Clear internal calculation caches"""
        self._geometry_cache.clear()
        self._gain_cache.clear()
    
    def get_cache_statistics(self) -> Dict[str, int]:
        """Get cache usage statistics"""
        return {
            'geometry_cache_size': len(self._geometry_cache),
            'gain_cache_size': len(self._gain_cache)
        }