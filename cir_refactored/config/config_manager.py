#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration Manager Module for CIR Calculator
Provides unified configuration management with strict validation

This module implements comprehensive configuration management supporting
LED sources, photodetectors, system parameters with strict validation,
backward compatibility, and automatic configuration generation.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)

# Custom exceptions for strict error handling
class ConfigurationError(Exception):
    """Raised when configuration validation fails"""
    def __init__(self, message: str, suggestions: Optional[List[str]] = None):
        super().__init__(message)
        self.suggestions = suggestions or []

class UserInputError(Exception):
    """Raised when user input is invalid"""
    def __init__(self, message: str, suggestions: Optional[List[str]] = None):
        super().__init__(message)
        self.suggestions = suggestions or []

@dataclass
class LEDConfiguration:
    """LED light source configuration with validation"""
    id: str
    position: List[float]
    normal_vector: List[float]
    power_W: float
    lambertian_order: float
    half_power_angle_deg: float = 60.0
    
    def __post_init__(self):
        """Validate LED configuration parameters"""
        self._validate_id()
        self._validate_position()
        self._validate_normal_vector()
        self._validate_power()
        self._validate_angles()
    
    def _validate_id(self):
        if not self.id or not isinstance(self.id, str):
            raise ConfigurationError(f"LED ID must be non-empty string, got: {self.id}")
    
    def _validate_position(self):
        if len(self.position) != 3:
            raise ConfigurationError(
                f"LED {self.id}: Position must be 3D coordinate [x,y,z], got {len(self.position)}D"
            )
        if not all(isinstance(x, (int, float)) and np.isfinite(x) for x in self.position):
            raise ConfigurationError(f"LED {self.id}: Position contains invalid values: {self.position}")
    
    def _validate_normal_vector(self):
        if len(self.normal_vector) != 3:
            raise ConfigurationError(
                f"LED {self.id}: Normal vector must be 3D [x,y,z], got {len(self.normal_vector)}D"
            )
        
        normal = np.array(self.normal_vector)
        if not np.all(np.isfinite(normal)):
            raise ConfigurationError(f"LED {self.id}: Normal vector contains invalid values: {self.normal_vector}")
        
        magnitude = np.linalg.norm(normal)
        if not (0.9 <= magnitude <= 1.1):
            raise ConfigurationError(
                f"LED {self.id}: Normal vector not normalized (magnitude={magnitude:.3f}). "
                f"Expected unit vector with magnitude ~1.0",
                suggestions=[
                    f"Normalize to: {(normal / magnitude).tolist()}",
                    "Check normal vector calculation in your LED setup"
                ]
            )
    
    def _validate_power(self):
        if not isinstance(self.power_W, (int, float)) or not np.isfinite(self.power_W):
            raise ConfigurationError(f"LED {self.id}: Power must be finite number, got: {self.power_W}")
        
        if self.power_W <= 0:
            raise ConfigurationError(
                f"LED {self.id}: Power must be positive, got {self.power_W}W",
                suggestions=[
                    "Check LED power rating in datasheet",
                    "Ensure power is in Watts (not mW)"
                ]
            )
        
        if self.power_W > 1000:  # Sanity check for unrealistic power
            logger.warning(f"LED {self.id}: Very high power {self.power_W}W. Verify this is correct.")
    
    def _validate_angles(self):
        if not isinstance(self.lambertian_order, (int, float)) or not np.isfinite(self.lambertian_order):
            raise ConfigurationError(f"LED {self.id}: Lambertian order must be finite number, got: {self.lambertian_order}")
        
        if self.lambertian_order < 0:
            raise ConfigurationError(f"LED {self.id}: Lambertian order must be non-negative, got: {self.lambertian_order}")
        
        if not (0 < self.half_power_angle_deg <= 180):
            raise ConfigurationError(
                f"LED {self.id}: Half power angle must be in (0, 180] degrees, got: {self.half_power_angle_deg}",
                suggestions=[
                    "Check LED datasheet for beam angle specification",
                    "Typical values: 30-120 degrees"
                ]
            )

@dataclass
class PhotoDetectorConfiguration:
    """Photodetector configuration with validation"""
    id: str
    position: List[float]
    normal_vector: List[float]
    area_m2: float
    fov_deg: float
    optical_filter_gain: float = 1.0
    optical_concentration: float = 1.0
    responsivity: float = 0.4
    
    def __post_init__(self):
        """Validate photodetector configuration parameters"""
        self._validate_id()
        self._validate_position()
        self._validate_normal_vector()
        self._validate_area()
        self._validate_fov()
        self._validate_optical_parameters()
    
    def _validate_id(self):
        if not self.id or not isinstance(self.id, str):
            raise ConfigurationError(f"PD ID must be non-empty string, got: {self.id}")
    
    def _validate_position(self):
        if len(self.position) != 3:
            raise ConfigurationError(
                f"PD {self.id}: Position must be 3D coordinate [x,y,z], got {len(self.position)}D"
            )
        if not all(isinstance(x, (int, float)) and np.isfinite(x) for x in self.position):
            raise ConfigurationError(f"PD {self.id}: Position contains invalid values: {self.position}")
    
    def _validate_normal_vector(self):
        if len(self.normal_vector) != 3:
            raise ConfigurationError(
                f"PD {self.id}: Normal vector must be 3D [x,y,z], got {len(self.normal_vector)}D"
            )
        
        normal = np.array(self.normal_vector)
        if not np.all(np.isfinite(normal)):
            raise ConfigurationError(f"PD {self.id}: Normal vector contains invalid values: {self.normal_vector}")
        
        magnitude = np.linalg.norm(normal)
        if not (0.9 <= magnitude <= 1.1):
            raise ConfigurationError(
                f"PD {self.id}: Normal vector not normalized (magnitude={magnitude:.3f}). "
                f"Expected unit vector with magnitude ~1.0",
                suggestions=[
                    f"Normalize to: {(normal / magnitude).tolist()}",
                    "Check normal vector direction (typically pointing up: [0,0,1])"
                ]
            )
    
    def _validate_area(self):
        if not isinstance(self.area_m2, (int, float)) or not np.isfinite(self.area_m2):
            raise ConfigurationError(f"PD {self.id}: Area must be finite number, got: {self.area_m2}")
        
        if self.area_m2 <= 0:
            raise ConfigurationError(
                f"PD {self.id}: Area must be positive, got {self.area_m2} m²",
                suggestions=[
                    "Check photodetector area in datasheet",
                    "Ensure area is in square meters (not mm²)"
                ]
            )
        
        # Sanity checks for realistic PD sizes
        if self.area_m2 < 1e-12:  # < 1 μm²
            raise ConfigurationError(
                f"PD {self.id}: Area {self.area_m2:.2e} m² seems too small",
                suggestions=["Check units: typical PD area is 1e-6 to 1e-4 m²"]
            )
        
        if self.area_m2 > 1e-2:  # > 1 cm²
            logger.warning(f"PD {self.id}: Very large area {self.area_m2:.2e} m². Verify this is correct.")
    
    def _validate_fov(self):
        if not isinstance(self.fov_deg, (int, float)) or not np.isfinite(self.fov_deg):
            raise ConfigurationError(f"PD {self.id}: FOV must be finite number, got: {self.fov_deg}")
        
        if not (0 < self.fov_deg <= 180):
            raise ConfigurationError(
                f"PD {self.id}: FOV must be in (0, 180] degrees, got {self.fov_deg}",
                suggestions=[
                    "Check photodetector FOV specification",
                    "Typical values: 60-180 degrees"
                ]
            )
    
    def _validate_optical_parameters(self):
        for param_name, param_value in [
            ("optical_filter_gain", self.optical_filter_gain),
            ("optical_concentration", self.optical_concentration),
            ("responsivity", self.responsivity)
        ]:
            if not isinstance(param_value, (int, float)) or not np.isfinite(param_value):
                raise ConfigurationError(f"PD {self.id}: {param_name} must be finite number, got: {param_value}")
            
            if param_value <= 0:
                raise ConfigurationError(
                    f"PD {self.id}: {param_name} must be positive, got: {param_value}",
                    suggestions=[f"Typical {param_name} range: 0.1 to 2.0"]
                )

@dataclass
class SystemConfiguration:
    """System-level configuration parameters"""
    output_dir: str = "CIRResult"
    cache_size_mb: float = 500.0
    parallel_workers: int = 8
    memory_limit_mb: float = 4000.0
    quality_threshold: float = 90.0
    time_resolution: float = 1e-9
    refractive_index: float = 1.0
    light_speed: float = 3e8
    compute_los: bool = True
    # New optional parameters with safe defaults
    chunk_size: int = 10000
    memory_safety_ratio: float = 0.8
    memory_estimate_factor: float = 3.0
    allow_memory_overcommit: bool = False
    enable_outlier_filtering: bool = False
    geomproduct_upper_q: float = 0.99
    jointpdf_lower_q: float = 0.01
    disable_quality_validation: bool = False
    # New switch: physical flux summation mode (PDF-independent)
    use_physical_sum_mode: bool = False
    # Parallel plotting configuration
    enable_parallel_plotting: bool = True
    max_plot_workers: int = 4
    plot_sampling_threshold: int = 50000
    enable_plot_sampling: bool = True
    plot_memory_limit_mb: float = 2000.0
    plot_timeout_seconds: float = 300.0
    
    def __post_init__(self):
        """Validate system configuration"""
        if self.cache_size_mb <= 0:
            raise ConfigurationError(f"Cache size must be positive, got: {self.cache_size_mb}MB")
        
        if self.parallel_workers <= 0:
            raise ConfigurationError(f"Parallel workers must be positive, got: {self.parallel_workers}")
        
        if not (50.0 <= self.quality_threshold <= 100.0):
            raise ConfigurationError(
                f"Quality threshold must be 50-100%, got: {self.quality_threshold}%",
                suggestions=["Recommended range: 85-95% for good balance of quality vs efficiency"]
            )
        
        if self.time_resolution <= 0:
            raise ConfigurationError(f"Time resolution must be positive, got: {self.time_resolution}s")
        
        if not (0.5 <= self.refractive_index <= 3.0):
            raise ConfigurationError(
                f"Refractive index must be realistic (0.5-3.0), got: {self.refractive_index}",
                suggestions=["Air: 1.0, Glass: ~1.5, Water: ~1.33"]
            )

        # Basic validation for new parameters
        if self.chunk_size <= 0:
            raise ConfigurationError(f"chunk_size must be positive, got: {self.chunk_size}")
        if not (0.1 <= self.memory_safety_ratio <= 1.0):
            raise ConfigurationError(f"memory_safety_ratio must be in [0.1,1.0], got: {self.memory_safety_ratio}")
        if not (0.5 <= self.memory_estimate_factor <= 10.0):
            raise ConfigurationError(f"memory_estimate_factor must be in [0.5,10], got: {self.memory_estimate_factor}")
        if not (0.5 <= self.geomproduct_upper_q < 1.0):
            raise ConfigurationError(f"geomproduct_upper_q must be in [0.5,1), got: {self.geomproduct_upper_q}")
        if not (0.0 <= self.jointpdf_lower_q < 0.5):
            raise ConfigurationError(f"jointpdf_lower_q must be in [0,0.5), got: {self.jointpdf_lower_q}")

        # Validate parallel plotting configuration
        if self.max_plot_workers <= 0:
            raise ConfigurationError(f"max_plot_workers must be positive, got: {self.max_plot_workers}")
        if self.max_plot_workers > 16:  # Reasonable upper limit
            logger.warning(f"max_plot_workers {self.max_plot_workers} is very high, consider reducing")

        if self.plot_sampling_threshold <= 0:
            raise ConfigurationError(f"plot_sampling_threshold must be positive, got: {self.plot_sampling_threshold}")

        if self.plot_memory_limit_mb <= 0:
            raise ConfigurationError(f"plot_memory_limit_mb must be positive, got: {self.plot_memory_limit_mb}")

        if self.plot_timeout_seconds <= 0:
            raise ConfigurationError(f"plot_timeout_seconds must be positive, got: {self.plot_timeout_seconds}")
        if self.plot_timeout_seconds < 30:
            logger.warning(f"plot_timeout_seconds {self.plot_timeout_seconds} is very short, plots may timeout")

@dataclass
class ExportConfiguration:
    """Export and output configuration"""
    formats: List[str] = field(default_factory=lambda: ["csv", "json", "png"])
    compression: bool = True
    include_metadata: bool = True
    decimal_precision: int = 6
    
    def __post_init__(self):
        """Validate export configuration"""
        supported_formats = {"csv", "json", "hdf5", "excel", "png", "pdf", "svg"}
        invalid_formats = set(self.formats) - supported_formats
        
        if invalid_formats:
            raise ConfigurationError(
                f"Unsupported export formats: {invalid_formats}",
                suggestions=[f"Supported formats: {', '.join(sorted(supported_formats))}"]
            )
        
        if not (1 <= self.decimal_precision <= 15):
            raise ConfigurationError(
                f"Decimal precision must be 1-15, got: {self.decimal_precision}",
                suggestions=["Recommended: 6 for balance of precision vs file size"]
            )

@dataclass
class CIRConfiguration:
    """Complete CIR calculator configuration"""
    system: SystemConfiguration
    led_sources: List[LEDConfiguration]
    photodetectors: List[PhotoDetectorConfiguration]
    export: ExportConfiguration
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate complete configuration"""
        if not self.led_sources:
            raise ConfigurationError(
                "At least one LED source must be configured",
                suggestions=[
                    "Add LED configuration in 'led_sources' section",
                    "Check example configuration files"
                ]
            )
        
        if not self.photodetectors:
            raise ConfigurationError(
                "At least one photodetector must be configured",
                suggestions=[
                    "Add PD configuration in 'photodetectors' section", 
                    "Check example configuration files"
                ]
            )
        
        # Check for duplicate IDs
        led_ids = [led.id for led in self.led_sources]
        if len(led_ids) != len(set(led_ids)):
            duplicates = [id for id in led_ids if led_ids.count(id) > 1]
            raise ConfigurationError(f"Duplicate LED IDs found: {set(duplicates)}")
        
        pd_ids = [pd.id for pd in self.photodetectors]
        if len(pd_ids) != len(set(pd_ids)):
            duplicates = [id for id in pd_ids if pd_ids.count(id) > 1]
            raise ConfigurationError(f"Duplicate PD IDs found: {set(duplicates)}")

class ConfigManager:
    """
    Unified configuration manager with strict validation
    
    Provides comprehensive configuration management including:
    - Automatic default configuration generation
    - Strict parameter validation
    - Legacy configuration file compatibility
    - Configuration migration and upgrading
    """
    
    def __init__(self, config_file: Optional[Path] = None):
        """
        Initialize configuration manager
        
        Args:
            config_file: Path to configuration file (None = auto-generate)
        """
        self.config_file = Path(config_file) if config_file else Path("cir_config.json")
        self.config: Optional[CIRConfiguration] = None
    
    def load_or_create_configuration(self) -> CIRConfiguration:
        """
        Load configuration from file or create default
        
        Returns:
            Validated CIR configuration
            
        Raises:
            ConfigurationError: If configuration is invalid
            UserInputError: If file access fails
        """
        if self.config_file.exists():
            logger.info(f"Loading configuration from: {self.config_file}")
            self.config = self._load_configuration_file()
        else:
            logger.info(f"Configuration file not found: {self.config_file}")
            logger.info("Creating default configuration...")
            self.config = self._create_default_configuration()
            self._save_configuration()
            logger.info(f"Default configuration saved to: {self.config_file}")
        
        return self.config
    
    def _load_configuration_file(self) -> CIRConfiguration:
        """Load and validate configuration from JSON file"""
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            
            # Check for legacy format and convert if needed
            if self._is_legacy_format(config_dict):
                logger.info("Detected legacy configuration format, converting...")
                config_dict = self._convert_legacy_configuration(config_dict)
            
            return self._parse_configuration_dict(config_dict)
            
        except json.JSONDecodeError as e:
            raise UserInputError(
                f"Invalid JSON in configuration file: {e}",
                suggestions=[
                    "Check JSON syntax (commas, brackets, quotes)",
                    "Use JSON validator tool",
                    "Regenerate default configuration"
                ]
            )
        except FileNotFoundError:
            raise UserInputError(
                f"Configuration file not found: {self.config_file}",
                suggestions=[
                    "Check file path",
                    "Run with default configuration first"
                ]
            )
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration: {e}")
    
    def _parse_configuration_dict(self, config_dict: Dict[str, Any]) -> CIRConfiguration:
        """Parse configuration dictionary into validated objects"""
        try:
            # Parse system configuration
            system_dict = config_dict.get("system", {})
            system_config = SystemConfiguration(**system_dict)
            
            # Parse LED sources
            led_sources = []
            for led_dict in config_dict.get("led_sources", []):
                led_config = LEDConfiguration(**led_dict)
                led_sources.append(led_config)
            
            # Parse photodetectors  
            photodetectors = []
            for pd_dict in config_dict.get("photodetectors", []):
                pd_config = PhotoDetectorConfiguration(**pd_dict)
                photodetectors.append(pd_config)
            
            # Parse export configuration
            export_dict = config_dict.get("export", {})
            export_config = ExportConfiguration(**export_dict)
            
            # Create complete configuration
            return CIRConfiguration(
                system=system_config,
                led_sources=led_sources,
                photodetectors=photodetectors,
                export=export_config,
                metadata=config_dict.get("metadata", {})
            )
            
        except TypeError as e:
            raise ConfigurationError(f"Invalid configuration parameters: {e}")
        except Exception as e:
            raise ConfigurationError(f"Configuration parsing failed: {e}")
    
    def _create_default_configuration(self) -> CIRConfiguration:
        """Create default configuration with example LED and PD"""
        return CIRConfiguration(
            system=SystemConfiguration(),
            led_sources=[
                LEDConfiguration(
                    id="LED_1",
                    position=[0.0, 0.0, 3.0],
                    normal_vector=[0.0, 0.0, -1.0],
                    power_W=1.0,
                    lambertian_order=1.0,
                    half_power_angle_deg=60.0
                )
            ],
            photodetectors=[
                PhotoDetectorConfiguration(
                    id="PD_1", 
                    position=[1.0, 1.0, 0.0],
                    normal_vector=[0.0, 0.0, 1.0],
                    area_m2=1e-6,
                    fov_deg=180.0
                )
            ],
            export=ExportConfiguration(),
            metadata={
                "created_at": datetime.now().isoformat(),
                "version": "2.0",
                "description": "Default CIR calculator configuration"
            }
        )
    
    def _save_configuration(self):
        """Save configuration to JSON file"""
        try:
            config_dict = {
                "metadata": self.config.metadata,
                "system": asdict(self.config.system),
                "led_sources": [asdict(led) for led in self.config.led_sources],
                "photodetectors": [asdict(pd) for pd in self.config.photodetectors],
                "export": asdict(self.config.export)
            }
            
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            raise ConfigurationError(f"Failed to save configuration: {e}")
    
    def _is_legacy_format(self, config_dict: Dict[str, Any]) -> bool:
        """Check if configuration is in legacy format"""
        # Legacy format detection heuristics
        legacy_indicators = [
            "light_sources" in config_dict,  # Old key name
            "system_parameters" in config_dict,  # Old structure
            any("power_mW" in item for item in config_dict.get("light_sources", [])),  # Old units
        ]
        return any(legacy_indicators)
    
    def _convert_legacy_configuration(self, legacy_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Convert legacy configuration format to new format"""
        converted = {
            "metadata": {
                "converted_from": "legacy",
                "converted_at": datetime.now().isoformat(),
                "version": "2.0"
            },
            "system": {},
            "led_sources": [],
            "photodetectors": [],
            "export": {"formats": ["csv", "json", "png"]}
        }
        
        # Convert light sources
        for old_led in legacy_dict.get("light_sources", []):
            new_led = {
                "id": old_led.get("id", "LED_1"),
                "position": old_led.get("position", [0, 0, 3]),
                "normal_vector": old_led.get("normal_vector", [0, 0, -1]),
                "power_W": old_led.get("power_W", old_led.get("power_mW", 1000) / 1000),
                "lambertian_order": old_led.get("lambertian_order", 1.0),
                "half_power_angle_deg": old_led.get("half_power_angle_deg", 60.0)
            }
            converted["led_sources"].append(new_led)
        
        # Convert photodetectors
        for old_pd in legacy_dict.get("photodetectors", []):
            new_pd = {
                "id": old_pd.get("id", "PD_1"),
                "position": old_pd.get("position", [1, 1, 0]),
                "normal_vector": old_pd.get("normal_vector", [0, 0, 1]),
                "area_m2": old_pd.get("area_m2", 1e-6),
                "fov_deg": old_pd.get("fov_deg", 180.0),
                "optical_filter_gain": old_pd.get("optical_filter_gain", 1.0),
                "optical_concentration": old_pd.get("optical_concentration", 1.0)
            }
            converted["photodetectors"].append(new_pd)
        
        # Convert system parameters
        old_system = legacy_dict.get("system_parameters", {})
        converted["system"] = {
            "refractive_index": old_system.get("refractive_index", 1.0),
            "quality_threshold": 90.0,  # New parameter
            "time_resolution": 1e-9  # New parameter
        }
        
        logger.info("Legacy configuration converted successfully")
        return converted
    
    def validate_configuration_file(self, file_path: Path) -> bool:
        """
        Validate configuration file without loading
        
        Args:
            file_path: Path to configuration file
            
        Returns:
            True if valid, raises ConfigurationError if invalid
        """
        temp_manager = ConfigManager(file_path)
        try:
            temp_manager.load_or_create_configuration()
            return True
        except (ConfigurationError, UserInputError):
            raise
    
    def get_channel_parameters(self) -> Dict[str, Any]:
        """Extract channel parameters for calculation engines"""
        if not self.config:
            raise RuntimeError("Configuration not loaded")
        
        return {
            "refractive_index": self.config.system.refractive_index,
            "light_speed": self.config.system.light_speed,
            "time_resolution": self.config.system.time_resolution
        }
    
    def get_system_limits(self) -> Dict[str, Any]:
        """Get system resource limits"""
        if not self.config:
            raise RuntimeError("Configuration not loaded")
        
        return {
            "memory_limit_mb": self.config.system.memory_limit_mb,
            "cache_size_mb": self.config.system.cache_size_mb,
            "parallel_workers": self.config.system.parallel_workers,
            "quality_threshold": self.config.system.quality_threshold
        }