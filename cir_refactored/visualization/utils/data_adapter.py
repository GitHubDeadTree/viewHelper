#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Adapter and Optimization Utilities for CIR Visualization System
Provides data preprocessing, validation, and performance optimization

This module handles data transformation, validation, sampling, and optimization
to ensure efficient and accurate visualization of CIR analysis results.

Author: AI Assistant  
Date: 2025-08-31
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
from dataclasses import dataclass, field
import logging
import time
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from functools import lru_cache

logger = logging.getLogger(__name__)

@dataclass
class DataValidationResult:
    """Results from data validation"""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)
    data_quality_score: float = 0.0

    def add_error(self, message: str) -> None:
        """Add validation error"""
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """Add validation warning"""
        self.warnings.append(message)

    def add_suggestion(self, message: str) -> None:
        """Add validation suggestion"""
        self.suggestions.append(message)

    def add_info(self, message: str) -> None:
        """Add informational message"""
        self.info.append(message)

@dataclass
class SamplingConfig:
    """Configuration for data sampling"""
    method: str = 'systematic'  # 'systematic', 'random', 'stratified'
    max_points: int = 10000
    preserve_extremes: bool = True
    min_samples_per_group: int = 100
    quality_threshold: float = 0.95

@dataclass
class OptimizationResult:
    """Results from data optimization"""
    original_size: int
    optimized_size: int
    compression_ratio: float
    optimization_time_ms: float
    quality_preserved: bool
    method_used: str

class DataValidator:
    """Comprehensive data validation for CIR visualization"""
    
    def __init__(self):
        self.validation_rules = {
            'required_fields': self._validate_required_fields,
            'data_types': self._validate_data_types,
            'value_ranges': self._validate_value_ranges,
            'data_consistency': self._validate_data_consistency,
            'statistical_properties': self._validate_statistical_properties
        }
    
    def validate(self, data: Dict[str, Any], plot_type: str = 'general') -> DataValidationResult:
        """
        Comprehensive data validation
        
        Args:
            data: Input data dictionary
            plot_type: Type of plot being generated
            
        Returns:
            Validation result with errors, warnings, and suggestions
        """
        result = DataValidationResult(is_valid=True)
        
        # Run all validation rules
        for rule_name, rule_func in self.validation_rules.items():
            try:
                rule_func(data, result, plot_type)
            except Exception as e:
                result.add_error(f"Validation rule '{rule_name}' failed: {e}")
        
        # Calculate quality score
        result.data_quality_score = self._calculate_quality_score(data, result)
        
        logger.info(f"Data validation completed - Valid: {result.is_valid}, "
                   f"Quality: {result.data_quality_score:.2f}")
        
        return result
    
    def _validate_required_fields(self, data: Dict[str, Any], 
                                result: DataValidationResult, plot_type: str) -> None:
        """Validate presence of required fields"""
        common_fields = ['time_axis', 'received_powers', 'propagation_delays']
        
        # Plot-specific requirements
        field_requirements = {
            'cir': ['time_axis', 'cir_discrete'],
            'angle': ['EmissionAngle_rad', 'ReceptionAngle_rad'],
            'power': ['received_powers'],
            'relationship': ['EmissionAngle_rad', 'ReceptionAngle_rad', 'ReceivedPower'],
            'path': ['PathLength_m']
        }
        
        required_fields = field_requirements.get(plot_type, common_fields)
        
        for field in required_fields:
            if field not in data:
                result.add_error(f"Required field missing: {field}")
            elif data[field] is None:
                result.add_error(f"Required field is None: {field}")
            elif hasattr(data[field], '__len__') and len(data[field]) == 0:
                result.add_warning(f"Required field is empty: {field}")
    
    def _validate_data_types(self, data: Dict[str, Any], 
                           result: DataValidationResult, plot_type: str) -> None:
        """Validate data types and convertibility"""
        for key, value in data.items():
            if value is None:
                continue
            
            # Check if numeric data is convertible to numpy array
            if isinstance(value, (list, tuple, pd.Series, np.ndarray)):
                try:
                    array_data = np.asarray(value)
                    
                    # Check for numeric data
                    if key in ['EmissionAngle_rad', 'ReceptionAngle_rad', 'PathLength_m', 
                              'ReceivedPower', 'time_axis', 'cir_discrete']:
                        if not np.issubdtype(array_data.dtype, np.number):
                            result.add_error(f"Field '{key}' must contain numeric data")
                        elif np.any(~np.isfinite(array_data)):
                            inf_count = np.sum(np.isinf(array_data))
                            nan_count = np.sum(np.isnan(array_data))
                            result.add_warning(f"Field '{key}' contains {inf_count} inf "
                                             f"and {nan_count} NaN values")
                
                except (ValueError, TypeError) as e:
                    result.add_error(f"Cannot convert field '{key}' to array: {e}")
    
    def _validate_value_ranges(self, data: Dict[str, Any], 
                             result: DataValidationResult, plot_type: str) -> None:
        """Validate value ranges for physical consistency"""
        range_checks = {
            'EmissionAngle_rad': (0, np.pi/2),
            'ReceptionAngle_rad': (0, np.pi/2),
            'PathLength_m': (0, np.inf),
            'ReceivedPower': (0, np.inf),
            'ReflectionCount': (0, 100)
        }
        
        for field, (min_val, max_val) in range_checks.items():
            if field in data and data[field] is not None:
                try:
                    values = np.asarray(data[field])
                    
                    if np.any(values < min_val):
                        count = np.sum(values < min_val)
                        result.add_error(f"Field '{field}' has {count} values below {min_val}")
                    
                    if np.any(values > max_val):
                        count = np.sum(values > max_val)
                        result.add_error(f"Field '{field}' has {count} values above {max_val}")
                        
                except Exception as e:
                    result.add_warning(f"Could not validate range for '{field}': {e}")
    
    def _validate_data_consistency(self, data: Dict[str, Any], 
                                 result: DataValidationResult, plot_type: str) -> None:
        """Validate data consistency across related fields"""
        # Check array length consistency
        numeric_arrays = {}
        
        for key, value in data.items():
            if isinstance(value, (list, tuple, pd.Series, np.ndarray)):
                try:
                    array_data = np.asarray(value)
                    if array_data.ndim == 1:  # Only 1D arrays
                        numeric_arrays[key] = len(array_data)
                except:
                    continue
        
        if len(numeric_arrays) > 1:
            # Group arrays by expected logical groupings for CIR data
            path_data_arrays = {}
            cir_data_arrays = {}

            for key, length in numeric_arrays.items():
                # CIR-specific arrays (time domain data)
                if key in ['time_axis', 'cir_discrete']:
                    cir_data_arrays[key] = length
                # Path data arrays (per-path data)
                else:
                    path_data_arrays[key] = length

            # Check consistency within each group
            if len(path_data_arrays) > 1:
                path_lengths = list(path_data_arrays.values())
                if not all(length == path_lengths[0] for length in path_lengths):
                    result.add_error(f"Inconsistent path data array lengths: {path_data_arrays}")

            if len(cir_data_arrays) > 1:
                cir_lengths = list(cir_data_arrays.values())
                if not all(length == cir_lengths[0] for length in cir_lengths):
                    result.add_error(f"Inconsistent CIR data array lengths: {cir_data_arrays}")

            # CIR arrays are expected to be different length than path arrays - this is normal
            if path_data_arrays and cir_data_arrays:
                path_length = list(path_data_arrays.values())[0]
                cir_length = list(cir_data_arrays.values())[0]
                result.add_info(f"CIR discretized to {cir_length} time points from {path_length} paths")
        
        # Physical consistency checks
        if 'PathLength_m' in data and 'propagation_delays' in data:
            try:
                path_lengths = np.asarray(data['PathLength_m'])
                delays = np.asarray(data['propagation_delays'])
                
                # Check if delays are reasonable for path lengths (c = 3e8 m/s)
                expected_delays = path_lengths / 3e8
                delay_ratios = delays / expected_delays
                
                if np.any(delay_ratios < 0.9) or np.any(delay_ratios > 1.1):
                    outlier_count = np.sum((delay_ratios < 0.9) | (delay_ratios > 1.1))
                    result.add_warning(f"Potentially inconsistent path lengths and delays "
                                     f"({outlier_count} outliers)")
                    
            except Exception as e:
                result.add_warning(f"Could not validate path length consistency: {e}")
    
    def _validate_statistical_properties(self, data: Dict[str, Any], 
                                       result: DataValidationResult, plot_type: str) -> None:
        """Validate statistical properties of the data"""
        for key, value in data.items():
            if isinstance(value, (list, tuple, pd.Series, np.ndarray)):
                try:
                    array_data = np.asarray(value)
                    
                    if not np.issubdtype(array_data.dtype, np.number):
                        continue
                    
                    # Check for reasonable statistical properties
                    if len(array_data) > 0:
                        mean_val = np.mean(array_data[np.isfinite(array_data)])
                        std_val = np.std(array_data[np.isfinite(array_data)])
                        
                        # Check for potential issues
                        if std_val == 0 and len(array_data) > 1:
                            result.add_warning(f"Field '{key}' has zero variance (constant values)")
                        
                        # Check for extreme outliers (beyond 5 standard deviations)
                        if std_val > 0:
                            z_scores = np.abs(array_data - mean_val) / std_val
                            outlier_count = np.sum(z_scores > 5)
                            
                            if outlier_count > 0:
                                result.add_suggestion(f"Field '{key}' has {outlier_count} "
                                                    "extreme outliers (>5σ)")
                
                except Exception as e:
                    result.add_warning(f"Could not validate statistics for '{key}': {e}")
    
    def _calculate_quality_score(self, data: Dict[str, Any], 
                               result: DataValidationResult) -> float:
        """Calculate overall data quality score (0-1)"""
        base_score = 1.0
        
        # Penalize errors heavily
        error_penalty = len(result.errors) * 0.2
        base_score -= min(error_penalty, 0.8)
        
        # Penalize warnings moderately
        warning_penalty = len(result.warnings) * 0.05
        base_score -= min(warning_penalty, 0.2)
        
        # Bonus for having expected fields
        expected_fields = ['time_axis', 'received_powers', 'propagation_delays']
        field_bonus = sum(1 for field in expected_fields if field in data) / len(expected_fields) * 0.1
        base_score += field_bonus
        
        return max(0.0, min(1.0, base_score))

class DataSampler:
    """Intelligent data sampling for large datasets"""
    
    def __init__(self, config: Optional[SamplingConfig] = None):
        self.config = config or SamplingConfig()
    
    def sample_data(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], OptimizationResult]:
        """
        Sample data intelligently to reduce size while preserving characteristics
        
        Args:
            data: Input data dictionary
            
        Returns:
            Tuple of (sampled_data, optimization_result)
        """
        start_time = time.time()
        original_size = self._estimate_data_size(data)
        
        if original_size <= self.config.max_points:
            # No sampling needed
            return data, OptimizationResult(
                original_size=original_size,
                optimized_size=original_size,
                compression_ratio=1.0,
                optimization_time_ms=0.0,
                quality_preserved=True,
                method_used='none'
            )
        
        # Determine sampling method
        sampled_data = self._apply_sampling_method(data)
        
        end_time = time.time()
        optimized_size = self._estimate_data_size(sampled_data)
        
        return sampled_data, OptimizationResult(
            original_size=original_size,
            optimized_size=optimized_size,
            compression_ratio=optimized_size / original_size,
            optimization_time_ms=(end_time - start_time) * 1000,
            quality_preserved=True,  # Could implement quality assessment
            method_used=self.config.method
        )
    
    def _estimate_data_size(self, data: Dict[str, Any]) -> int:
        """Estimate the number of data points"""
        max_size = 0
        
        for value in data.values():
            if isinstance(value, (list, tuple, pd.Series, np.ndarray)):
                try:
                    size = len(value)
                    max_size = max(max_size, size)
                except:
                    continue
        
        return max_size
    
    def _apply_sampling_method(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the configured sampling method"""
        data_size = self._estimate_data_size(data)
        
        if data_size <= self.config.max_points:
            return data
        
        # Generate sample indices
        if self.config.method == 'systematic':
            indices = self._systematic_sampling(data_size)
        elif self.config.method == 'random':
            indices = self._random_sampling(data_size)
        elif self.config.method == 'stratified':
            indices = self._stratified_sampling(data)
        else:
            raise ValueError(f"Unknown sampling method: {self.config.method}")
        
        # Apply sampling to all array-like data
        sampled_data = {}
        
        for key, value in data.items():
            if isinstance(value, (list, tuple, pd.Series, np.ndarray)):
                try:
                    array_data = np.asarray(value)
                    if len(array_data) == data_size:
                        sampled_data[key] = array_data[indices]
                    else:
                        sampled_data[key] = value
                except:
                    sampled_data[key] = value
            else:
                sampled_data[key] = value
        
        logger.info(f"Sampled data from {data_size} to {len(indices)} points "
                   f"using {self.config.method} method")
        
        return sampled_data
    
    def _systematic_sampling(self, data_size: int) -> np.ndarray:
        """Systematic sampling with equal intervals"""
        step = data_size / self.config.max_points
        indices = np.round(np.arange(0, data_size, step)).astype(int)
        
        # Ensure we don't exceed bounds
        indices = indices[indices < data_size]
        
        # Preserve first and last points if requested
        if self.config.preserve_extremes:
            if 0 not in indices:
                indices = np.concatenate([[0], indices])
            if (data_size - 1) not in indices:
                indices = np.concatenate([indices, [data_size - 1]])
        
        return np.unique(indices)
    
    def _random_sampling(self, data_size: int) -> np.ndarray:
        """Random sampling"""
        np.random.seed(42)  # For reproducibility
        
        n_samples = min(self.config.max_points, data_size)
        indices = np.random.choice(data_size, n_samples, replace=False)
        
        # Preserve extremes if requested
        if self.config.preserve_extremes:
            indices[0] = 0
            indices[-1] = data_size - 1
        
        return np.sort(indices)
    
    def _stratified_sampling(self, data: Dict[str, Any]) -> np.ndarray:
        """Stratified sampling based on data characteristics"""
        data_size = self._estimate_data_size(data)
        
        # Use power values for stratification if available
        power_field = None
        for field in ['ReceivedPower', 'received_powers', 'power']:
            if field in data:
                power_field = field
                break
        
        if power_field is None:
            # Fall back to systematic sampling
            return self._systematic_sampling(data_size)
        
        try:
            powers = np.asarray(data[power_field])
            
            # Create power-based strata
            n_strata = min(10, self.config.max_points // self.config.min_samples_per_group)
            strata_edges = np.logspace(np.log10(np.min(powers[powers > 0])), 
                                     np.log10(np.max(powers)), n_strata + 1)
            
            indices = []
            samples_per_stratum = self.config.max_points // n_strata
            
            for i in range(n_strata):
                stratum_mask = (powers >= strata_edges[i]) & (powers < strata_edges[i + 1])
                stratum_indices = np.where(stratum_mask)[0]
                
                if len(stratum_indices) > 0:
                    n_samples = min(samples_per_stratum, len(stratum_indices))
                    sampled = np.random.choice(stratum_indices, n_samples, replace=False)
                    indices.extend(sampled)
            
            return np.sort(np.array(indices))
            
        except Exception as e:
            logger.warning(f"Stratified sampling failed, using systematic: {e}")
            return self._systematic_sampling(data_size)

class PerformanceOptimizer:
    """Performance optimization utilities for visualization"""
    
    @staticmethod
    def optimize_for_plotting(data: Dict[str, Any], plot_type: str) -> Dict[str, Any]:
        """
        Optimize data specifically for plotting performance
        
        Args:
            data: Input data
            plot_type: Type of plot being generated
            
        Returns:
            Optimized data dictionary
        """
        optimized = data.copy()
        
        # Convert to optimal numpy dtypes
        for key, value in optimized.items():
            if isinstance(value, (list, tuple, pd.Series)):
                try:
                    array_data = np.asarray(value)
                    
                    # Use float32 for most visualization data to save memory
                    if np.issubdtype(array_data.dtype, np.floating):
                        optimized[key] = array_data.astype(np.float32)
                    elif np.issubdtype(array_data.dtype, np.integer):
                        # Use smallest appropriate integer type
                        if np.all(array_data >= 0) and np.max(array_data) < 65536:
                            optimized[key] = array_data.astype(np.uint16)
                        else:
                            optimized[key] = array_data.astype(np.int32)
                            
                except Exception:
                    continue
        
        # Plot-specific optimizations
        if plot_type == 'scatter' or plot_type == 'relationship':
            optimized = PerformanceOptimizer._optimize_for_scatter(optimized)
        elif plot_type == 'line' or plot_type == 'cir':
            optimized = PerformanceOptimizer._optimize_for_line(optimized)
        
        return optimized
    
    @staticmethod
    def _optimize_for_scatter(data: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize data for scatter plots"""
        # Angle-based deduplication disabled to preserve exact path counts and energy metrics
        # Return data unchanged to avoid unintended point removal across relationship plots
        return data
    
    @staticmethod
    def _optimize_for_line(data: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize data for line plots"""
        # Sort by x-axis for better line plot performance
        if 'time_axis' in data:
            try:
                time_data = data['time_axis']
                sort_indices = np.argsort(time_data)
                
                # Apply sorting to all related arrays
                for key, value in data.items():
                    if isinstance(value, np.ndarray) and len(value) == len(time_data):
                        data[key] = value[sort_indices]
                        
            except Exception as e:
                logger.warning(f"Could not optimize for line plot: {e}")
        
        return data

# Global instances
_global_validator: Optional[DataValidator] = None
_global_sampler: Optional[DataSampler] = None

def get_data_validator() -> DataValidator:
    """Get global data validator instance"""
    global _global_validator
    
    if _global_validator is None:
        _global_validator = DataValidator()
    
    return _global_validator

def get_data_sampler(config: Optional[SamplingConfig] = None) -> DataSampler:
    """Get global data sampler instance"""
    global _global_sampler
    
    if _global_sampler is None or config is not None:
        _global_sampler = DataSampler(config)
    
    return _global_sampler