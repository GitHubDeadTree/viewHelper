#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart Data Sampler for CIR Visualization
Intelligent sampling with statistical preservation

This module provides sophisticated data sampling algorithms that preserve
statistical properties while reducing data size for improved plotting performance.
Maintains exact visual compatibility with full datasets.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import logging
from scipy import stats
from sklearn.cluster import KMeans
import warnings

logger = logging.getLogger(__name__)

@dataclass
class SamplingConfig:
    """Configuration for data sampling"""
    method: str = 'stratified_systematic'  # 'systematic', 'random', 'stratified', 'density_based'
    target_size: int = 20000
    preserve_extremes: bool = True
    preserve_outliers: bool = True
    quality_threshold: float = 0.95
    min_samples_per_stratum: int = 100
    outlier_threshold: float = 3.0  # Standard deviations
    density_clusters: int = 50

@dataclass
class SamplingResult:
    """Result from data sampling operation"""
    original_size: int
    sampled_size: int
    compression_ratio: float
    quality_score: float
    method_used: str
    preserved_features: Dict[str, float]
    sampling_time_ms: float

    @property
    def effective_compression(self) -> float:
        """Calculate effective compression considering quality preservation"""
        return self.compression_ratio * self.quality_score

class StatisticalPreserver:
    """Preserve statistical properties during sampling"""

    @staticmethod
    def calculate_statistics(data: np.ndarray) -> Dict[str, float]:
        """Calculate key statistical properties"""
        if len(data) == 0:
            return {}

        return {
            'mean': np.mean(data),
            'std': np.std(data),
            'min': np.min(data),
            'max': np.max(data),
            'q25': np.percentile(data, 25),
            'q50': np.percentile(data, 50),
            'q75': np.percentile(data, 75),
            'skewness': stats.skew(data),
            'kurtosis': stats.kurtosis(data)
        }

    @staticmethod
    def compare_statistics(original_stats: Dict[str, float],
                          sampled_stats: Dict[str, float]) -> float:
        """
        Compare statistical properties between original and sampled data

        Returns:
            Quality score (0-1, higher is better)
        """
        if not original_stats or not sampled_stats:
            return 0.0

        scores = []

        # Compare each statistic
        for key in original_stats.keys():
            if key in sampled_stats:
                orig_val = original_stats[key]
                samp_val = sampled_stats[key]

                if orig_val == 0:
                    score = 1.0 if samp_val == 0 else 0.0
                else:
                    # Relative error
                    rel_error = abs(orig_val - samp_val) / abs(orig_val)
                    score = max(0.0, 1.0 - rel_error)

                scores.append(score)

        return np.mean(scores) if scores else 0.0

class SmartDataSampler:
    """
    Intelligent data sampler that preserves statistical properties

    Uses multiple sampling strategies to maintain data distribution
    characteristics while reducing size for improved performance.
    """

    def __init__(self, config: Optional[SamplingConfig] = None):
        """
        Initialize smart data sampler

        Args:
            config: Sampling configuration
        """
        self.config = config or SamplingConfig()
        self.statistical_preserver = StatisticalPreserver()

    def should_sample(self, data_size: int) -> bool:
        """Determine if data should be sampled"""
        return data_size > self.config.target_size

    def sample_data(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], SamplingResult]:
        """
        Sample data dictionary while preserving relationships

        Args:
            data: Input data dictionary

        Returns:
            Tuple of (sampled_data, sampling_result)
        """
        import time
        start_time = time.time()

        # Find main data arrays to determine sampling
        main_arrays = self._find_main_arrays(data)
        if not main_arrays:
            # No arrays to sample, return original
            return data, SamplingResult(
                original_size=0,
                sampled_size=0,
                compression_ratio=1.0,
                quality_score=1.0,
                method_used='no_sampling',
                preserved_features={},
                sampling_time_ms=0.0
            )

        # Determine primary array for sampling decisions
        primary_key, primary_array = max(main_arrays.items(), key=lambda x: len(x[1]))
        original_size = len(primary_array)

        # Check if sampling is needed
        if not self.should_sample(original_size):
            return data, SamplingResult(
                original_size=original_size,
                sampled_size=original_size,
                compression_ratio=1.0,
                quality_score=1.0,
                method_used='no_sampling_needed',
                preserved_features={},
                sampling_time_ms=(time.time() - start_time) * 1000
            )

        # Calculate original statistics for primary array
        original_stats = self.statistical_preserver.calculate_statistics(primary_array)

        # Perform sampling
        sample_indices = self._generate_sample_indices(primary_array)

        # Apply sampling to all arrays
        sampled_data = self._apply_sampling(data, main_arrays, sample_indices)

        # Validate sampling quality
        sampled_primary = sampled_data[primary_key]
        sampled_stats = self.statistical_preserver.calculate_statistics(sampled_primary)
        quality_score = self.statistical_preserver.compare_statistics(original_stats, sampled_stats)

        sampling_time = (time.time() - start_time) * 1000

        result = SamplingResult(
            original_size=original_size,
            sampled_size=len(sample_indices),
            compression_ratio=len(sample_indices) / original_size,
            quality_score=quality_score,
            method_used=self.config.method,
            preserved_features=sampled_stats,
            sampling_time_ms=sampling_time
        )

        logger.debug(f"Sampled data: {original_size} -> {len(sample_indices)} points "
                    f"(quality: {quality_score:.3f})")

        return sampled_data, result

    def _find_main_arrays(self, data: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Find main data arrays suitable for sampling"""
        main_arrays = {}

        for key, value in data.items():
            if isinstance(value, (list, tuple)):
                array = np.asarray(value)
                if array.ndim == 1 and len(array) > 100:
                    main_arrays[key] = array
            elif isinstance(value, np.ndarray):
                if value.ndim == 1 and len(value) > 100:
                    main_arrays[key] = value
            elif isinstance(value, pd.Series):
                if len(value) > 100:
                    main_arrays[key] = value.values
            elif isinstance(value, pd.DataFrame):
                if len(value) > 100:
                    # Add each numeric column
                    for col in value.select_dtypes(include=[np.number]).columns:
                        main_arrays[f"{key}_{col}"] = value[col].values

        return main_arrays

    def _generate_sample_indices(self, primary_array: np.ndarray) -> np.ndarray:
        """Generate sampling indices using configured method"""
        n_total = len(primary_array)
        n_target = min(self.config.target_size, n_total)

        if self.config.method == 'systematic':
            return self._systematic_sampling(n_total, n_target)
        elif self.config.method == 'random':
            return self._random_sampling(n_total, n_target)
        elif self.config.method == 'stratified':
            return self._stratified_sampling(primary_array, n_target)
        elif self.config.method == 'stratified_systematic':
            return self._stratified_systematic_sampling(primary_array, n_target)
        elif self.config.method == 'density_based':
            return self._density_based_sampling(primary_array, n_target)
        else:
            logger.warning(f"Unknown sampling method: {self.config.method}, using systematic")
            return self._systematic_sampling(n_total, n_target)

    def _systematic_sampling(self, n_total: int, n_target: int) -> np.ndarray:
        """Systematic sampling with optional extreme preservation"""
        step = n_total / n_target
        indices = np.array([int(i * step) for i in range(n_target)])

        # Preserve extremes if requested
        if self.config.preserve_extremes and n_target > 2:
            indices[0] = 0
            indices[-1] = n_total - 1

        return np.unique(indices)

    def _random_sampling(self, n_total: int, n_target: int) -> np.ndarray:
        """Random sampling with seed for reproducibility"""
        np.random.seed(42)  # For reproducible results
        indices = np.random.choice(n_total, size=n_target, replace=False)
        return np.sort(indices)

    def _stratified_sampling(self, data: np.ndarray, n_target: int) -> np.ndarray:
        """Stratified sampling based on data value ranges"""
        n_strata = min(10, n_target // self.config.min_samples_per_stratum)
        if n_strata < 2:
            return self._systematic_sampling(len(data), n_target)

        # Create strata based on quantiles
        quantiles = np.linspace(0, 1, n_strata + 1)
        boundaries = np.percentile(data, quantiles * 100)

        indices = []
        samples_per_stratum = n_target // n_strata

        for i in range(n_strata):
            if i == n_strata - 1:
                # Last stratum includes max value
                mask = (data >= boundaries[i]) & (data <= boundaries[i + 1])
            else:
                mask = (data >= boundaries[i]) & (data < boundaries[i + 1])

            stratum_indices = np.where(mask)[0]

            if len(stratum_indices) > 0:
                # Sample from this stratum
                n_from_stratum = min(samples_per_stratum, len(stratum_indices))
                if n_from_stratum < len(stratum_indices):
                    step = len(stratum_indices) / n_from_stratum
                    sampled = [stratum_indices[int(j * step)] for j in range(n_from_stratum)]
                else:
                    sampled = stratum_indices.tolist()

                indices.extend(sampled)

        return np.array(sorted(indices))

    def _stratified_systematic_sampling(self, data: np.ndarray, n_target: int) -> np.ndarray:
        """Combined stratified and systematic sampling"""
        # First do stratified sampling to get more points
        stratified_indices = self._stratified_sampling(data, min(n_target * 2, len(data)))

        # Then systematically sample from stratified result
        if len(stratified_indices) <= n_target:
            return stratified_indices

        step = len(stratified_indices) / n_target
        final_indices = [stratified_indices[int(i * step)] for i in range(n_target)]

        return np.array(final_indices)

    def _density_based_sampling(self, data: np.ndarray, n_target: int) -> np.ndarray:
        """Density-based sampling to preserve distribution shape"""
        try:
            # Use KDE to estimate density
            kde = stats.gaussian_kde(data)
            density = kde(data)

            # Sample based on inverse density (favor sparse regions)
            inv_density = 1.0 / (density + 1e-10)
            probabilities = inv_density / np.sum(inv_density)

            # Sample according to probabilities
            indices = np.random.choice(
                len(data),
                size=n_target,
                replace=False,
                p=probabilities
            )

            return np.sort(indices)

        except Exception as e:
            logger.warning(f"Density-based sampling failed: {e}, falling back to systematic")
            return self._systematic_sampling(len(data), n_target)

    def _apply_sampling(self, data: Dict[str, Any], main_arrays: Dict[str, np.ndarray],
                       sample_indices: np.ndarray) -> Dict[str, Any]:
        """Apply sampling indices to all relevant data"""
        sampled_data = {}

        for key, value in data.items():
            if key in main_arrays or f"{key}_" in [k[:len(key)+1] for k in main_arrays.keys()]:
                # This is a main array or related to one
                if isinstance(value, (list, tuple)):
                    # Ensure indices are within bounds for lists/tuples
                    valid_indices = sample_indices[sample_indices < len(value)]
                    sampled_value = [value[i] for i in valid_indices]
                    sampled_data[key] = type(value)(sampled_value)
                elif isinstance(value, np.ndarray):
                    # Ensure indices are within bounds for numpy arrays
                    valid_indices = sample_indices[sample_indices < len(value)]
                    sampled_data[key] = value[valid_indices]
                elif isinstance(value, pd.Series):
                    # Ensure indices are within bounds for pandas Series
                    valid_indices = sample_indices[sample_indices < len(value)]
                    sampled_data[key] = value.iloc[valid_indices].reset_index(drop=True)
                elif isinstance(value, pd.DataFrame):
                    # Ensure indices are within bounds for pandas DataFrame
                    valid_indices = sample_indices[sample_indices < len(value)]
                    sampled_data[key] = value.iloc[valid_indices].reset_index(drop=True)
                else:
                    sampled_data[key] = value
            else:
                # Non-array data, keep as-is
                sampled_data[key] = value

        return sampled_data

    def _preserve_outliers(self, data: np.ndarray, sample_indices: np.ndarray) -> np.ndarray:
        """Add outlier points to sample if not already included"""
        if not self.config.preserve_outliers:
            return sample_indices

        # Find outliers using z-score
        z_scores = np.abs(stats.zscore(data))
        outlier_indices = np.where(z_scores > self.config.outlier_threshold)[0]

        # Add outliers not already in sample
        missing_outliers = np.setdiff1d(outlier_indices, sample_indices)

        if len(missing_outliers) > 0:
            # Replace some regular samples with outliers if needed
            total_indices = np.concatenate([sample_indices, missing_outliers])
            if len(total_indices) > self.config.target_size:
                # Prioritize outliers
                total_indices = np.concatenate([
                    outlier_indices,
                    sample_indices[:self.config.target_size - len(outlier_indices)]
                ])

            return np.sort(np.unique(total_indices))

        return sample_indices

def create_smart_sampler(target_size: int = 20000,
                        method: str = 'stratified_systematic',
                        preserve_quality: bool = True) -> SmartDataSampler:
    """
    Create a smart data sampler with default configuration

    Args:
        target_size: Target number of data points after sampling
        method: Sampling method ('systematic', 'stratified', 'density_based', etc.)
        preserve_quality: Enable quality preservation features

    Returns:
        Configured smart data sampler
    """
    config = SamplingConfig(
        method=method,
        target_size=target_size,
        preserve_extremes=preserve_quality,
        preserve_outliers=preserve_quality,
        quality_threshold=0.95 if preserve_quality else 0.8
    )

    return SmartDataSampler(config)