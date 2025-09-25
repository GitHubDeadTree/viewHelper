#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Processing Module for CIR Calculator
Handles all data loading, validation, and preprocessing operations

This module separates data processing concerns from calculation logic,
providing a clean interface for data operations with built-in validation,
streaming capabilities, and memory optimization.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Iterator
from dataclasses import dataclass
import warnings
import logging
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DataQuality:
    """Data quality metrics and validation results"""
    total_paths: int
    valid_paths: int
    invalid_paths: int
    validation_issues: Dict[str, int]
    quality_percentage: float
    data_ranges: Dict[str, Tuple[float, float]]
    
    @property
    def is_high_quality(self) -> bool:
        return self.quality_percentage >= 95.0

@dataclass
class ProcessingStats:
    """Processing performance statistics"""
    load_time_ms: float
    validation_time_ms: float
    processing_time_ms: float
    memory_usage_mb: float
    rows_processed: int
    
    @property
    def total_time_ms(self) -> float:
        return self.load_time_ms + self.validation_time_ms + self.processing_time_ms

class DataProcessor:
    """
    High-performance data processor for CIR calculation
    
    Features:
    - Streaming data processing for large files
    - Parallel validation and filtering  
    - Memory-efficient operations
    - Comprehensive quality reporting
    """
    
    def __init__(self, chunk_size: int = 10000, max_workers: Optional[int] = None):
        """
        Initialize the data processor
        
        Args:
            chunk_size: Size of data chunks for streaming processing
            max_workers: Maximum number of worker threads (None = auto)
        """
        self.chunk_size = chunk_size
        self.max_workers = max_workers or min(mp.cpu_count(), 8)
        
        # Enhanced validation criteria with new normalization fields
        self.validation_rules = {
            'PathLength_m': lambda x: np.isfinite(x) & (x > 0),
            'EmissionAngle_rad': lambda x: np.isfinite(x) & (x >= 0) & (x <= np.pi/2),
            'ReceptionAngle_rad': lambda x: np.isfinite(x) & (x >= 0) & (x <= np.pi/2),
            'ReflectanceProduct': lambda x: np.isfinite(x) & (x > 0) & (x <= 1),
            'ReflectionCount': lambda x: np.isfinite(x) & (x >= 0) & (x == x.astype(int)),
            'OriginalEmittedPower_W': lambda x: np.isfinite(x) & (x > 0),  # Deprecated but kept for compatibility
            # NEW: Unbiased fields (preferred)
            'JointPdfA': lambda x: np.isfinite(x) & (x > 0),             # area-domain joint PDF (linear)
            'LogJointPdfA': lambda x: np.isfinite(x),                    # log(area-domain joint PDF)
            'GeomProduct': lambda x: np.isfinite(x) & (x > 0),           # geometric product (linear)
            'LogGeomProduct': lambda x: np.isfinite(x),                  # log(geometric product)
            # Legacy/new-format compatibility fields (fallback only)
            'PrimaryRayPdfW': lambda x: np.isfinite(x) & (x > 0),        # direction PDF (omega-domain)
            'Radiance_R': lambda x: np.isfinite(x) & (x >= 0),
            'Radiance_G': lambda x: np.isfinite(x) & (x >= 0),
            'Radiance_B': lambda x: np.isfinite(x) & (x >= 0),
            'Radiance_A': lambda x: np.isfinite(x) & (x >= 0),
        }
        
        # Performance tracking
        self.last_stats: Optional[ProcessingStats] = None
    
    def load_csv_streaming(self, file_path: Union[str, Path]) -> Iterator[pd.DataFrame]:
        """
        Load CSV file in chunks for memory-efficient processing
        
        Args:
            file_path: Path to the CSV file
            
        Yields:
            pd.DataFrame: Chunks of the CSV data
        """
        try:
            # Read in chunks to manage memory with enhanced field support
            chunk_reader = pd.read_csv(
                file_path, 
                comment='#',
                chunksize=self.chunk_size,
                dtype={
                    'PathLength_m': np.float64,
                    'EmissionAngle_rad': np.float64,
                    'ReceptionAngle_rad': np.float64,
                    'ReflectanceProduct': np.float64,
                    'ReflectionCount': np.int32,
                    'OriginalEmittedPower_W': np.float64,      # Deprecated but kept
                    # NEW: Unbiased normalization fields
                    'PrimaryRayPdfW': np.float64,              # Direction PDF
                    'Radiance_R': np.float64,                  # RGB radiance components
                    'Radiance_G': np.float64,
                    'Radiance_B': np.float64,
                    'Radiance_A': np.float64                   # Alpha channel
                }
            )
            
            for chunk in chunk_reader:
                yield chunk
                
        except Exception as e:
            logger.error(f"Error loading CSV file {file_path}: {e}")
            raise
    
    def extract_metadata(self, file_path: Union[str, Path]) -> Dict:
        """
        Extract metadata and static parameters from CSV header
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Dict: Extracted metadata and parameters
        """
        metadata = {
            'file_path': str(file_path),
            'file_size_mb': Path(file_path).stat().st_size / (1024 * 1024),
            'static_params': {},
            'comments': []
        }
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('#'):
                        metadata['comments'].append(line.strip())
                        
                        # Parse parameter lines: # param_name,value
                        if ',' in line and not line.startswith('# CIR'):
                            parts = line.strip('#').strip().split(',')
                            if len(parts) == 2:
                                try:
                                    param_name = parts[0].strip()
                                    param_value = float(parts[1].strip())
                                    metadata['static_params'][param_name] = param_value
                                except ValueError:
                                    continue
                    else:
                        break  # Stop at first non-comment line
                        
        except Exception as e:
            logger.warning(f"Error extracting metadata: {e}")
        
        return metadata
    
    def extract_static_parameters_enhanced(self, file_path: Union[str, Path]) -> Dict[str, float]:
        """
        Extract static parameters with enhanced parsing for unbiased normalization
        
        Supports both comma-separated and space-separated parameter formats:
        # param_name,value  (legacy format)  
        # param_name    value  (new format)
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Dict of static parameters with validation and defaults
        """
        static_params = {}
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('#') and not line.startswith('# CIR'):
                        clean_line = line.strip('#').strip()
                        
                        # Handle space-separated format (new format)
                        if '    ' in clean_line and ',' not in clean_line:
                            parts = clean_line.split()
                            if len(parts) >= 2:
                                try:
                                    param_name = parts[0].strip()
                                    param_value = float(parts[1].strip())
                                    static_params[param_name] = param_value
                                except (ValueError, IndexError):
                                    continue
                        
                        # Handle comma-separated format (legacy format)
                        elif ',' in clean_line:
                            parts = clean_line.split(',')
                            if len(parts) == 2:
                                try:
                                    param_name = parts[0].strip()
                                    param_value = float(parts[1].strip())
                                    static_params[param_name] = param_value
                                except (ValueError, IndexError):
                                    continue

                        # Handle markdown-like table format: "name | value" or "name|value"
                        elif '|' in clean_line:
                            parts = [p.strip() for p in clean_line.split('|') if len(p.strip()) > 0]
                            if len(parts) >= 2:
                                try:
                                    param_name = parts[0]
                                    param_value = float(parts[1])
                                    static_params[param_name] = param_value
                                except (ValueError, IndexError):
                                    continue
                    elif not line.startswith('#'):
                        break  # Stop at first non-comment line
                        
        except Exception as e:
            logger.warning(f"Error extracting static parameters: {e}")
        
        # Validate and provide defaults for required parameters
        required_params = {
            'A_receiver_area_m2': 1e-4,          # Default receiver area
            'FOV_receiver_rad': 1.22,            # ~70 degrees default FOV
            'T_s_optical_filter_gain': 1.0,      # No filtering by default
            'g_optical_concentration': 1.0,      # No concentration by default
            'm_led_lambertian_order': 1.0,       # Lambertian order 
            'c_light_speed_ms': 3e8              # Speed of light
        }
        
        for param, default_value in required_params.items():
            if param not in static_params:
                logger.warning(f"Missing required parameter: {param}, using default: {default_value}")
                static_params[param] = default_value
        
        # Log extracted parameters
        logger.info(f"Extracted static parameters: {list(static_params.keys())}")
        
        return static_params
    
    def validate_fov_parameters(self, static_params: Dict[str, float]) -> bool:
        """
        Validate FOV and related parameters for unbiased calculation
        
        Args:
            static_params: Dictionary of static parameters
            
        Returns:
            True if parameters are valid, False otherwise
        """
        fov_rad = static_params.get('FOV_receiver_rad', 0)
        
        if fov_rad <= 0 or fov_rad > np.pi:
            logger.error(f"Invalid FOV: {fov_rad} rad. Must be in (0, π)")
            return False
        
        if fov_rad > np.pi/2:
            logger.warning(f"Very wide FOV: {fov_rad:.3f} rad ({np.degrees(fov_rad):.1f}°). "
                          f"Results may be less accurate for extreme angles.")
        
        # Validate receiver area
        area = static_params.get('A_receiver_area_m2', 0)
        if area <= 0:
            logger.error(f"Invalid receiver area: {area} m². Must be positive.")
            return False
        
        # Validate optical parameters
        T_s = static_params.get('T_s_optical_filter_gain', 1.0)
        g = static_params.get('g_optical_concentration', 1.0)
        
        if T_s < 0 or T_s > 1:
            logger.warning(f"Unusual optical filter gain: {T_s}. Typically in [0,1].")
        
        if g < 1:
            logger.warning(f"Optical concentration < 1: {g}. May indicate loss rather than gain.")
        
        logger.info(f"FOV validation passed: {np.degrees(fov_rad):.1f}°, "
                   f"Area: {area:.2e} m², T_s: {T_s}, g: {g}")
        
        return True
    
    def check_data_format_compatibility(self, path_data: pd.DataFrame) -> Dict[str, bool]:
        """
        Check which normalization approach to use based on available fields
        
        Args:
            path_data: DataFrame to check for field compatibility
            
        Returns:
            Dictionary with compatibility information
        """
        compatibility = {
            'has_new_format': False,
            'has_legacy_format': False,
            'has_partial_new': False,
            'recommended_approach': 'unknown',
            'missing_fields': []
        }
        
        # Preferred unbiased fields (area-domain, robust)
        preferred_fields = ['JointPdfA', 'GeomProduct']
        preferred_log_fields = ['LogJointPdfA', 'LogGeomProduct']
        present_preferred = [f for f in preferred_fields if f in path_data.columns]
        present_preferred_log = [f for f in preferred_log_fields if f in path_data.columns]

        # New-format radiance/pdf pair (fallback)
        new_fields = ['PrimaryRayPdfW', 'Radiance_R', 'Radiance_G', 'Radiance_B']
        present_new_fields = [field for field in new_fields if field in path_data.columns]
        missing_new_fields = [field for field in new_fields if field not in path_data.columns]
        
        # Check for legacy format fields
        legacy_fields = ['OriginalEmittedPower_W', 'EmittedPower_W']
        present_legacy_fields = [field for field in legacy_fields if field in path_data.columns]
        
        # Determine compatibility status
        has_preferred_linear = len(present_preferred) == len(preferred_fields)
        has_preferred_log = len(present_preferred_log) == len(preferred_log_fields)
        has_complete_new = len(missing_new_fields) == 0
        has_partial_new = len(present_new_fields) > 0 and len(missing_new_fields) > 0
        has_legacy = len(present_legacy_fields) > 0
        
        compatibility['has_new_format'] = has_complete_new
        compatibility['has_partial_new'] = has_partial_new
        compatibility['has_legacy_format'] = has_legacy
        compatibility['missing_fields'] = missing_new_fields
        compatibility['has_preferred_linear'] = has_preferred_linear
        compatibility['has_preferred_log'] = has_preferred_log
        
        # Determine recommended approach
        if has_preferred_linear or has_preferred_log:
            compatibility['recommended_approach'] = 'unbiased_joint'
            logger.info("Preferred joint fields detected (area-domain). Using unbiased joint estimator")
        elif has_complete_new:
            compatibility['recommended_approach'] = 'unbiased_radiance_pdf_fallback'
            logger.info("Radiance+PrimaryRayPdfW detected: using fallback unbiased estimator")
        elif has_partial_new:
            compatibility['recommended_approach'] = 'hybrid_fallback'
            logger.warning(f"Partial new format detected. Missing fields: {missing_new_fields}")
        elif has_legacy:
            compatibility['recommended_approach'] = 'legacy_fallback'
            logger.warning("Legacy format detected: falling back to old normalization method")
        else:
            compatibility['recommended_approach'] = 'error'
            logger.error("No compatible data format detected")
        
        return compatibility
    
    def validate_chunk(self, chunk: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate a data chunk using vectorized operations
        
        Args:
            chunk: DataFrame chunk to validate
            
        Returns:
            Tuple of (valid_data, validation_issues)
        """
        validation_issues = {}
        valid_mask = pd.Series(True, index=chunk.index)
        
        # Apply validation rules efficiently
        for column, rule in self.validation_rules.items():
            if column in chunk.columns:
                column_valid = rule(chunk[column])
                invalid_count = (~column_valid).sum()
                
                if invalid_count > 0:
                    validation_issues[f'invalid_{column.lower()}'] = invalid_count
                    valid_mask &= column_valid
        
        # Filter to valid rows only
        valid_chunk = chunk[valid_mask].copy() if valid_mask.any() else pd.DataFrame()

        # Preferred field aliasing (JSONL/旧导出兼容)
        if len(valid_chunk) > 0:
            # samplingPdfW (log) -> LogJointPdfA
            if 'samplingPdfW' in valid_chunk.columns and 'LogJointPdfA' not in valid_chunk.columns:
                valid_chunk['LogJointPdfA'] = valid_chunk['samplingPdfW']
            # radianceRGBA_a (log) -> LogGeomProduct
            if 'radianceRGBA_a' in valid_chunk.columns and 'LogGeomProduct' not in valid_chunk.columns:
                valid_chunk['LogGeomProduct'] = valid_chunk['radianceRGBA_a']

            # If linear preferred fields absent but log fields present, generate linear helpers
            if 'JointPdfA' not in valid_chunk.columns and 'LogJointPdfA' in valid_chunk.columns:
                with np.errstate(over='ignore'):
                    valid_chunk['JointPdfA'] = np.exp(valid_chunk['LogJointPdfA'].astype(np.float64))
            if 'GeomProduct' not in valid_chunk.columns and 'LogGeomProduct' in valid_chunk.columns:
                with np.errstate(over='ignore'):
                    valid_chunk['GeomProduct'] = np.exp(valid_chunk['LogGeomProduct'].astype(np.float64))
        
        return valid_chunk, validation_issues
    
    def process_file_streaming(
        self, 
        file_path: Union[str, Path],
        progress_callback: Optional[callable] = None
    ) -> Tuple[pd.DataFrame, DataQuality, ProcessingStats]:
        """
        Process CSV file with streaming and parallel validation
        
        Args:
            file_path: Path to the CSV file
            progress_callback: Optional callback for progress updates
            
        Returns:
            Tuple of (processed_data, quality_metrics, performance_stats)
        """
        import time
        import psutil
        import os
        
        start_time = time.time()
        process = psutil.Process(os.getpid())
        start_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        logger.info(f"Starting streaming processing of {file_path}")
        
        # Initialize tracking variables
        all_chunks = []
        total_validation_issues = {}
        total_rows = 0
        processed_rows = 0
        
        load_start = time.time()
        
        try:
            # Process in streaming chunks
            for i, chunk in enumerate(self.load_csv_streaming(file_path)):
                chunk_start = time.time()
                
                # Validate chunk
                valid_chunk, chunk_issues = self.validate_chunk(chunk)
                
                # Accumulate results
                if len(valid_chunk) > 0:
                    all_chunks.append(valid_chunk)
                
                # Merge validation issues
                for issue, count in chunk_issues.items():
                    total_validation_issues[issue] = total_validation_issues.get(issue, 0) + count
                
                total_rows += len(chunk)
                processed_rows += len(valid_chunk)
                
                # Progress callback
                if progress_callback:
                    progress_callback(i + 1, f"Processed chunk {i + 1}")
                
                chunk_time = (time.time() - chunk_start) * 1000
                logger.debug(f"Chunk {i + 1}: {len(chunk)} rows, {len(valid_chunk)} valid, {chunk_time:.1f}ms")
        
        except Exception as e:
            logger.error(f"Error during streaming processing: {e}")
            raise
        
        load_time = (time.time() - load_start) * 1000
        
        # Combine all valid chunks
        validation_start = time.time()
        if all_chunks:
            processed_data = pd.concat(all_chunks, ignore_index=True)
        else:
            processed_data = pd.DataFrame()
        
        validation_time = (time.time() - validation_start) * 1000
        
        # Calculate final metrics
        end_memory = process.memory_info().rss / 1024 / 1024  # MB
        total_time = (time.time() - start_time) * 1000
        
        # Data quality metrics
        quality = DataQuality(
            total_paths=total_rows,
            valid_paths=len(processed_data),
            invalid_paths=total_rows - len(processed_data),
            validation_issues=total_validation_issues,
            quality_percentage=(len(processed_data) / total_rows * 100) if total_rows > 0 else 0,
            data_ranges=self._calculate_data_ranges(processed_data) if len(processed_data) > 0 else {}
        )
        
        # Performance statistics
        stats = ProcessingStats(
            load_time_ms=load_time,
            validation_time_ms=validation_time,
            processing_time_ms=total_time - load_time - validation_time,
            memory_usage_mb=end_memory - start_memory,
            rows_processed=processed_rows
        )
        
        self.last_stats = stats
        
        logger.info(f"Processing complete: {processed_rows}/{total_rows} valid rows ({quality.quality_percentage:.1f}%)")
        logger.info(f"Performance: {total_time:.1f}ms total, {end_memory - start_memory:.1f}MB memory")
        
        return processed_data, quality, stats
    
    def _calculate_data_ranges(self, data: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
        """Calculate value ranges for numeric columns"""
        ranges = {}
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if len(data[col]) > 0:
                ranges[col] = (data[col].min(), data[col].max())
        
        return ranges
    
    def optimize_data_types(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize data types to reduce memory usage
        
        Args:
            data: DataFrame to optimize
            
        Returns:
            DataFrame with optimized data types
        """
        optimized = data.copy()
        
        # Optimize integer columns
        for col in optimized.select_dtypes(include=['int64']).columns:
            col_min = optimized[col].min()
            col_max = optimized[col].max()
            
            if col_min >= 0 and col_max < 255:
                optimized[col] = optimized[col].astype(np.uint8)
            elif col_min >= -128 and col_max < 127:
                optimized[col] = optimized[col].astype(np.int8)
            elif col_min >= 0 and col_max < 65535:
                optimized[col] = optimized[col].astype(np.uint16)
            elif col_min >= -32768 and col_max < 32767:
                optimized[col] = optimized[col].astype(np.int16)
            elif col_min >= 0 and col_max < 4294967295:
                optimized[col] = optimized[col].astype(np.uint32)
            elif col_min >= -2147483648 and col_max < 2147483647:
                optimized[col] = optimized[col].astype(np.int32)
        
        # Optimize float columns
        for col in optimized.select_dtypes(include=['float64']).columns:
            optimized[col] = pd.to_numeric(optimized[col], downcast='float')
        
        return optimized
    
    def create_summary_report(self, quality: DataQuality, stats: ProcessingStats) -> str:
        """
        Create a formatted summary report

        Args:
            quality: Data quality metrics
            stats: Processing statistics

        Returns:
            Formatted report string
        """
        report = f"""
DATA PROCESSING SUMMARY REPORT
{'='*50}

Data Quality:
  Total Paths: {quality.total_paths:,}
  Valid Paths: {quality.valid_paths:,} ({quality.quality_percentage:.1f}%)
  Invalid Paths: {quality.invalid_paths:,}
  Quality Rating: {'HIGH' if quality.is_high_quality else 'MEDIUM' if quality.quality_percentage >= 80 else 'LOW'}

Performance Metrics:
  Total Processing Time: {stats.total_time_ms:.1f} ms
  - Data Loading: {stats.load_time_ms:.1f} ms
  - Validation: {stats.validation_time_ms:.1f} ms
  - Processing: {stats.processing_time_ms:.1f} ms
  Memory Usage: {stats.memory_usage_mb:.1f} MB
  Processing Rate: {stats.rows_processed / (stats.total_time_ms / 1000):.0f} rows/second

Validation Issues:
"""

        if quality.validation_issues:
            for issue, count in quality.validation_issues.items():
                report += f"  - {issue.replace('invalid_', '').replace('_', ' ').title()}: {count:,} rows\n"
        else:
            report += "  - None detected\n"

        if quality.data_ranges:
            report += "\nData Ranges:\n"
            for col, (min_val, max_val) in quality.data_ranges.items():
                report += f"  - {col}: [{min_val:.3e}, {max_val:.3e}]\n"

        report += f"\n{'='*50}\n"

        return report

    def generate_reflection_count_report(self, path_data: pd.DataFrame) -> str:
        """
        Generate detailed reflection count analysis report

        Args:
            path_data: DataFrame with ReflectionCount column

        Returns:
            Formatted reflection count report
        """
        if 'ReflectionCount' not in path_data.columns:
            return "ReflectionCount column not found in data."

        # Get reflection count statistics from calculation engine
        from cir_refactored.core.calculation_engine import VectorizedPathEngine
        engine = VectorizedPathEngine()
        stats = engine.get_reflection_count_statistics(path_data)

        if 'error' in stats:
            return f"Error generating reflection count statistics: {stats['error']}"

        report = f"""
REFLECTION COUNT ANALYSIS REPORT
{'='*60}

Overall Statistics:
  Total Paths: {stats['total_paths']:,}
  Valid Reflection Paths: {stats['valid_reflection_paths']:,}
  Invalid Reflection Paths: {stats['invalid_reflection_paths']:,}

  Reflection Count Range: {stats['min_reflection_count']} - {stats['max_reflection_count']}
  Mean Reflection Count: {stats['mean_reflection_count']:.2f}
  Median Reflection Count: {stats['median_reflection_count']:.1f}
  Unique Reflection Levels: {stats['unique_reflection_counts']}

Reflection Count Distribution:
"""

        if 'reflection_distribution' in stats:
            for refl_count, info in sorted(stats['reflection_distribution'].items()):
                report += f"  - Reflection {refl_count}: {info['path_count']:,} paths ({info['percentage']:.1f}%)\n"

        # Add analysis insights
        report += "\nAnalysis Insights:\n"
        if stats['reflection_distribution']:
            los_paths = stats['reflection_distribution'].get(0, {}).get('path_count', 0)
            total_paths = stats['total_paths']
            los_percentage = (los_paths / total_paths * 100) if total_paths > 0 else 0

            report += f"  - Line-of-Sight (0 reflections): {los_percentage:.1f}% of total paths\n"

            if stats['max_reflection_count'] >= 3:
                report += f"  - Multi-bounce paths (3+ reflections): Present up to {stats['max_reflection_count']} reflections\n"

            if stats['mean_reflection_count'] > 2:
                report += "  - High multipath environment detected\n"
            elif stats['mean_reflection_count'] < 1:
                report += "  - Dominated by direct and single-bounce paths\n"

        report += f"\n{'='*60}\n"

        return report