#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Workflow Orchestrator Module for CIR Calculator
Orchestrates the complete analysis workflow with strict error handling

This module coordinates all components of the CIR calculation system,
implementing strict error handling, resource management, and comprehensive
result generation while ensuring scientific accuracy and reliability.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import psutil
import time
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass, field
from datetime import datetime

# Import refactored modules
from cir_refactored.core.data_processor import DataProcessor, DataQuality, ProcessingStats
from cir_refactored.core.calculation_engine import VectorizedPathEngine, CalculationResult, ChannelParameters
from cir_refactored.core.los_calculator import LoSCalculator, LEDConfiguration, PhotoDetectorConfiguration, LoSCalculationResult
from cir_refactored.core.performance_optimizer import PerformanceOptimizer
from cir_refactored.persistence.data_store import DataStore, CIRResultData, StorageConfig
from cir_refactored.persistence.cache_manager import CacheManager
from cir_refactored.persistence.export_service import ExportService
from cir_refactored.visualization import create_visualization_suite, PlotConfig, PlotRequest
from cir_refactored.config.config_manager import ConfigManager, CIRConfiguration
from cir_refactored.analysis import create_vlc_statistics_analyzer

logger = logging.getLogger(__name__)

# Strict error handling classes
class DataQualityError(Exception):
    """Raised when data quality is insufficient for reliable analysis"""
    pass

class CalculationError(Exception):
    """Raised when calculation produces invalid or unreliable results"""
    pass

class SystemResourceError(Exception):
    """Raised when system resources are insufficient"""
    pass

@dataclass
class AnalysisMetrics:
    """Comprehensive analysis performance metrics"""
    total_time_ms: float
    data_processing_time_ms: float
    calculation_time_ms: float
    storage_time_ms: float
    visualization_time_ms: float
    export_time_ms: float
    memory_peak_mb: float
    memory_savings_mb: float
    cache_hit_ratio: float
    paths_processed: int
    quality_score: float

@dataclass
class AnalysisOutput:
    """Complete analysis output container"""
    result_id: str
    analysis_name: str
    output_directory: Path
    cir_results: CIRResultData
    data_quality: DataQuality
    processing_stats: ProcessingStats
    calculation_metrics: AnalysisMetrics
    visualization_files: Dict[str, List[Path]]
    export_files: Dict[str, Path]
    configuration_used: CIRConfiguration
    
    @property
    def success(self) -> bool:
        """Check if analysis completed successfully using configured quality threshold"""
        try:
            threshold = self.configuration_used.system.quality_threshold
        except Exception:
            threshold = 95.0  # fallback to strict default

        meets_quality = (self.data_quality.quality_percentage >= threshold)
        return (self.result_id is not None and 
                self.cir_results is not None and
                meets_quality)

class CIRWorkflowOrchestrator:
    """
    Comprehensive workflow orchestrator for CIR analysis
    
    Coordinates the complete analysis pipeline:
    1. Configuration validation and resource checking
    2. Data processing with strict quality validation  
    3. Calculation execution with result verification
    4. Data persistence and caching
    5. Visualization generation (graceful degradation)
    6. Multi-format export (graceful degradation)
    """
    
    def __init__(self, config_manager: ConfigManager, 
                 output_base_dir: Optional[Path] = None):
        """
        Initialize workflow orchestrator
        
        Args:
            config_manager: Validated configuration manager
            output_base_dir: Base directory for outputs
        """
        self.config_manager = config_manager
        self.config = config_manager.config
        
        # Set up output directory
        self.output_base_dir = Path(output_base_dir or self.config.system.output_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize core components
        self._initialize_components()
        
        # Performance tracking
        self.performance_optimizer = PerformanceOptimizer()
        self._setup_logging()
    
    def _initialize_components(self):
        """Initialize all workflow components"""
        try:
            # Data processing
            self.data_processor = DataProcessor(
                chunk_size=getattr(self.config.system, 'chunk_size', 10000),
                max_workers=self.config.system.parallel_workers
            )
            
            # Calculation engines
            self.path_engine = VectorizedPathEngine(
                normalize_power=True,
                num_workers=self.config.system.parallel_workers
            )
            self.los_calculator = LoSCalculator(
                light_speed=self.config.system.light_speed,
                refractive_index=self.config.system.refractive_index
            )
            
            # Storage and caching
            cache_dir = self.output_base_dir / "cache"
            storage_config = StorageConfig(
                base_path=self.output_base_dir / "storage",
                compression_enabled=self.config.export.compression,
                max_file_size_mb=500.0,
                backup_enabled=True
            )
            
            self.data_store = DataStore(storage_config, backend_type="filesystem")
            self.cache_manager = CacheManager(
                cache_dir,
                memory_cache_mb=min(100.0, self.config.system.cache_size_mb * 0.2),
                file_cache_mb=min(500.0, self.config.system.cache_size_mb * 0.6),
                database_cache_mb=self.config.system.cache_size_mb * 0.2
            )
            
            # Export and visualization
            self.export_service = ExportService(self.output_base_dir / "exports")
            
        except Exception as e:
            raise SystemResourceError(f"Failed to initialize workflow components: {e}")
    
    def _setup_logging(self):
        """Configure comprehensive logging"""
        log_dir = self.output_base_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        
        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"cir_analysis_{timestamp}.log"
        
        # Configure file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        
        # Add to logger
        logger.addHandler(file_handler)
        logger.info(f"Logging initialized: {log_file}")
    
    def execute_complete_analysis(self, input_csv: Path, 
                                analysis_name: Optional[str] = None) -> AnalysisOutput:
        """
        Execute complete CIR analysis workflow
        
        Args:
            input_csv: Path to input CSV file
            analysis_name: Name for analysis (defaults to filename)
            
        Returns:
            Complete analysis output
            
        Raises:
            DataQualityError: If data quality is insufficient
            CalculationError: If calculations fail or produce invalid results
            SystemResourceError: If system resources are insufficient
        """
        if analysis_name is None:
            analysis_name = input_csv.stem
        
        # Create analysis-specific output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        analysis_dir = self.output_base_dir / f"{analysis_name}_{timestamp}"
        analysis_dir.mkdir(exist_ok=True)
        
        logger.info(f"Starting complete analysis: {analysis_name}")
        logger.info(f"Input file: {input_csv}")
        logger.info(f"Output directory: {analysis_dir}")
        
        start_time = time.time()
        
        try:
            # Phase 1: Input validation and resource checking
            self._validate_inputs(input_csv)
            self._check_system_resources(input_csv)
            
            # Phase 2: Data processing with strict validation
            logger.info("Phase 2: Data processing and validation")
            data_start = time.time()
            
            data, quality, processing_stats = self.data_processor.process_file_streaming(input_csv)
            self._validate_data_quality(quality)
            
            data_time = (time.time() - data_start) * 1000
            logger.info(f"Data processing completed in {data_time:.1f}ms")
            
            # Phase 3: Calculation execution with result verification
            logger.info("Phase 3: CIR calculation execution")
            calc_start = time.time()
            
            cir_results = self._execute_calculations(data, analysis_name, input_csv)
            self._validate_calculation_results(cir_results)
            
            calc_time = (time.time() - calc_start) * 1000
            logger.info(f"Calculation completed in {calc_time:.1f}ms")
            
            # Phase 3.1: Diagnostics report (non-fatal)
            try:
                self._write_reflection_diagnostics(
                    original_data=data,
                    input_csv=input_csv,
                    analysis_dir=analysis_dir
                )
            except Exception as e:
                logger.warning(f"Diagnostics report generation failed: {e}")

            # Phase 4: Data persistence (critical - must succeed)
            logger.info("Phase 4: Data persistence")
            storage_start = time.time()
            
            result_id = self._persist_results(cir_results, analysis_name, analysis_dir)
            
            storage_time = (time.time() - storage_start) * 1000
            logger.info(f"Data persistence completed in {storage_time:.1f}ms")
            
            # Phase 5: Visualization generation (graceful degradation)
            logger.info("Phase 5: Visualization generation")
            viz_start = time.time()
            
            visualization_files = self._generate_visualizations_safely(
                cir_results, analysis_name, analysis_dir, data
            )
            
            viz_time = (time.time() - viz_start) * 1000
            
            # Phase 6: Multi-format export (graceful degradation)  
            logger.info("Phase 6: Multi-format export")
            export_start = time.time()
            
            export_files = self._export_results_safely(
                cir_results, analysis_name, analysis_dir
            )
            
            export_time = (time.time() - export_start) * 1000
            
            # Calculate comprehensive metrics
            total_time = (time.time() - start_time) * 1000
            metrics = self._calculate_analysis_metrics(
                total_time, data_time, calc_time, storage_time, viz_time, export_time,
                len(data), quality.quality_percentage
            )
            
            # Create final analysis output
            output = AnalysisOutput(
                result_id=result_id,
                analysis_name=analysis_name,
                output_directory=analysis_dir,
                cir_results=cir_results,
                data_quality=quality,
                processing_stats=processing_stats,
                calculation_metrics=metrics,
                visualization_files=visualization_files,
                export_files=export_files,
                configuration_used=self.config
            )
            
            logger.info(f"Analysis completed successfully in {total_time:.1f}ms")
            return output
            
        except (DataQualityError, CalculationError, SystemResourceError) as e:
            logger.error(f"Critical analysis failure: {e}")
            raise  # Must re-raise critical errors
            
        except Exception as e:
            logger.error(f"Unexpected analysis failure: {e}")
            raise RuntimeError(f"Analysis failed due to unexpected error: {e}")

    def _write_reflection_diagnostics(self, original_data: pd.DataFrame, input_csv: Path, analysis_dir: Path) -> None:
        """Generate per-reflection diagnostics and write to file (JSON and CSV)."""
        if original_data is None or len(original_data) == 0:
            logger.info("Diagnostics skipped: empty dataset")
            return

        if 'ReflectionCount' not in original_data.columns:
            logger.info("Diagnostics skipped: ReflectionCount column not found")
            return

        # Align with calculation filter (prefer NEE paths; else ReflectionCount>0)
        if 'IsNEEPath' in original_data.columns:
            data_nlos = original_data[original_data['IsNEEPath'] == 1]
        else:
            data_nlos = original_data[original_data['ReflectionCount'] > 0]

        if len(data_nlos) == 0:
            logger.info("Diagnostics skipped: no NLoS paths")
            return

        # Build ChannelParameters from input static params and config (independent of main calc path)
        static_params = self.data_processor.extract_static_parameters_enhanced(input_csv)
        channel_params = ChannelParameters(
            led_power_W=sum(led.power_W for led in self.config.led_sources),
            receiver_area_m2=static_params.get('A_receiver_area_m2', 
                                               sum(pd.area_m2 for pd in self.config.photodetectors)),
            optical_filter_gain=static_params.get('T_s_optical_filter_gain', 1.0),
            optical_concentration=static_params.get('g_optical_concentration', 1.0),
            lambertian_order=static_params.get('m_led_lambertian_order', 1.0),
            refractive_index=self.config.system.refractive_index,
            light_speed=static_params.get('c_light_speed_ms', 3e8),
            static_params=static_params
        )

        # Compute per-path contributions using the same engine (recomputed for diagnostics)
        engine = VectorizedPathEngine(normalize_power=False)
        try:
            powers = engine.calculate_powers(data_nlos, channel_params)
        except Exception as e:
            logger.warning(f"Diagnostics power calculation failed: {e}")
            return

        # Prepare helper accessors
        def get_linear(df: pd.DataFrame, lin: str, log: str) -> np.ndarray:
            if lin in df.columns:
                return df[lin].astype(np.float64).values
            if log in df.columns:
                with np.errstate(over='ignore'):
                    return np.exp(df[log].astype(np.float64).values)
            return np.full(len(df), np.nan, dtype=np.float64)

        joint_pdf = get_linear(data_nlos, 'JointPdfA', 'LogJointPdfA')
        geom_prod = get_linear(data_nlos, 'GeomProduct', 'LogGeomProduct')
        refl_prod = data_nlos['ReflectanceProduct'].astype(np.float64).values if 'ReflectanceProduct' in data_nlos.columns else np.full(len(data_nlos), np.nan)
        em_angle = data_nlos['EmissionAngle_rad'].astype(np.float64).values if 'EmissionAngle_rad' in data_nlos.columns else np.full(len(data_nlos), np.nan)
        rc_angle = data_nlos['ReceptionAngle_rad'].astype(np.float64).values if 'ReceptionAngle_rad' in data_nlos.columns else np.full(len(data_nlos), np.nan)
        path_len = data_nlos['PathLength_m'].astype(np.float64).values if 'PathLength_m' in data_nlos.columns else np.full(len(data_nlos), np.nan)

        # Group by reflection count
        refl_counts = data_nlos['ReflectionCount'].astype(int).values
        unique_refl = np.unique(refl_counts)

        rows = []
        for k in unique_refl:
            mask = (refl_counts == k)
            if not np.any(mask):
                continue

            pw = powers[mask]
            jp = joint_pdf[mask]
            gp = geom_prod[mask]
            rp = refl_prod[mask]
            ea = em_angle[mask]
            ra = rc_angle[mask]
            pl = path_len[mask]

            n_k = int(np.sum(mask))
            zero_thr = 1e-30
            zero_frac = float(np.sum(pw <= zero_thr)) / float(n_k)

            def q(arr, p):
                arr_f = arr[np.isfinite(arr)]
                return float(np.quantile(arr_f, p)) if arr_f.size > 0 else float('nan')

            row = {
                'ReflectionCount': int(k),
                'SampleCount': n_k,
                'TotalPower_W': float(np.sum(pw)),
                'Average_Power_Per_Path_W': float(np.mean(pw)) if n_k > 0 else 0.0,
                'Zero_Contribution_Fraction': zero_frac,
                'JointPdfA_mean_inv': float(np.mean(1.0 / np.maximum(jp, 1e-300))) if np.any(np.isfinite(jp)) else float('nan'),
                'JointPdfA_min': float(np.nanmin(jp)) if np.any(np.isfinite(jp)) else float('nan'),
                'JointPdfA_p1': q(jp, 0.01),
                'JointPdfA_p50': q(jp, 0.5),
                'JointPdfA_p99': q(jp, 0.99),
                'GeomProduct_p1': q(gp, 0.01),
                'GeomProduct_p50': q(gp, 0.5),
                'GeomProduct_p99': q(gp, 0.99),
                'ReflectanceProduct_p50': q(rp, 0.5),
                'EmissionAngle_deg_p50': float(np.degrees(q(ea, 0.5))) if np.isfinite(q(ea, 0.5)) else float('nan'),
                'ReceptionAngle_deg_p50': float(np.degrees(q(ra, 0.5))) if np.isfinite(q(ra, 0.5)) else float('nan'),
                'PathLength_m_p50': q(pl, 0.5)
            }
            rows.append(row)

        if not rows:
            logger.info("Diagnostics found no reflection groups to report")
            return

        # Write diagnostics files
        diag_dir = analysis_dir / 'diagnostics'
        diag_dir.mkdir(exist_ok=True)
        import json
        diag_json = diag_dir / 'reflection_diagnostics.json'
        with open(diag_json, 'w', encoding='utf-8') as f:
            json.dump({'reflection_groups': rows}, f, indent=2)

        # Also CSV for quick inspection
        import csv
        diag_csv = diag_dir / 'reflection_diagnostics.csv'
        with open(diag_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        logger.info(f"Diagnostics written: {diag_json} / {diag_csv}")
    
    def _validate_inputs(self, input_csv: Path):
        """Validate input file and configuration"""
        if not input_csv.exists():
            raise DataQualityError(
                f"Input CSV file not found: {input_csv}",
                suggestions=[
                    "Check file path spelling",
                    "Verify file permissions",
                    "Ensure file has .csv extension"
                ]
            )
        
        if input_csv.stat().st_size == 0:
            raise DataQualityError(f"Input CSV file is empty: {input_csv}")
        
        if input_csv.stat().st_size > 2 * 1024**3:  # 2GB limit
            logger.warning(f"Very large input file: {input_csv.stat().st_size / 1024**3:.1f}GB")
    
    def _check_system_resources(self, input_csv: Path):
        """Check if system has sufficient resources"""
        # Configurable safety factors
        safety_ratio = getattr(self.config.system, 'memory_safety_ratio', 0.8)
        estimate_factor = getattr(self.config.system, 'memory_estimate_factor', 3.0)
        allow_overcommit = getattr(self.config.system, 'allow_memory_overcommit', False)

        # Estimate memory requirements
        file_size_mb = input_csv.stat().st_size / 1024**2
        estimated_memory_mb = file_size_mb * float(estimate_factor)
        
        # Check available memory
        available_memory_mb = psutil.virtual_memory().available / 1024**2
        memory_limit_mb = self.config.system.memory_limit_mb
        
        threshold_mb = min(available_memory_mb * float(safety_ratio), memory_limit_mb)
        if estimated_memory_mb > threshold_mb:
            msg = (
                f"Insufficient memory: need ~{estimated_memory_mb:.0f}MB, "
                f"available {available_memory_mb:.0f}MB, limit {memory_limit_mb:.0f}MB, "
                f"threshold {threshold_mb:.0f}MB (safety_ratio={safety_ratio}, factor={estimate_factor})"
            )
            if allow_overcommit:
                logger.warning(msg + ", proceeding due to allow_memory_overcommit=true")
            else:
                raise SystemResourceError(msg)
        
        # Check disk space
        disk_usage = psutil.disk_usage(str(self.output_base_dir))
        available_disk_gb = disk_usage.free / 1024**3
        
        if available_disk_gb < 1.0:
            raise SystemResourceError(f"Insufficient disk space: {available_disk_gb:.1f}GB available")
        
        logger.info(f"Resource check passed: {available_memory_mb:.0f}MB RAM, {available_disk_gb:.1f}GB disk")
    
    def _validate_data_quality(self, quality: DataQuality):
        """Strictly validate data quality using configured threshold only"""
        threshold = self.config.system.quality_threshold

        if quality.quality_percentage < threshold:
            error_details = []
            for issue, count in quality.validation_issues.items():
                error_details.append(f"{issue}: {count} paths")

            raise DataQualityError(
                f"Data quality {quality.quality_percentage:.1f}% below threshold {threshold}%. "
                f"Issues found: {'; '.join(error_details)}"
            )

        logger.info(f"Data quality validation passed: {quality.quality_percentage:.1f}% (threshold {threshold}%)")
    
    def _execute_calculations(self, data: pd.DataFrame, analysis_name: str, 
                            input_csv: Path) -> CIRResultData:
        """Execute CIR calculations with enhanced unbiased normalization support"""
        
        # Extract static parameters from input file
        static_params = self.data_processor.extract_static_parameters_enhanced(input_csv)
        
        # Validate static parameters
        if not self.data_processor.validate_fov_parameters(static_params):
            raise CalculationError("Invalid static parameters in input file")
        
        logger.info(f"Extracted static parameters: {list(static_params.keys())}")
        
        # Check data format compatibility
        compatibility = self.data_processor.check_data_format_compatibility(data)
        logger.info(f"Data format compatibility: {compatibility['recommended_approach']}")
        
        # Generate cache key for computation (include static params)
        import hashlib
        data_hash = hashlib.md5(pd.util.hash_pandas_object(data).values).hexdigest()
        config_hash = hashlib.md5(str(self.config).encode()).hexdigest()
        static_hash = hashlib.md5(str(sorted(static_params.items())).encode()).hexdigest()
        cache_key = f"cir_calculation_{data_hash}_{config_hash}_{static_hash}"
        
        # Try to get from cache first
        try:
            cached_result = self.cache_manager.get(cache_key)
            if cached_result is not None:
                logger.info("Using cached calculation results")
                return cached_result
        except Exception as e:
            logger.warning(f"Cache retrieval failed: {e}")
        
        # Perform fresh calculation
        logger.info("Performing fresh CIR calculation with enhanced normalization")
        
        # Prepare enhanced channel parameters with static parameters
        channel_params = ChannelParameters(
            led_power_W=sum(led.power_W for led in self.config.led_sources),
            receiver_area_m2=static_params.get('A_receiver_area_m2', 
                                               sum(pd.area_m2 for pd in self.config.photodetectors)),
            optical_filter_gain=static_params.get('T_s_optical_filter_gain', 1.0),
            optical_concentration=static_params.get('g_optical_concentration', 1.0),
            lambertian_order=static_params.get('m_led_lambertian_order', 1.0),
            refractive_index=self.config.system.refractive_index,
            light_speed=static_params.get('c_light_speed_ms', 3e8),
            static_params=static_params  # NEW: Pass all static parameters
        )
        
        # Log channel parameters summary
        param_summary = channel_params.get_summary()
        logger.info(f"Channel parameters: LED={param_summary['led_power_W']:.2e}W, "
                   f"Area={param_summary['receiver_area_m2']:.2e}m², "
                   f"FOV={np.degrees(static_params.get('FOV_receiver_rad', 1.22)):.1f}°")
        
        # Initialize path engine WITHOUT old normalization
        self.path_engine = VectorizedPathEngine(
            normalize_power=False,  # DISABLE old normalization completely
            num_workers=self.config.system.parallel_workers
        )
        
        # Execute path-based calculation for NEE paths (prefer IsNEEPath when available)
        nlos_data = data[data['IsNEEPath'] == 1] if ('IsNEEPath' in data.columns) else data[data['ReflectionCount'] > 0]
        if len(nlos_data) > 0:
            # Calculate powers using unbiased joint method (no fallback)
            nlos_powers = self.path_engine.calculate_powers(nlos_data, channel_params)
            nlos_delays = self.path_engine.calculate_delays(nlos_data, channel_params) 
            
            # Calculate path gains (for compatibility with legacy code)
            # Note: For unbiased calculation, this is mainly for logging purposes
            original_powers = nlos_data.get('OriginalEmittedPower_W')
            if original_powers is not None and len(original_powers) > 0:
                nlos_gains = nlos_powers / np.maximum(original_powers.values, 1e-15)
            else:
                nlos_gains = np.ones_like(nlos_powers)  # Fallback for new format
            
            nlos_result = CalculationResult(
                received_powers=nlos_powers,
                propagation_delays=nlos_delays,
                path_gains=nlos_gains,
                computation_time_ms=0,  # Will calculate properly later
                paths_processed=len(nlos_data)
            )
            
            logger.info(f"Used unbiased joint estimator for {len(nlos_data)} NLoS paths")
                
        else:
            nlos_result = CalculationResult(
                received_powers=np.array([]),
                propagation_delays=np.array([]),
                path_gains=np.array([]),
                computation_time_ms=0,
                paths_processed=0
            )
        
        # Execute LoS theoretical calculation (conditional)
        if getattr(self.config.system, 'compute_los', True):
            los_result = self._calculate_los_component()
        else:
            logger.info("LoS computation disabled by configuration (--no-los)")
            los_result = type('LoSResult', (), {
                'received_powers': np.array([]),
                'propagation_delays': np.array([]),
                'channel_gains': np.array([]),
                'computation_time_ms': 0
            })()
        
        # Combine results with length validation
        logger.debug(f"LoS results - Powers: {len(los_result.received_powers)}, Delays: {len(los_result.propagation_delays)}, Gains: {len(los_result.channel_gains)}")
        logger.debug(f"NLoS results - Powers: {len(nlos_result.received_powers)}, Delays: {len(nlos_result.propagation_delays)}, Gains: {len(nlos_result.path_gains)}")
        
        # Ensure all arrays are numpy arrays and handle empty cases
        los_powers = np.asarray(los_result.received_powers)
        los_delays = np.asarray(los_result.propagation_delays)  
        los_gains = np.asarray(los_result.channel_gains)
        nlos_powers = np.asarray(nlos_result.received_powers)
        nlos_delays = np.asarray(nlos_result.propagation_delays)
        nlos_gains = np.asarray(nlos_result.path_gains)
        
        # Combine arrays safely
        combined_powers = np.concatenate([los_powers, nlos_powers]) if len(los_powers) > 0 or len(nlos_powers) > 0 else np.array([])
        combined_delays = np.concatenate([los_delays, nlos_delays]) if len(los_delays) > 0 or len(nlos_delays) > 0 else np.array([])
        combined_gains = np.concatenate([los_gains, nlos_gains]) if len(los_gains) > 0 or len(nlos_gains) > 0 else np.array([])
        
        # Validate combined arrays have same length
        if not (len(combined_powers) == len(combined_delays) == len(combined_gains)):
            raise CalculationError(
                f"Array length mismatch: powers({len(combined_powers)}), "
                f"delays({len(combined_delays)}), gains({len(combined_gains)})"
            )

        # NEW: Calculate CIR by reflection count if requested
        reflection_cir_data = None
        reflection_stats = None

        # Check if reflection count analysis is enabled and data contains ReflectionCount
        enable_reflection_analysis = getattr(self.config.system, 'enable_reflection_analysis', True)
        if enable_reflection_analysis and 'ReflectionCount' in data.columns:
            logger.info("Phase 3.1: Calculating CIR by reflection count")
            reflection_start = time.time()

            try:
                # Get reflection count statistics
                reflection_stats = self.path_engine.get_reflection_count_statistics(data)
                logger.info(f"Reflection count distribution: {reflection_stats.get('unique_reflection_counts', 0)} levels")

                # Calculate CIR for each reflection count with 0.1ns resolution
                time_resolution = getattr(self.config.system, 'time_resolution', 1e-10)  # Default 0.1ns
                max_reflections = getattr(self.config.system, 'max_reflection_count', None)

                reflection_cir_data = self.path_engine.calculate_cir_by_reflection_count(
                    data, channel_params,
                    time_resolution=time_resolution,
                    max_reflections=max_reflections
                )

                reflection_time = (time.time() - reflection_start) * 1000
                logger.info(f"Reflection count CIR analysis completed in {reflection_time:.1f}ms")

            except Exception as e:
                logger.warning(f"Reflection count analysis failed: {e}")
                reflection_cir_data = None
                reflection_stats = None
        
        # Generate time axis and discrete CIR with 0.1ns resolution
        time_resolution = getattr(self.config.system, 'time_resolution', 1e-10)  # Default 0.1ns
        if len(combined_delays) > 0:
            max_delay = np.max(combined_delays) * 1.2  # 20% margin
            time_steps = int(max_delay / time_resolution) + 1
            time_axis = np.arange(time_steps) * time_resolution  # Use arange for precise 0.1ns steps

            # Discretize CIR with precise time resolution
            cir_discrete = np.zeros(len(time_axis))
            delay_indices = np.round(combined_delays / time_resolution).astype(int)
            delay_indices = np.clip(delay_indices, 0, len(cir_discrete) - 1)

            # Separate LoS and NLoS for correct normalization
            nlos_count = len(nlos_result.received_powers)
            for i, power in enumerate(combined_powers):
                idx = delay_indices[i]
                # If this index corresponds to NLoS portion, later average by N
                cir_discrete[idx] += power

            # Apply 1/N averaging to the NLoS portion only
            if nlos_count > 0:
                # Build a mask for NLoS entries in combined arrays
                nlos_mask = np.zeros_like(combined_powers, dtype=bool)
                if len(los_result.received_powers) > 0:
                    nlos_mask[len(los_result.received_powers):] = True
                else:
                    nlos_mask[:] = True

                # Subtract NLoS contributions then add averaged ones
                cir_raw = np.zeros(len(time_axis))
                # Re-accumulate averaging precisely
                for i, power in enumerate(combined_powers):
                    idx = delay_indices[i]
                    if nlos_mask[i]:
                        cir_raw[idx] += power / float(nlos_count)
                    else:
                        cir_raw[idx] += power  # LoS direct addition
                cir_discrete = cir_raw
        else:
            time_axis = np.array([0.0])
            cir_discrete = np.array([0.0])
        
        # Create result data with reflection count information
        total_computation_time = los_result.computation_time_ms + nlos_result.computation_time_ms

        cir_results = CIRResultData(
            received_powers=combined_powers,
            propagation_delays=combined_delays,
            path_gains=combined_gains,
            time_axis=time_axis,
            cir_discrete=cir_discrete,
            computation_time_ms=total_computation_time,
            parameters=self.config_manager.get_channel_parameters(),
            statistics=self._calculate_channel_statistics(combined_powers, combined_delays, cir_discrete)
        )

        # NEW: Attach reflection count data if available
        if reflection_cir_data is not None:
            cir_results.reflection_cir_data = reflection_cir_data
            cir_results.reflection_statistics = reflection_stats
            logger.info(f"Attached reflection count data for {len(reflection_cir_data)} reflection levels")
        
        # Phase 3.5: Generate VLC channel statistics 
        logger.info("Phase 3.5: Generating VLC channel statistics")
        try:
            vlc_stats = self._generate_vlc_statistics(
                los_result=los_result,
                nlos_result=nlos_result,
                combined_powers=combined_powers,
                combined_delays=combined_delays,
                original_data=data
            )
            # Attach VLC statistics to results for later persistence
            cir_results.vlc_statistics = vlc_stats
            logger.info("VLC channel statistics generated successfully")
        except Exception as e:
            logger.warning(f"Failed to generate VLC statistics: {e}")
            cir_results.vlc_statistics = None
        
        # Cache the result
        try:
            self.cache_manager.put(cache_key, cir_results, ttl_seconds=3600, priority=2)
            logger.info("Calculation results cached successfully")
        except Exception as e:
            logger.warning(f"Failed to cache results: {e}")
        
        return cir_results
    
    def _calculate_los_component(self) -> LoSCalculationResult:
        """Calculate LoS component using theoretical formulas"""
        # Convert configuration to LoS calculator format
        led_configs = [
            LEDConfiguration(
                id=led.id,
                position=np.array(led.position),
                normal_vector=np.array(led.normal_vector),
                power_W=led.power_W,
                lambertian_order=led.lambertian_order,
                half_power_angle_deg=led.half_power_angle_deg
            )
            for led in self.config.led_sources
        ]
        
        pd_configs = [
            PhotoDetectorConfiguration(
                id=pd.id,
                position=np.array(pd.position),
                normal_vector=np.array(pd.normal_vector),
                area_m2=pd.area_m2,
                fov_deg=pd.fov_deg,
                optical_filter_gain=pd.optical_filter_gain,
                optical_concentration=pd.optical_concentration
            )
            for pd in self.config.photodetectors
        ]
        
        # Calculate LoS for all LED-PD pairs
        all_results = self.los_calculator.calculate_full_system(led_configs, pd_configs)
        
        # Combine results from all PDs
        combined_powers = []
        combined_delays = []
        combined_gains = []
        
        for pd_id, result in all_results.items():
            combined_powers.extend(result.received_powers)
            combined_delays.extend(result.propagation_delays)
            combined_gains.extend(result.channel_gains)
        
        return type('LoSResult', (), {
            'received_powers': np.array(combined_powers),
            'propagation_delays': np.array(combined_delays),
            'channel_gains': np.array(combined_gains),
            'computation_time_ms': sum(r.computation_time_ms for r in all_results.values())
        })()
    
    def _validate_calculation_results(self, results: CIRResultData):
        """Strictly validate calculation results"""
        if results.received_powers is None or len(results.received_powers) == 0:
            raise CalculationError("No valid paths calculated")
        
        if not np.all(np.isfinite(results.received_powers)):
            invalid_count = np.sum(~np.isfinite(results.received_powers))
            raise CalculationError(f"Calculation produced {invalid_count} invalid power values (NaN/Inf)")
        
        if np.all(results.received_powers <= 0):
            raise CalculationError("All calculated powers are zero or negative")
        
        total_power = np.sum(results.received_powers)
        if total_power <= 0:
            raise CalculationError(f"Invalid total received power: {total_power}W")
        
        if results.cir_discrete is not None and not np.all(np.isfinite(results.cir_discrete)):
            raise CalculationError("CIR discrete values contain NaN/Inf")
        
        logger.info(f"Calculation validation passed: {len(results.received_powers)} paths, "
                   f"total power {total_power:.2e}W")
    
    def _persist_results(self, results: CIRResultData, name: str, output_dir: Path) -> str:
        """Persist calculation results (critical operation)"""
        try:
            result_id = self.data_store.save_cir_results(
                name, results, tags=["complete_analysis"], analysis_dir=str(output_dir)
            )
            
            # Also save as JSON for easy access
            results_json = output_dir / f"{name}_results.json"
            with open(results_json, 'w') as f:
                import json
                json.dump(results.to_dict(), f, indent=2, default=str)
            
            # Save VLC statistics if available
            if hasattr(results, 'vlc_statistics') and results.vlc_statistics is not None:
                vlc_stats_json = output_dir / f"{name}_vlc_statistics.json"
                with open(vlc_stats_json, 'w') as f:
                    json.dump(results.vlc_statistics.to_dict(), f, indent=2, default=str)
                logger.info(f"VLC statistics saved: {vlc_stats_json}")
            
            logger.info(f"Results persisted successfully: {result_id}")
            return result_id
            
        except Exception as e:
            raise SystemResourceError(f"Failed to persist results: {e}")
    
    def _generate_visualizations_safely(self, results: CIRResultData, 
                                      name: str, output_dir: Path, original_data: pd.DataFrame = None) -> Dict[str, List[Path]]:
        """Generate visualizations with graceful error handling"""
        plot_files = {}
        
        try:
            viz_dir = output_dir / "visualizations"
            viz_dir.mkdir(exist_ok=True)
            
            # Prepare data for visualization
            viz_data = results.to_dict()
            viz_data['analysis_name'] = name
            
            # Try new visualization system first
            try:
                new_plot_files = self._generate_new_visualizations(results, name, viz_dir, original_data)
                plot_files.update(new_plot_files)
                logger.info(f"Generated {len(new_plot_files)} new visualization types")
            except Exception as e:
                logger.warning(f"New visualization system failed: {e}")

            return plot_files
            
        except Exception as e:
            logger.warning(f"Visualization generation failed: {e}")
            return {}  # Return empty dict but don't fail analysis
    
    def _generate_new_visualizations(self, results: CIRResultData, 
                                   name: str, viz_dir: Path, original_data: pd.DataFrame = None) -> Dict[str, List[Path]]:
        """Generate visualizations using new modular system"""
        plot_files = {}
        
        # Create visualization factory
        factory = create_visualization_suite(theme_name='professional')
        
        # Prepare data for different plot types separately to avoid length mismatch
        
        # Prepare angle-power relationship data (path-level data)
        angle_data = {}
        if original_data is not None and len(results.received_powers) > 0:
            # Use all paths (both LoS and NLoS) to match calculated results 
            # The calculation includes LoS paths calculated theoretically + NLoS paths from path tracing
            filtered_data = original_data
            
            # Align number of rows between original path data and results arrays
            n_results = len(results.received_powers)
            k = min(len(filtered_data), n_results)
            if k > 0:
                # Take the first k rows to ensure aligned lengths
                filtered_data = filtered_data.iloc[:k]

                # Extract angle and path information
                if 'EmissionAngle_rad' in filtered_data.columns:
                    angle_data['EmissionAngle_rad'] = filtered_data['EmissionAngle_rad'].values
                if 'ReceptionAngle_rad' in filtered_data.columns:
                    angle_data['ReceptionAngle_rad'] = filtered_data['ReceptionAngle_rad'].values
                if 'PathLength_m' in filtered_data.columns:
                    angle_data['PathLength_m'] = filtered_data['PathLength_m'].values
                if 'ReflectionCount' in filtered_data.columns:
                    angle_data['ReflectionCount'] = filtered_data['ReflectionCount'].values

                # Add power and delay data (path-level, calculated results) with aligned length
                angle_data['ReceivedPower'] = results.received_powers[:k]
                angle_data['received_powers'] = results.received_powers[:k]
                angle_data['propagation_delays'] = results.propagation_delays[:k]
        
        # Prepare CIR data (time-axis level data)
        cir_data = {
            'time_axis': results.time_axis,
            'cir_discrete': results.cir_discrete
        }
        
        # Check if we have angle-power data
        has_angle_data = all(field in angle_data for field in ['EmissionAngle_rad', 'ReceptionAngle_rad', 'ReceivedPower'])
        # Check if we have reflection statistics data
        has_reflection_data = all(field in angle_data for field in ['ReflectionCount', 'received_powers'])
        # Check if we have power-delay data (independent of angle data)
        has_power_delay_data = all(field in angle_data for field in ['propagation_delays', 'received_powers'])
        
        # Debug info removed - visualization working correctly
        
        # Generate angle-power relationship plots if data is available
        if has_angle_data:
            angle_plot_types = [
                'angle_power_heatmap',
                'angle_power_scatter'
            ]

            for plot_type in angle_plot_types:
                try:
                    config = PlotConfig(
                        title=f"{name} - {plot_type.replace('_', ' ').title()}",
                        width_inches=12,
                        height_inches=8,
                        save_formats=['png']
                    )

                    request = PlotRequest(
                        plot_type=plot_type,
                        data=angle_data,
                        config=config,
                        output_path=viz_dir / f"{name}_{plot_type}"
                    )

                    result = factory.create_plot(request)

                    if result.success:
                        plot_files[plot_type] = result.output_paths
                        logger.info(f"Generated {plot_type}: {result.primary_output}")
                    else:
                        logger.warning(f"Failed to generate {plot_type}: {result.error_message}")

                except Exception as e:
                    logger.warning(f"Error generating {plot_type}: {e}")

        # Generate reflection statistics plot if reflection data is available
        if has_reflection_data:
            try:
                config = PlotConfig(
                    title=f"{name} - Reflection Statistics Analysis",
                    width_inches=16,
                    height_inches=12,
                    save_formats=['png', 'pdf']
                )

                request = PlotRequest(
                    plot_type='reflection_statistics',
                    data=angle_data,
                    config=config,
                    output_path=viz_dir / f"{name}_reflection_statistics"
                )

                result = factory.create_plot(request)

                if result.success:
                    plot_files['reflection_statistics'] = result.output_paths
                    logger.info(f"Generated reflection statistics: {result.primary_output}")
                else:
                    logger.warning(f"Failed to generate reflection statistics: {result.error_message}")

            except Exception as e:
                logger.warning(f"Error generating reflection statistics: {e}")

        # Generate power-delay plot independently when available
        if has_power_delay_data:
            try:
                config = PlotConfig(
                    title=f"{name} - Power Delay",
                    width_inches=12,
                    height_inches=8,
                    save_formats=['png']
                )

                request = PlotRequest(
                    plot_type='power_delay',
                    data=angle_data,
                    config=config,
                    output_path=viz_dir / f"{name}_power_delay"
                )

                result = factory.create_plot(request)
                if result.success:
                    plot_files['power_delay'] = result.output_paths
                    logger.info(f"Generated power_delay: {result.primary_output}")
                else:
                    logger.warning(f"Failed to generate power_delay: {result.error_message}")
            except Exception as e:
                logger.warning(f"Error generating power_delay: {e}")
        
        # Generate CIR plots if data is available
        has_cir_data = all(field in cir_data for field in ['time_axis', 'cir_discrete'])
        
        if has_cir_data:
            cir_plot_types = [
                'impulse_response_combined',
                'frequency_response'
            ]
            
            for plot_type in cir_plot_types:
                try:
                    config = PlotConfig(
                        title=f"{name} - {plot_type.replace('_', ' ').title()}",
                        width_inches=12,
                        height_inches=6,
                        save_formats=['png']
                    )
                    
                    request = PlotRequest(
                        plot_type=plot_type,
                        data=cir_data,
                        config=config,
                        output_path=viz_dir / f"{name}_{plot_type}"
                    )
                    
                    result = factory.create_plot(request)
                    
                    if result.success:
                        plot_files[plot_type] = result.output_paths
                        logger.info(f"Generated {plot_type}: {result.primary_output}")
                    else:
                        logger.warning(f"Failed to generate {plot_type}: {result.error_message}")
                        
                except Exception as e:
                    logger.warning(f"Error generating {plot_type}: {e}")
        
        return plot_files
    
    def _export_results_safely(self, results: CIRResultData,
                             name: str, output_dir: Path) -> Dict[str, Path]:
        """Export results in multiple formats with graceful error handling"""
        export_files = {}

        # Separate data formats from image formats
        data_formats = ['csv', 'json', 'hdf5', 'excel']
        image_formats = ['png', 'pdf', 'svg']

        for format_type in self.config.export.formats:
            try:
                if format_type in data_formats:
                    # Use export service for data formats
                    export_path = output_dir / f"{name}_export"
                    metadata = self.export_service.export_data(
                        results.to_dict(), name, format_type
                    )
                    export_files[format_type] = Path(metadata.source_name)

                elif format_type in image_formats:
                    # Image formats are handled by visualization generation
                    logger.info(f"Image format {format_type} handled by visualization system")
                    continue

                else:
                    logger.warning(f"Unknown export format: {format_type}")
                    continue

            except Exception as e:
                logger.warning(f"Export to {format_type} failed: {e}")
                continue  # Try other formats

        # NEW: Export reflection count data if available
        if hasattr(results, 'reflection_cir_data') and results.reflection_cir_data is not None:
            logger.info("Exporting reflection count CIR data")
            try:
                reflection_exports = self.export_service.export_reflection_count_cir(
                    results.reflection_cir_data,
                    results.reflection_statistics or {},
                    f"{name}_reflection",
                    formats=['csv']  # Start with CSV export
                )

                # Add reflection export files to main export files
                for format_type, metadata in reflection_exports.items():
                    export_files[f'reflection_{format_type}'] = Path(metadata.source_name)

                logger.info(f"Successfully exported reflection count data to {len(reflection_exports)} formats")

            except Exception as e:
                logger.warning(f"Failed to export reflection count data: {e}")

        if export_files:
            logger.info(f"Successfully exported to {len(export_files)} formats")
        else:
            logger.warning("All export formats failed")

        return export_files
    
    def _calculate_channel_statistics(self, powers: np.ndarray, delays: np.ndarray, 
                                    cir: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive channel statistics"""
        total_power = np.sum(powers)
        
        statistics = {
            'total_power': total_power,
            'peak_power': np.max(powers) if len(powers) > 0 else 0.0,
            'mean_power': np.mean(powers) if len(powers) > 0 else 0.0,
            'power_std': np.std(powers) if len(powers) > 0 else 0.0,
            'path_count': len(powers)
        }
        
        if len(delays) > 0 and total_power > 0:
            # Weighted statistics
            weights = powers / total_power
            mean_delay = np.sum(delays * weights)
            rms_delay_spread = np.sqrt(np.sum((delays - mean_delay)**2 * weights))
            
            statistics.update({
                'mean_delay_ns': mean_delay * 1e9,
                'rms_delay_spread_ns': rms_delay_spread * 1e9,
                'min_delay_ns': np.min(delays) * 1e9,
                'max_delay_ns': np.max(delays) * 1e9
            })
        
        return statistics
    
    def _calculate_analysis_metrics(self, total_time: float, data_time: float,
                                  calc_time: float, storage_time: float,
                                  viz_time: float, export_time: float,
                                  paths_processed: int, quality_score: float) -> AnalysisMetrics:
        """Calculate comprehensive analysis metrics"""
        
        # Get memory usage info
        memory_info = psutil.virtual_memory()
        current_memory_mb = memory_info.used / 1024**2
        
        # Get cache statistics
        cache_stats = self.cache_manager.get_statistics()
        cache_hit_ratio = cache_stats['overall']['hit_ratio']
        
        return AnalysisMetrics(
            total_time_ms=total_time,
            data_processing_time_ms=data_time,
            calculation_time_ms=calc_time,
            storage_time_ms=storage_time,
            visualization_time_ms=viz_time,
            export_time_ms=export_time,
            memory_peak_mb=current_memory_mb,
            memory_savings_mb=0.0,  # Would need baseline to calculate
            cache_hit_ratio=cache_hit_ratio,
            paths_processed=paths_processed,
            quality_score=quality_score
        )
    
    def _generate_vlc_statistics(self, los_result: Any, nlos_result: Any,
                               combined_powers: np.ndarray, combined_delays: np.ndarray,
                               original_data: pd.DataFrame) -> Any:
        """Generate comprehensive VLC channel statistics"""
        try:
            # Create VLC statistics analyzer
            analyzer = create_vlc_statistics_analyzer()
            
            # Generate comprehensive statistics
            vlc_stats = analyzer.analyze_channel_statistics(
                los_result=los_result,
                nlos_result=nlos_result,
                combined_powers=combined_powers,
                combined_delays=combined_delays,
                original_data=original_data
            )
            
            # Log statistics summary for user feedback
            summary = analyzer.format_statistics_summary(vlc_stats)
            logger.info(f"VLC Channel Statistics:\n{summary}")
            
            return vlc_stats
            
        except Exception as e:
            logger.error(f"Failed to generate VLC statistics: {e}")
            raise