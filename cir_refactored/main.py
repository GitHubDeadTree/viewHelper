#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main Application Entry Point for CIR Calculator
Unified interface for the refactored CIR calculation system

This is the main entry point that coordinates all components of the CIR
calculator system, providing a unified interface for users while maintaining
strict error handling and comprehensive logging.

Author: AI Assistant
Date: 2025-01-22
"""

import sys
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any

# Import CLI and core components
from cir_refactored.cli import CLIInterface, UserInputError
from cir_refactored.config.config_manager import ConfigManager, ConfigurationError
from cir_refactored.core.workflow import (
    CIRWorkflowOrchestrator,
    DataQualityError,
    CalculationError,
    SystemResourceError
)

# Configure application logger
logging.basicConfig(
    level=logging.INFO,
    format='【%(levelname)s】 %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

class CIRCalculatorApp:
    """
    Main CIR Calculator application
    
    Coordinates the complete analysis pipeline from command line input
    to final results, implementing strict error handling and user-friendly
    output while maintaining scientific accuracy.
    """
    
    def __init__(self):
        """Initialize application"""
        self.cli = CLIInterface()
        self.config_manager: Optional[ConfigManager] = None
        self.workflow: Optional[CIRWorkflowOrchestrator] = None
        
        # Performance tracking
        self.app_start_time = time.time()
    
    def run(self, args: Optional[list] = None) -> int:
        """
        Main application entry point
        
        Args:
            args: Command line arguments (None = sys.argv)
            
        Returns:
            Exit code (0 = success, 1 = error)
        """
        try:
            # Phase 1: Parse and validate command line arguments
            parsed_args = self.cli.parse_arguments(args)
            self.cli.configure_logging(parsed_args)
            
            logger.info("CIR Calculator - Refactored High-Performance Version")
            logger.info("="*60)
            
            # Phase 2: Handle special operation modes
            if parsed_args.validate_only:
                return self._validate_configuration_only(parsed_args)
            
            # Phase 3: Initialize configuration and workflow
            self._initialize_system(parsed_args)
            
            # Phase 4: Execute analysis workflow
            if parsed_args.dry_run:
                return self._execute_dry_run(parsed_args)
            elif parsed_args.benchmark:
                return self._execute_benchmark(parsed_args)
            else:
                return self._execute_analysis(parsed_args)
        
        except UserInputError as e:
            self._handle_user_error(e)
            return 1
        
        except (DataQualityError, ConfigurationError) as e:
            self._handle_data_error(e)
            return 1
        
        except CalculationError as e:
            self._handle_calculation_error(e)
            return 1
        
        except SystemResourceError as e:
            self._handle_system_error(e)
            return 1
        
        except KeyboardInterrupt:
            logger.error("Analysis interrupted by user")
            return 1
        
        except Exception as e:
            self._handle_unexpected_error(e)
            return 1
    
    def _initialize_system(self, args):
        """Initialize configuration and workflow components"""
        logger.info("Initializing system components...")
        
        # Initialize configuration manager
        config_file = Path(args.config) if args.config else None
        self.config_manager = ConfigManager(config_file)
        
        # Load and validate configuration
        config = self.config_manager.load_or_create_configuration()
        
        # Override configuration with command line arguments
        self._apply_cli_overrides(config, args)
        
        # Initialize workflow orchestrator
        output_dir = Path(args.output) if args.output else None
        self.workflow = CIRWorkflowOrchestrator(self.config_manager, output_dir)
        
        logger.info("System initialization completed")
    
    def _apply_cli_overrides(self, config, args):
        """Apply command line argument overrides to configuration"""
        
        # Override system parameters
        if args.memory_limit is not None:
            config.system.memory_limit_mb = args.memory_limit

        if args.workers is not None:
            config.system.parallel_workers = args.workers

        if args.cache_size is not None:
            config.system.cache_size_mb = args.cache_size

        if args.quality_threshold is not None:
            config.system.quality_threshold = args.quality_threshold

        # NEW: Apply calculation parameters
        if hasattr(args, 'time_resolution') and args.time_resolution is not None:
            config.system.time_resolution = args.time_resolution
            logger.info(f"Time resolution set to {args.time_resolution*1e9:.1f} ns")

        if hasattr(args, 'max_reflections') and args.max_reflections is not None:
            config.system.max_reflection_count = args.max_reflections
            logger.info(f"Maximum reflection count set to {args.max_reflections}")

        if hasattr(args, 'disable_reflection_analysis') and args.disable_reflection_analysis:
            config.system.enable_reflection_analysis = False
            logger.info("Reflection count analysis disabled")

        if hasattr(args, 'reflection_export_only') and args.reflection_export_only:
            config.system.reflection_export_only = True
            logger.info("Export mode: reflection count data only")
        
        # New: control LoS computation via CLI flag
        if hasattr(args, 'no_los') and args.no_los:
            config.system.compute_los = False
        
        # Override export parameters
        if args.formats:
            config.export.formats = [f.strip() for f in args.formats.split(',')]
        
        if args.no_compression:
            config.export.compression = False
        
        if args.precision is not None:
            config.export.decimal_precision = args.precision
        
        logger.info(f"Configuration overrides applied: "
                   f"workers={config.system.parallel_workers}, "
                   f"memory_limit={config.system.memory_limit_mb}MB, "
                   f"formats={config.export.formats}, "
                   f"compute_los={getattr(config.system, 'compute_los', True)}, "
                   f"time_resolution={getattr(config.system, 'time_resolution', 1e-10)*1e9:.1f}ns")
    
    def _validate_configuration_only(self, args) -> int:
        """Validate configuration file and exit"""
        try:
            if not args.config:
                logger.error("--validate-only requires --config argument")
                return 1
            
            config_path = Path(args.config)
            logger.info(f"Validating configuration: {config_path}")
            
            config_manager = ConfigManager(config_path)
            config = config_manager.load_or_create_configuration()
            
            logger.info("【OK】 Configuration validation successful!")
            
            # Print configuration summary
            logger.info(f"LED sources: {len(config.led_sources)}")
            logger.info(f"Photodetectors: {len(config.photodetectors)}")
            logger.info(f"Quality threshold: {config.system.quality_threshold}%")
            logger.info(f"Export formats: {', '.join(config.export.formats)}")
            
            return 0
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return 1
    
    def _execute_dry_run(self, args) -> int:
        """Execute dry run - validate inputs without calculation"""
        try:
            logger.info("Executing dry run - validation only")
            
            # Validate input file
            input_path = Path(args.input)
            logger.info(f"Input file: {input_path}")
            logger.info(f"File size: {input_path.stat().st_size / 1024**2:.1f} MB")
            
            # Validate system resources
            self.workflow._validate_inputs(input_path)
            self.workflow._check_system_resources(input_path)
            
            # Test data loading (first chunk only)
            logger.info("Testing data loading...")
            data_processor = self.workflow.data_processor
            
            for chunk in data_processor.load_csv_streaming(input_path):
                logger.info(f"Data preview: {len(chunk)} rows, "
                           f"columns: {list(chunk.columns)}")
                break  # Only test first chunk
            
            logger.info("【OK】 Dry run completed successfully!")
            logger.info("All validations passed - ready for analysis")
            
            return 0
            
        except Exception as e:
            logger.error(f"Dry run failed: {e}")
            return 1
    
    def _execute_benchmark(self, args) -> int:
        """Execute performance benchmark"""
        logger.info("Executing performance benchmark...")
        
        try:
            # Run normal analysis with performance tracking
            result = self._execute_analysis_workflow(args)
            
            if result:
                # Display performance metrics
                self._display_benchmark_results(result.calculation_metrics)
            
            return 0
            
        except Exception as e:
            logger.error(f"Benchmark failed: {e}")
            return 1
    
    def _execute_analysis(self, args) -> int:
        """Execute complete CIR analysis"""
        logger.info("Starting CIR analysis...")
        
        try:
            result = self._execute_analysis_workflow(args)
            
            if result and result.success:
                self._display_success_summary(result)
                return 0
            else:
                logger.error("Analysis completed but with errors")
                return 1
            
        except Exception as e:
            # Error already logged in workflow, just return error code
            return 1
    
    def _execute_analysis_workflow(self, args):
        """Execute the complete analysis workflow"""
        input_path = Path(args.input)
        analysis_name = args.name or input_path.stem
        
        logger.info(f"Input file: {input_path}")
        logger.info(f"Analysis name: {analysis_name}")
        logger.info(f"Output directory: {self.workflow.output_base_dir}")
        
        # Execute complete workflow
        result = self.workflow.execute_complete_analysis(input_path, analysis_name)
        
        return result
    
    def _display_success_summary(self, result):
        """Display success summary and results"""
        logger.info("="*60)
        logger.info("【SUCCESS】 CIR Analysis completed successfully!")
        logger.info("="*60)
        
        # Analysis summary
        logger.info(f"Analysis ID: {result.result_id}")
        logger.info(f"Output directory: {result.output_directory}")
        
        # Data quality summary
        quality = result.data_quality
        logger.info(f"Data quality: {quality.quality_percentage:.1f}% "
                   f"({quality.valid_paths:,}/{quality.total_paths:,} paths)")
        
        # Calculation results summary
        cir = result.cir_results
        if cir.statistics:
            stats = cir.statistics
            logger.info(f"Total received power: {stats.get('total_power', 0):.2e} W")
            if 'mean_delay_ns' in stats:
                logger.info(f"Mean delay: {stats['mean_delay_ns']:.1f} ns")
            if 'rms_delay_spread_ns' in stats:
                logger.info(f"RMS delay spread: {stats['rms_delay_spread_ns']:.1f} ns")
        
        # Performance summary
        metrics = result.calculation_metrics
        logger.info(f"Total computation time: {metrics.total_time_ms:.0f} ms")
        logger.info(f"Peak memory usage: {metrics.memory_peak_mb:.0f} MB")
        
        # File outputs summary
        if result.visualization_files:
            viz_count = sum(len(files) for files in result.visualization_files.values())
            logger.info(f"Visualizations generated: {viz_count} files")
        
        if result.export_files:
            logger.info(f"Data exported in {len(result.export_files)} formats: "
                       f"{', '.join(result.export_files.keys())}")
        
        logger.info("="*60)
        
        # Detailed file listing if verbose
        if logger.getEffectiveLevel() <= logging.INFO:
            logger.info("Generated files:")
            for viz_type, files in result.visualization_files.items():
                for file_path in files:
                    logger.info(f"  📊 {file_path}")
            
            for format_type, file_path in result.export_files.items():
                logger.info(f"  📁 {file_path}")
    
    def _display_benchmark_results(self, metrics):
        """Display detailed benchmark results"""
        logger.info("="*60)
        logger.info("【BENCHMARK】 Performance Results")
        logger.info("="*60)
        
        logger.info(f"Total analysis time: {metrics.total_time_ms:.0f} ms")
        logger.info(f"├─ Data processing: {metrics.data_processing_time_ms:.0f} ms "
                   f"({metrics.data_processing_time_ms/metrics.total_time_ms*100:.1f}%)")
        logger.info(f"├─ CIR calculation: {metrics.calculation_time_ms:.0f} ms "
                   f"({metrics.calculation_time_ms/metrics.total_time_ms*100:.1f}%)")
        logger.info(f"├─ Data storage: {metrics.storage_time_ms:.0f} ms "
                   f"({metrics.storage_time_ms/metrics.total_time_ms*100:.1f}%)")
        logger.info(f"├─ Visualization: {metrics.visualization_time_ms:.0f} ms "
                   f"({metrics.visualization_time_ms/metrics.total_time_ms*100:.1f}%)")
        logger.info(f"└─ Export: {metrics.export_time_ms:.0f} ms "
                   f"({metrics.export_time_ms/metrics.total_time_ms*100:.1f}%)")
        
        logger.info(f"\nMemory usage: {metrics.memory_peak_mb:.0f} MB peak")
        logger.info(f"Cache performance: {metrics.cache_hit_ratio:.1%} hit ratio")
        logger.info(f"Processing rate: {metrics.paths_processed/metrics.total_time_ms*1000:.0f} paths/second")
        logger.info(f"Data quality score: {metrics.quality_score:.1f}%")
        
        # Performance rating
        if metrics.total_time_ms < 10000:  # < 10 seconds
            rating = "Excellent"
        elif metrics.total_time_ms < 30000:  # < 30 seconds
            rating = "Good"
        elif metrics.total_time_ms < 60000:  # < 1 minute
            rating = "Fair"
        else:
            rating = "Needs optimization"
        
        logger.info(f"Performance rating: {rating}")
    
    def _handle_user_error(self, error: UserInputError):
        """Handle user input errors with helpful guidance"""
        logger.error(f"Input validation failed: {error}")
        
        if hasattr(error, 'suggestions') and error.suggestions:
            logger.error("Suggestions:")
            for suggestion in error.suggestions:
                logger.error(f"  • {suggestion}")
        
        logger.error(f"\nFor usage help: python {sys.argv[0]} --help")
    
    def _handle_data_error(self, error: Exception):
        """Handle data quality and configuration errors"""
        logger.error(f"Data/Configuration error: {error}")
        logger.error("Please check your input data and configuration files")
    
    def _handle_calculation_error(self, error: CalculationError):
        """Handle calculation errors"""
        logger.error(f"Calculation failed: {error}")
        logger.error("This indicates a problem with the numerical computation")
        logger.error("Please check your input data for validity")
    
    def _handle_system_error(self, error: SystemResourceError):
        """Handle system resource errors"""
        logger.error(f"System resource error: {error}")
        logger.error("Try reducing memory usage or freeing up disk space")
    
    def _handle_unexpected_error(self, error: Exception):
        """Handle unexpected errors"""
        logger.error(f"Unexpected error occurred: {type(error).__name__}: {error}")
        
        # Log full traceback in debug mode
        if logger.getEffectiveLevel() <= logging.DEBUG:
            import traceback
            logger.debug("Full traceback:")
            logger.debug(traceback.format_exc())
        
        logger.error("This is likely a bug - please report it with your input data")

def main() -> int:
    """Main entry point for the application"""
    app = CIRCalculatorApp()
    return app.run()

if __name__ == "__main__":
    sys.exit(main())