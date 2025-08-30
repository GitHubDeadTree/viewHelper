#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR Calculator - Refactored High-Performance Package
Provides unified Python API for VLC channel impulse response calculations

This package implements a comprehensive CIR calculation system with:
- High-performance data processing and calculation engines
- Theoretical LoS calculations and path-tracing integration
- Multi-layer caching and performance optimization
- Independent data-driven visualization
- Strict error handling and scientific accuracy

Author: AI Assistant
Date: 2025-01-22
Version: 2.0
"""

__version__ = "2.0.0"
__author__ = "AI Assistant"
__email__ = "assistant@example.com"
__description__ = "High-performance CIR calculator for VLC systems"

# Import core classes for public API
from .config.config_manager import (
    ConfigManager,
    CIRConfiguration,
    LEDConfiguration,
    PhotoDetectorConfiguration,
    SystemConfiguration,
    ExportConfiguration,
    ConfigurationError,
    UserInputError
)

from .core.workflow import (
    CIRWorkflowOrchestrator,
    AnalysisOutput,
    AnalysisMetrics,
    DataQualityError,
    CalculationError,
    SystemResourceError
)

from .core.data_processor import (
    DataProcessor,
    DataQuality,
    ProcessingStats
)

from .core.calculation_engine import (
    VectorizedPathEngine,
    CalculationResult,
    ChannelParameters
)

from .core.los_calculator import (
    LoSCalculator,
    LoSCalculationResult,
    LoSGeometry
)

from .persistence.data_store import (
    DataStore,
    CIRResultData,
    StorageConfig
)

from .persistence.cache_manager import (
    CacheManager,
    cached
)

from .persistence.export_service import (
    ExportService,
    ExportConfiguration as ExportConfig
)

from .visualization.plot_generator import (
    IndependentVisualizationEngine,
    CIRPlotGenerator,
    PlotTheme
)

from .cli import CLIInterface
from .main import CIRCalculatorApp

from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import logging

# Configure package logger
logging.getLogger(__name__).addHandler(logging.NullHandler())

class CIRCalculator:
    """
    High-level CIR Calculator interface
    
    Provides a simplified Python API for CIR calculations with automatic
    configuration management, caching, and result handling.
    
    Example:
        # Basic usage
        calculator = CIRCalculator()
        results = calculator.analyze_file("data.csv")
        
        # Advanced usage with custom configuration
        config = CIRConfiguration.from_file("config.json")
        calculator = CIRCalculator(config)
        results = calculator.analyze_file("data.csv")
        calculator.generate_plots(results)
        calculator.export_results(results, formats=["hdf5", "excel"])
    """
    
    def __init__(self, config: Optional[Union[CIRConfiguration, str, Path]] = None,
                 output_dir: Optional[Union[str, Path]] = None):
        """
        Initialize CIR Calculator
        
        Args:
            config: Configuration object, file path, or None for default
            output_dir: Base output directory (default: CIRResult)
        """
        self.output_dir = Path(output_dir or "CIRResult")
        
        # Initialize configuration manager
        if isinstance(config, (str, Path)):
            self.config_manager = ConfigManager(Path(config))
        elif isinstance(config, CIRConfiguration):
            self.config_manager = ConfigManager()
            self.config_manager.config = config
        else:
            self.config_manager = ConfigManager()
        
        # Load configuration
        self.config = self.config_manager.load_or_create_configuration()
        
        # Initialize workflow orchestrator
        self.workflow = CIRWorkflowOrchestrator(self.config_manager, self.output_dir)
    
    def analyze_file(self, input_file: Union[str, Path], 
                    analysis_name: Optional[str] = None) -> AnalysisOutput:
        """
        Analyze CIR data from CSV file
        
        Args:
            input_file: Path to input CSV file
            analysis_name: Optional analysis name (defaults to filename)
            
        Returns:
            Complete analysis output with results and metadata
            
        Raises:
            DataQualityError: If data quality is insufficient
            CalculationError: If calculations fail
            SystemResourceError: If system resources are insufficient
        """
        input_path = Path(input_file)
        if analysis_name is None:
            analysis_name = input_path.stem
        
        return self.workflow.execute_complete_analysis(input_path, analysis_name)
    
    def generate_plots(self, results: Union[AnalysisOutput, CIRResultData],
                      output_dir: Optional[Union[str, Path]] = None,
                      plot_types: Optional[List[str]] = None) -> Dict[str, List[Path]]:
        """
        Generate visualization plots from results
        
        Args:
            results: Analysis results or CIR result data
            output_dir: Output directory for plots
            plot_types: Specific plot types to generate
            
        Returns:
            Dictionary mapping plot types to generated file paths
        """
        if isinstance(results, AnalysisOutput):
            cir_data = results.cir_results
            analysis_name = results.analysis_name
        else:
            cir_data = results
            analysis_name = "analysis"
        
        viz_dir = Path(output_dir) if output_dir else self.output_dir / "plots"
        viz_engine = IndependentVisualizationEngine(output_dir=viz_dir)
        
        return viz_engine.generate_complete_analysis(cir_data.to_dict(), analysis_name)
    
    def export_results(self, results: Union[AnalysisOutput, CIRResultData],
                      formats: List[str] = ["csv", "json"],
                      output_dir: Optional[Union[str, Path]] = None,
                      base_name: Optional[str] = None) -> Dict[str, Path]:
        """
        Export results in multiple formats
        
        Args:
            results: Analysis results or CIR result data
            formats: List of export formats
            output_dir: Output directory
            base_name: Base name for export files
            
        Returns:
            Dictionary mapping formats to exported file paths
        """
        if isinstance(results, AnalysisOutput):
            cir_data = results.cir_results
            export_name = base_name or results.analysis_name
        else:
            cir_data = results
            export_name = base_name or "export"
        
        export_dir = Path(output_dir) if output_dir else self.output_dir / "exports"
        export_service = ExportService(export_dir)
        
        return export_service.export_cir_results(cir_data.to_dict(), export_name, formats)
    
    def get_statistics(self, results: Union[AnalysisOutput, CIRResultData]) -> Dict[str, Any]:
        """
        Get comprehensive statistics from results
        
        Args:
            results: Analysis results or CIR result data
            
        Returns:
            Dictionary of statistical metrics
        """
        if isinstance(results, AnalysisOutput):
            return {
                'analysis_metrics': results.calculation_metrics,
                'data_quality': results.data_quality,
                'channel_statistics': results.cir_results.statistics
            }
        else:
            return results.statistics
    
    def validate_input_file(self, input_file: Union[str, Path]) -> bool:
        """
        Validate input CSV file without performing calculation
        
        Args:
            input_file: Path to input CSV file
            
        Returns:
            True if valid
            
        Raises:
            DataQualityError: If file or data is invalid
        """
        input_path = Path(input_file)
        
        # Basic file validation
        self.workflow._validate_inputs(input_path)
        
        # Test data loading
        data_processor = self.workflow.data_processor
        for chunk in data_processor.load_csv_streaming(input_path):
            # Validate first chunk
            valid_chunk, issues = data_processor.validate_chunk(chunk)
            if len(issues) > 0:
                raise DataQualityError(f"Data validation issues found: {issues}")
            break
        
        return True
    
    @classmethod
    def create_default_config(cls, output_file: Optional[Union[str, Path]] = None) -> Path:
        """
        Create default configuration file
        
        Args:
            output_file: Output configuration file path
            
        Returns:
            Path to created configuration file
        """
        config_path = Path(output_file or "cir_config.json")
        config_manager = ConfigManager(config_path)
        config_manager.load_or_create_configuration()
        
        return config_path
    
    @property
    def cache_statistics(self) -> Dict[str, Any]:
        """Get cache performance statistics"""
        return self.workflow.cache_manager.get_statistics()
    
    def clear_cache(self):
        """Clear all caches"""
        self.workflow.cache_manager.clear()
    
    def optimize_performance(self):
        """Run performance optimization"""
        return self.workflow.performance_optimizer.optimize_memory_usage()

class AnalysisConfig:
    """Configuration builder for analysis parameters"""
    
    @classmethod
    def from_file(cls, config_file: Union[str, Path]) -> CIRConfiguration:
        """Load configuration from file"""
        config_manager = ConfigManager(Path(config_file))
        return config_manager.load_or_create_configuration()
    
    @classmethod
    def create_default(cls) -> CIRConfiguration:
        """Create default configuration"""
        config_manager = ConfigManager()
        return config_manager._create_default_configuration()
    
    @classmethod
    def for_led_array(cls, led_positions: List[List[float]], 
                     led_power: float = 1.0,
                     pd_position: List[float] = [0, 0, 0],
                     pd_area_m2: float = 1e-6) -> CIRConfiguration:
        """Create configuration for LED array setup"""
        
        # Create LED configurations
        led_sources = []
        for i, pos in enumerate(led_positions):
            led = LEDConfiguration(
                id=f"LED_{i+1}",
                position=pos,
                normal_vector=[0.0, 0.0, -1.0],  # Pointing down
                power_W=led_power,
                lambertian_order=1.0
            )
            led_sources.append(led)
        
        # Create PD configuration
        photodetector = PhotoDetectorConfiguration(
            id="PD_1",
            position=pd_position,
            normal_vector=[0.0, 0.0, 1.0],  # Pointing up
            area_m2=pd_area_m2,
            fov_deg=180.0
        )
        
        return CIRConfiguration(
            system=SystemConfiguration(),
            led_sources=led_sources,
            photodetectors=[photodetector],
            export=ExportConfiguration()
        )

# Convenience functions for quick analysis
def analyze_csv(input_file: Union[str, Path], 
               config_file: Optional[Union[str, Path]] = None,
               output_dir: Optional[Union[str, Path]] = None) -> AnalysisOutput:
    """
    Quick CIR analysis from CSV file
    
    Args:
        input_file: Path to input CSV file
        config_file: Optional configuration file
        output_dir: Optional output directory
        
    Returns:
        Analysis results
    """
    calculator = CIRCalculator(config_file, output_dir)
    return calculator.analyze_file(input_file)

def create_config_template(output_file: Union[str, Path] = "cir_config.json"):
    """
    Create configuration file template
    
    Args:
        output_file: Output configuration file path
    """
    return CIRCalculator.create_default_config(output_file)

def validate_csv(input_file: Union[str, Path]) -> bool:
    """
    Validate CSV file for CIR analysis
    
    Args:
        input_file: Path to input CSV file
        
    Returns:
        True if valid
    """
    calculator = CIRCalculator()
    return calculator.validate_input_file(input_file)

# Package metadata
__all__ = [
    # Main classes
    'CIRCalculator',
    'AnalysisConfig',
    
    # Configuration classes
    'ConfigManager',
    'CIRConfiguration',
    'LEDConfiguration',
    'PhotoDetectorConfiguration', 
    'SystemConfiguration',
    'ExportConfiguration',
    
    # Workflow and results
    'CIRWorkflowOrchestrator',
    'AnalysisOutput',
    'AnalysisMetrics',
    'CIRResultData',
    
    # Core engines
    'DataProcessor',
    'VectorizedPathEngine',
    'LoSCalculator',
    
    # Storage and caching
    'DataStore',
    'CacheManager',
    'cached',
    
    # Visualization
    'IndependentVisualizationEngine',
    'CIRPlotGenerator',
    
    # Export
    'ExportService',
    
    # CLI and main app
    'CLIInterface',
    'CIRCalculatorApp',
    
    # Exceptions
    'ConfigurationError',
    'UserInputError',
    'DataQualityError',
    'CalculationError',
    'SystemResourceError',
    
    # Convenience functions
    'analyze_csv',
    'create_config_template',
    'validate_csv'
]