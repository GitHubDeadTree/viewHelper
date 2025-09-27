#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR Visualization System - Modular visualization framework for CIR analysis

This package provides a comprehensive, modular visualization system for
Channel Impulse Response (CIR) analysis with the following features:

- Modular architecture with specialized plotters
- Unified theming and styling system  
- Multiple rendering engines (matplotlib, future: plotly)
- Advanced relationship visualization (angle-power analysis)
- Performance optimization for large datasets
- Extensible plugin system

Main Components:
- Core: Base classes, factory pattern, theme management
- Plotters: Specialized visualization modules (CIR, relationships, etc.)
- Engines: Rendering backends (matplotlib, interactive)
- Utils: Data validation, sampling, optimization

Author: AI Assistant
Date: 2025-08-31
"""

# Core components
from .core import (
    BasePlotter, PlotConfig, PlotResult, PlotData,
    PlotFactory, PlotRequest, get_plot_factory,
    ThemeManager, get_theme_manager, set_global_theme
)

# Specialized plotters
from .plotters import CIRPlotter, RelationshipPlotter

# Rendering engines
from .engines import MatplotlibEngine, EngineFactory, RenderingOptions

# Utilities
from .utils import (
    DataValidator, DataSampler, PerformanceOptimizer,
    get_data_validator, get_data_sampler
)

# Legacy compatibility - import original plot generator
try:
    from .plot_generator import IndependentVisualizationEngine
    _legacy_available = True
except ImportError:
    _legacy_available = False

# Import optimized visualization factory
try:
    from .optimized_factory import (
        OptimizedVisualizationFactory,
        OptimizedVisualizationConfig,
        create_optimized_visualization_factory
    )
    _optimized_available = True
except ImportError:
    _optimized_available = False

__version__ = "2.0.0"
__author__ = "AI Assistant"

__all__ = [
    # Core components
    'BasePlotter', 'PlotConfig', 'PlotResult', 'PlotData',
    'PlotFactory', 'PlotRequest', 'get_plot_factory',
    'ThemeManager', 'get_theme_manager', 'set_global_theme',

    # Specialized plotters
    'CIRPlotter', 'RelationshipPlotter',

    # Rendering engines
    'MatplotlibEngine', 'EngineFactory', 'RenderingOptions',

    # Utilities
    'DataValidator', 'DataSampler', 'PerformanceOptimizer',
    'get_data_validator', 'get_data_sampler',

    # High-level interface
    'create_visualization_suite', 'quick_plot',

    # Optimized interface
    'create_optimized_visualization_suite'
]

# High-level convenience functions
def create_visualization_suite(theme_name: str = 'professional'):
    """
    Create a complete visualization suite with default configuration
    
    Args:
        theme_name: Theme to use ('professional', 'scientific', 'dark', 'colorblind')
        
    Returns:
        Configured PlotFactory instance
    """
    # Set global theme
    set_global_theme(theme_name)
    
    # Get factory with theme
    theme_manager = get_theme_manager()
    engine = MatplotlibEngine()
    
    factory = get_plot_factory(theme_manager, engine)
    
    return factory

def quick_plot(plot_type: str, data: dict, output_path: str = None, **config_kwargs):
    """
    Quick plotting function for common use cases
    
    Args:
        plot_type: Type of plot ('angle_power_3d', 'impulse_response_combined', etc.)
        data: Data dictionary
        output_path: Output file path (optional)
        **config_kwargs: Additional plot configuration options
        
    Returns:
        PlotResult
    """
    from pathlib import Path
    import tempfile
    
    # Create factory
    factory = create_visualization_suite()
    
    # Create config
    config = PlotConfig(**config_kwargs)
    
    # Determine output path
    if output_path is None:
        output_path = Path(tempfile.gettempdir()) / f"cir_plot_{plot_type}"
    else:
        output_path = Path(output_path)
    
    # Create request
    request = PlotRequest(
        plot_type=plot_type,
        data=data,
        config=config,
        output_path=output_path
    )
    
    # Generate plot
    return factory.create_plot(request)

def create_optimized_visualization_suite(enable_parallel: bool = True,
                                       enable_sampling: bool = True,
                                       fast_mode: bool = False):
    """
    Create an optimized visualization suite with performance enhancements

    Args:
        enable_parallel: Enable parallel plot generation for multiple plots
        enable_sampling: Enable intelligent data sampling for large datasets
        fast_mode: Trade some quality for speed (reduces DPI, increases simplification)

    Returns:
        OptimizedVisualizationFactory instance
    """
    if not _optimized_available:
        logger.warning("Optimized visualization not available, falling back to standard suite")
        return create_visualization_suite()

    return create_optimized_visualization_factory(
        enable_parallel=enable_parallel,
        enable_sampling=enable_sampling,
        fast_mode=fast_mode
    )

# Legacy compatibility function
def get_legacy_engine():
    """Get legacy visualization engine if available"""
    if _legacy_available:
        return IndependentVisualizationEngine()
    else:
        raise ImportError("Legacy visualization engine not available")