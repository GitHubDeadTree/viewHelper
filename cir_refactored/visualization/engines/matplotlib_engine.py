#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rendering Engines for CIR Visualization System
Provides multiple rendering backends for different output requirements

This module implements various rendering engines to support different
visualization needs, from static matplotlib plots to interactive
web-based visualizations.

Author: AI Assistant
Date: 2025-08-31
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend by default
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
import time
import io
import base64
from contextlib import contextmanager

from ..core.base_plotter import RenderingEngine, PlotConfig

logger = logging.getLogger(__name__)

@dataclass
class RenderingOptions:
    """Options for rendering configuration"""
    backend: str = 'Agg'
    interactive: bool = False
    optimize_memory: bool = True
    high_quality: bool = True
    transparent_background: bool = False
    vector_output: bool = False
    compression_level: int = 6  # For PNG
    # Performance optimization options
    enable_path_simplification: bool = True
    chunk_size: int = 10000
    max_memory_mb: float = 1000.0
    fast_mode: bool = False  # Trade quality for speed when needed

class MatplotlibEngine(RenderingEngine):
    """
    Matplotlib-based rendering engine for static plots
    
    Provides high-quality static plot generation with extensive
    customization options and format support.
    """
    
    def __init__(self, options: Optional[RenderingOptions] = None):
        """
        Initialize matplotlib rendering engine
        
        Args:
            options: Rendering configuration options
        """
        self.options = options or RenderingOptions()
        self._setup_backend()
        self._figure_cache = {}
        
    def _setup_backend(self) -> None:
        """Setup matplotlib backend and configuration"""
        matplotlib.use(self.options.backend)

        # Configure for high quality output
        if self.options.high_quality:
            plt.rcParams['figure.dpi'] = 300
            plt.rcParams['savefig.dpi'] = 300
            plt.rcParams['savefig.bbox'] = 'tight'
            plt.rcParams['savefig.pad_inches'] = 0.1

        # Memory and performance optimization
        if self.options.optimize_memory:
            plt.rcParams['agg.path.chunksize'] = self.options.chunk_size
            plt.rcParams['path.simplify'] = self.options.enable_path_simplification
            plt.rcParams['path.simplify_threshold'] = 0.1

        # Fast mode optimizations (when enabled)
        if self.options.fast_mode:
            plt.rcParams['figure.dpi'] = 150  # Reduce DPI for speed
            plt.rcParams['savefig.dpi'] = 150
            plt.rcParams['path.simplify'] = True
            plt.rcParams['path.simplify_threshold'] = 0.2  # More aggressive simplification
            plt.rcParams['agg.path.chunksize'] = self.options.chunk_size // 2

        # Consistent style settings to preserve visual appearance
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        plt.rcParams['grid.color'] = '#E0E0E0'
        plt.rcParams['axes.edgecolor'] = 'black'
        plt.rcParams['axes.linewidth'] = 0.8

        # Disable LaTeX rendering to avoid parsing errors
        plt.rcParams['text.usetex'] = False
        plt.rcParams['mathtext.default'] = 'regular'
        plt.rcParams['axes.formatter.use_mathtext'] = False
        plt.rcParams['legend.numpoints'] = 1
        plt.rcParams['legend.scatterpoints'] = 1
        # Disable scientific notation formatting that might trigger LaTeX
        plt.rcParams['axes.formatter.limits'] = (-7, 7)
        plt.rcParams['axes.formatter.useoffset'] = False

        logger.info(f"Initialized matplotlib engine with backend: {self.options.backend}")
        if self.options.fast_mode:
            logger.info("Fast mode enabled: reduced quality for improved performance")
    
    def create_figure(self, config: PlotConfig) -> Tuple[plt.Figure, plt.Axes]:
        """
        Create matplotlib figure and axes
        
        Args:
            config: Plot configuration
            
        Returns:
            Tuple of (figure, axes)
        """
        # Set DPI from config
        dpi = config.dpi if hasattr(config, 'dpi') else 300
        
        # Create figure
        fig = plt.figure(
            figsize=(config.width_inches, config.height_inches),
            dpi=dpi,
            facecolor='white' if not self.options.transparent_background else 'none'
        )
        
        # Create axes
        ax = fig.add_subplot(111)
        
        # Apply configuration
        if config.title:
            ax.set_title(config.title)
        if config.xlabel:
            ax.set_xlabel(config.xlabel)
        if config.ylabel:
            ax.set_ylabel(config.ylabel)
        
        # Set scales
        if config.log_scale_x:
            ax.set_xscale('log')
        if config.log_scale_y:
            ax.set_yscale('log')
        
        # Set limits
        if config.xlim:
            ax.set_xlim(config.xlim)
        if config.ylim:
            ax.set_ylim(config.ylim)
        
        # Grid
        if config.show_grid:
            ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def create_3d_figure(self, config: PlotConfig) -> Tuple[plt.Figure, Axes3D]:
        """
        Create matplotlib 3D figure and axes
        
        Args:
            config: Plot configuration
            
        Returns:
            Tuple of (figure, 3d_axes)
        """
        dpi = config.dpi if hasattr(config, 'dpi') else 300
        
        fig = plt.figure(
            figsize=(config.width_inches, config.height_inches),
            dpi=dpi,
            facecolor='white' if not self.options.transparent_background else 'none'
        )
        
        ax = fig.add_subplot(111, projection='3d')
        
        # Apply configuration
        if config.title:
            ax.set_title(config.title)
        if config.xlabel:
            ax.set_xlabel(config.xlabel)
        if config.ylabel:
            ax.set_ylabel(config.ylabel)
        if hasattr(config, 'zlabel') and config.zlabel:
            ax.set_zlabel(config.zlabel)
        
        # Set limits
        if config.xlim:
            ax.set_xlim3d(config.xlim)
        if config.ylim:
            ax.set_ylim3d(config.ylim)
        if hasattr(config, 'zlim') and config.zlim:
            ax.set_zlim3d(config.zlim)
        
        # Set view angle
        ax.view_init(elev=30, azim=45)
        
        return fig, ax
    
    def create_subplots(self, config: PlotConfig, nrows: int, ncols: int) -> Tuple[plt.Figure, np.ndarray]:
        """
        Create matplotlib subplots
        
        Args:
            config: Plot configuration
            nrows: Number of rows
            ncols: Number of columns
            
        Returns:
            Tuple of (figure, axes_array)
        """
        dpi = config.dpi if hasattr(config, 'dpi') else 300
        
        fig, axes = plt.subplots(
            nrows=nrows, 
            ncols=ncols,
            figsize=(config.width_inches, config.height_inches),
            dpi=dpi,
            facecolor='white' if not self.options.transparent_background else 'none'
        )
        
        # Ensure axes is always an array
        if nrows == 1 and ncols == 1:
            axes = np.array([axes])
        elif nrows == 1 or ncols == 1:
            axes = np.atleast_1d(axes)
        
        # Apply global configuration
        if config.title:
            fig.suptitle(config.title)
        
        plt.tight_layout()
        
        return fig, axes
    
    def save_figure(self, fig: plt.Figure, output_path: Path, 
                   formats: List[str]) -> List[Path]:
        """
        Save figure in specified formats
        
        Args:
            fig: Figure to save
            output_path: Base output path (without extension)
            formats: List of formats ('png', 'pdf', 'svg', 'eps')
            
        Returns:
            List of saved file paths
        """
        saved_paths = []
        
        for fmt in formats:
            file_path = output_path.with_suffix(f'.{fmt}')
            
            try:
                save_kwargs = {
                    'format': fmt,
                    'bbox_inches': 'tight',
                    'pad_inches': 0.1,
                    'facecolor': fig.get_facecolor(),
                    'edgecolor': 'none'
                }
                
                # Format-specific options
                if fmt.lower() == 'png':
                    save_kwargs['pil_kwargs'] = {
                        'optimize': True,
                        'compress_level': self.options.compression_level
                    }
                    if self.options.transparent_background:
                        save_kwargs['transparent'] = True
                
                elif fmt.lower() in ['pdf', 'eps']:
                    if self.options.vector_output:
                        save_kwargs['rasterized'] = False
                
                elif fmt.lower() == 'svg':
                    save_kwargs['transparent'] = self.options.transparent_background
                
                # Ensure output directory exists
                file_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Save figure
                fig.savefig(file_path, **save_kwargs)
                saved_paths.append(file_path)
                
                logger.debug(f"Saved plot: {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to save plot in {fmt} format: {e}")
        
        return saved_paths
    
    def figure_to_base64(self, fig: plt.Figure, format: str = 'png') -> str:
        """
        Convert figure to base64 string for web display
        
        Args:
            fig: Figure to convert
            format: Output format
            
        Returns:
            Base64 encoded string
        """
        buffer = io.BytesIO()
        
        try:
            fig.savefig(buffer, format=format, bbox_inches='tight', 
                       facecolor=fig.get_facecolor(), edgecolor='none')
            buffer.seek(0)
            
            image_data = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/{format};base64,{image_data}"
            
        except Exception as e:
            logger.error(f"Failed to convert figure to base64: {e}")
            return ""
        
        finally:
            buffer.close()
    
    def cleanup(self, fig: plt.Figure) -> None:
        """
        Clean up figure resources
        
        Args:
            fig: Figure to clean up
        """
        try:
            plt.close(fig)
        except Exception as e:
            logger.warning(f"Error during figure cleanup: {e}")
    
    @contextmanager
    def figure_context(self, config: PlotConfig):
        """
        Context manager for automatic figure cleanup
        
        Args:
            config: Plot configuration
            
        Yields:
            Tuple of (figure, axes)
        """
        fig, ax = self.create_figure(config)
        try:
            yield fig, ax
        finally:
            self.cleanup(fig)

class InteractiveEngine(RenderingEngine):
    """
    Interactive rendering engine using plotly (future implementation)
    
    This engine would provide interactive plots with zoom, pan,
    hover information, and other interactive features.
    """
    
    def __init__(self, options: Optional[RenderingOptions] = None):
        """Initialize interactive engine"""
        self.options = options or RenderingOptions()
        logger.info("Interactive engine initialized (placeholder)")
    
    def create_figure(self, config: PlotConfig) -> Tuple[Any, Any]:
        """Create interactive figure"""
        # Placeholder implementation
        # In full implementation, would use plotly.graph_objects
        raise NotImplementedError("Interactive engine not yet implemented")
    
    def save_figure(self, fig: Any, output_path: Path, formats: List[str]) -> List[Path]:
        """Save interactive figure"""
        raise NotImplementedError("Interactive engine not yet implemented")
    
    def cleanup(self, fig: Any) -> None:
        """Clean up interactive figure"""
        pass

class EngineFactory:
    """Factory for creating rendering engines"""
    
    _engines = {
        'matplotlib': MatplotlibEngine,
        'interactive': InteractiveEngine
    }
    
    @classmethod
    def create_engine(cls, engine_type: str, 
                     options: Optional[RenderingOptions] = None) -> RenderingEngine:
        """
        Create rendering engine
        
        Args:
            engine_type: Type of engine ('matplotlib', 'interactive')
            options: Engine configuration options
            
        Returns:
            Rendering engine instance
        """
        if engine_type not in cls._engines:
            raise ValueError(f"Unknown engine type: {engine_type}")
        
        engine_class = cls._engines[engine_type]
        return engine_class(options)
    
    @classmethod
    def get_available_engines(cls) -> List[str]:
        """Get list of available engine types"""
        return list(cls._engines.keys())
    
    @classmethod
    def register_engine(cls, name: str, engine_class: type) -> None:
        """Register a custom engine type"""
        cls._engines[name] = engine_class
        logger.info(f"Registered custom engine: {name}")

# Performance monitoring utilities
class RenderingProfiler:
    """Profiler for rendering performance analysis"""
    
    def __init__(self):
        self.profiles = []
    
    @contextmanager
    def profile_render(self, operation_name: str):
        """Profile a rendering operation"""
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            yield
        finally:
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            profile = {
                'operation': operation_name,
                'duration_ms': (end_time - start_time) * 1000,
                'memory_delta_mb': end_memory - start_memory,
                'timestamp': start_time
            }
            
            self.profiles.append(profile)
            logger.debug(f"Render profile - {operation_name}: "
                        f"{profile['duration_ms']:.2f}ms, "
                        f"{profile['memory_delta_mb']:.2f}MB")
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def get_summary(self) -> Dict[str, Any]:
        """Get profiling summary"""
        if not self.profiles:
            return {"message": "No profiles recorded"}
        
        durations = [p['duration_ms'] for p in self.profiles]
        memory_deltas = [p['memory_delta_mb'] for p in self.profiles]
        
        return {
            'total_operations': len(self.profiles),
            'total_time_ms': sum(durations),
            'avg_time_ms': np.mean(durations),
            'max_time_ms': max(durations),
            'total_memory_mb': sum(memory_deltas),
            'avg_memory_mb': np.mean(memory_deltas),
            'max_memory_mb': max(memory_deltas)
        }

# Global rendering profiler
_global_profiler: Optional[RenderingProfiler] = None

def get_rendering_profiler() -> RenderingProfiler:
    """Get global rendering profiler"""
    global _global_profiler
    
    if _global_profiler is None:
        _global_profiler = RenderingProfiler()
    
    return _global_profiler