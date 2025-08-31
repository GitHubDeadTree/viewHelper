#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base Plotter Module for CIR Visualization System
Provides abstract base classes and common functionality for all plotters

This module defines the unified interface that all specialized plotters must implement,
ensuring consistency across the visualization system while providing common utilities
for data validation, theme management, and output handling.

Author: AI Assistant
Date: 2025-08-31
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Protocol, runtime_checkable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import logging
from datetime import datetime
import json

logger = logging.getLogger(__name__)

@dataclass
class PlotConfig:
    """Configuration for individual plots with enhanced options"""
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    zlabel: str = ""  # For 3D plots
    width_inches: float = 10.0
    height_inches: float = 6.0
    dpi: int = 300
    show_grid: bool = True
    show_legend: bool = True
    log_scale_x: bool = False
    log_scale_y: bool = False
    log_scale_z: bool = False
    xlim: Optional[Tuple[float, float]] = None
    ylim: Optional[Tuple[float, float]] = None
    zlim: Optional[Tuple[float, float]] = None
    subplot_label: str = ""
    colormap: str = "viridis"
    alpha: float = 0.8
    save_formats: List[str] = field(default_factory=lambda: ['png'])
    
@dataclass
class PlotData:
    """Enhanced container for plot data with validation"""
    x_data: Optional[np.ndarray] = None
    y_data: Optional[np.ndarray] = None
    z_data: Optional[np.ndarray] = None
    color_data: Optional[np.ndarray] = None
    label: str = ""
    color: Optional[str] = None
    linestyle: str = '-'
    marker: str = ''
    alpha: float = 1.0
    size: Union[float, np.ndarray] = 3.0
    
    def __post_init__(self):
        """Validate data consistency after initialization"""
        arrays = [arr for arr in [self.x_data, self.y_data, self.z_data, self.color_data] if arr is not None]
        if len(arrays) > 1:
            lengths = [len(arr) for arr in arrays]
            if not all(length == lengths[0] for length in lengths):
                logger.warning(f"Inconsistent array lengths in PlotData: {lengths}")
    
    @property
    def is_valid(self) -> bool:
        """Check if data is valid for plotting"""
        return self.x_data is not None and len(self.x_data) > 0

@dataclass
class PlotResult:
    """Container for plot generation results"""
    success: bool
    output_paths: List[Path]
    error_message: Optional[str] = None
    generation_time_ms: float = 0.0
    data_points: int = 0
    
    @property
    def primary_output(self) -> Optional[Path]:
        """Get primary output file (first PNG if available)"""
        png_files = [p for p in self.output_paths if p.suffix.lower() == '.png']
        return png_files[0] if png_files else (self.output_paths[0] if self.output_paths else None)

@runtime_checkable
class ThemeProvider(Protocol):
    """Protocol for theme providers"""
    
    def get_colors(self) -> List[str]:
        """Get theme color palette"""
        ...
    
    def get_style_params(self) -> Dict[str, Any]:
        """Get matplotlib style parameters"""
        ...
    
    def apply_to_axes(self, ax: plt.Axes) -> None:
        """Apply theme to matplotlib axes"""
        ...

@runtime_checkable  
class RenderingEngine(Protocol):
    """Protocol for rendering engines"""
    
    def create_figure(self, config: PlotConfig) -> Tuple[Any, Any]:
        """Create figure and axes objects"""
        ...
    
    def save_figure(self, fig: Any, output_path: Path, formats: List[str]) -> List[Path]:
        """Save figure in specified formats"""
        ...
    
    def cleanup(self, fig: Any) -> None:
        """Clean up figure resources"""
        ...

class BasePlotter(ABC):
    """
    Abstract base class for all specialized plotters
    
    Provides common functionality and enforces consistent interface
    across all plotter implementations.
    """
    
    def __init__(self, theme_provider: Optional[ThemeProvider] = None,
                 rendering_engine: Optional[RenderingEngine] = None):
        """
        Initialize base plotter
        
        Args:
            theme_provider: Theme provider for styling
            rendering_engine: Rendering engine for output generation
        """
        self.theme_provider = theme_provider
        self.rendering_engine = rendering_engine
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Setup logging for this plotter"""
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
    
    @abstractmethod
    def get_supported_plot_types(self) -> List[str]:
        """
        Get list of plot types this plotter can generate
        
        Returns:
            List of supported plot type identifiers
        """
        pass
    
    @abstractmethod
    def can_handle_data(self, data: Dict[str, Any]) -> bool:
        """
        Check if this plotter can handle the given data
        
        Args:
            data: Input data dictionary
            
        Returns:
            True if plotter can process this data
        """
        pass
    
    @abstractmethod
    def generate_plot(self, plot_type: str, data: Dict[str, Any], 
                     config: PlotConfig, output_path: Path) -> PlotResult:
        """
        Generate a specific plot type
        
        Args:
            plot_type: Type of plot to generate
            data: Input data for plotting
            config: Plot configuration
            output_path: Output file path (without extension)
            
        Returns:
            PlotResult containing success status and output paths
        """
        pass
    
    def validate_data(self, data: Dict[str, Any], required_fields: List[str]) -> bool:
        """
        Validate that data contains required fields
        
        Args:
            data: Data dictionary to validate
            required_fields: List of required field names
            
        Returns:
            True if all required fields are present and valid
        """
        missing_fields = []
        invalid_fields = []
        
        for field in required_fields:
            if field not in data:
                missing_fields.append(field)
            elif data[field] is None:
                invalid_fields.append(f"{field} is None")
            elif hasattr(data[field], '__len__') and len(data[field]) == 0:
                invalid_fields.append(f"{field} is empty")
        
        if missing_fields:
            self.logger.error(f"Missing required fields: {missing_fields}")
        
        if invalid_fields:
            self.logger.error(f"Invalid fields: {invalid_fields}")
        
        return len(missing_fields) == 0 and len(invalid_fields) == 0
    
    def prepare_data(self, raw_data: Dict[str, Any]) -> Dict[str, PlotData]:
        """
        Prepare and validate plotting data
        
        Args:
            raw_data: Raw input data
            
        Returns:
            Dictionary of prepared PlotData objects
        """
        prepared = {}
        
        # Convert common data formats
        for key, value in raw_data.items():
            if isinstance(value, (list, tuple)):
                prepared[key] = PlotData(x_data=np.array(value))
            elif isinstance(value, np.ndarray):
                prepared[key] = PlotData(x_data=value)
            elif isinstance(value, pd.Series):
                prepared[key] = PlotData(x_data=value.values)
            elif hasattr(value, 'values'):  # DataFrame column
                prepared[key] = PlotData(x_data=value.values)
            else:
                prepared[key] = value
        
        return prepared
    
    def create_subplot_grid(self, n_plots: int, max_cols: int = 3) -> Tuple[int, int]:
        """
        Calculate optimal subplot grid dimensions
        
        Args:
            n_plots: Number of subplots needed
            max_cols: Maximum columns per row
            
        Returns:
            Tuple of (rows, cols)
        """
        if n_plots <= 0:
            return 1, 1
        
        cols = min(n_plots, max_cols)
        rows = (n_plots + cols - 1) // cols
        return rows, cols
    
    def add_subplot_label(self, ax: plt.Axes, label: str, position: str = 'top-left') -> None:
        """
        Add subplot label (e.g., '(a)', '(b)') to axes
        
        Args:
            ax: Matplotlib axes
            label: Label text
            position: Position ('top-left', 'top-right', etc.)
        """
        position_map = {
            'top-left': (0.02, 0.98, 'left', 'top'),
            'top-right': (0.98, 0.98, 'right', 'top'),
            'bottom-left': (0.02, 0.02, 'left', 'bottom'),
            'bottom-right': (0.98, 0.02, 'right', 'bottom')
        }
        
        x, y, ha, va = position_map.get(position, position_map['top-left'])
        
        ax.text(x, y, label, transform=ax.transAxes,
               fontsize=12, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
               horizontalalignment=ha, verticalalignment=va)
    
    def add_statistics_text(self, ax: plt.Axes, data: np.ndarray, 
                          position: str = 'top-right') -> None:
        """
        Add statistics text box to plot
        
        Args:
            ax: Matplotlib axes
            data: Data array for statistics
            position: Position for text box
        """
        if len(data) == 0:
            return
        
        stats_text = f'Count: {len(data)}\n'
        stats_text += f'Mean: {np.mean(data):.3f}\n'
        stats_text += f'Std: {np.std(data):.3f}\n'
        stats_text += f'Min: {np.min(data):.3f}\n'
        stats_text += f'Max: {np.max(data):.3f}'
        
        position_map = {
            'top-right': (0.98, 0.98, 'right', 'top'),
            'top-left': (0.02, 0.98, 'left', 'top'),
            'bottom-right': (0.98, 0.02, 'right', 'bottom'),
            'bottom-left': (0.02, 0.02, 'left', 'bottom')
        }
        
        x, y, ha, va = position_map.get(position, position_map['top-right'])
        
        ax.text(x, y, stats_text, transform=ax.transAxes,
               fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8),
               horizontalalignment=ha, verticalalignment=va)
    
    def handle_large_dataset(self, data: np.ndarray, max_points: int = 10000) -> np.ndarray:
        """
        Handle large datasets through intelligent sampling
        
        Args:
            data: Input data array
            max_points: Maximum points to keep
            
        Returns:
            Sampled data array
        """
        if len(data) <= max_points:
            return data
        
        # Use systematic sampling to preserve data distribution
        step = len(data) / max_points
        indices = np.round(np.arange(0, len(data), step)).astype(int)
        indices = np.unique(indices)  # Remove duplicates
        indices = indices[indices < len(data)]  # Ensure valid indices
        
        self.logger.info(f"Sampled {len(indices)} points from {len(data)} for visualization")
        return data[indices]
    
    def get_color_palette(self, n_colors: int) -> List[str]:
        """
        Get color palette for plotting
        
        Args:
            n_colors: Number of colors needed
            
        Returns:
            List of color specifications
        """
        if self.theme_provider:
            colors = self.theme_provider.get_colors()
            if len(colors) >= n_colors:
                return colors[:n_colors]
        
        # Default color palette
        default_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                         '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
        # Extend if needed
        while len(default_colors) < n_colors:
            default_colors.extend(default_colors)
        
        return default_colors[:n_colors]

class MultiPlotter(BasePlotter):
    """
    Plotter that can generate multiple related plots in a single operation
    """
    
    def generate_multi_plot(self, plot_types: List[str], data: Dict[str, Any],
                          configs: Dict[str, PlotConfig], output_dir: Path) -> Dict[str, PlotResult]:
        """
        Generate multiple plots simultaneously
        
        Args:
            plot_types: List of plot types to generate
            data: Input data for all plots
            configs: Configuration for each plot type
            output_dir: Output directory for all plots
            
        Returns:
            Dictionary mapping plot type to PlotResult
        """
        results = {}
        
        for plot_type in plot_types:
            if plot_type in configs:
                config = configs[plot_type]
                output_path = output_dir / f"{plot_type}_plot"
                
                try:
                    result = self.generate_plot(plot_type, data, config, output_path)
                    results[plot_type] = result
                    
                    if result.success:
                        self.logger.info(f"Generated {plot_type} plot successfully")
                    else:
                        self.logger.error(f"Failed to generate {plot_type} plot: {result.error_message}")
                        
                except Exception as e:
                    self.logger.error(f"Exception generating {plot_type} plot: {e}")
                    results[plot_type] = PlotResult(
                        success=False,
                        output_paths=[],
                        error_message=str(e)
                    )
            else:
                self.logger.warning(f"No configuration provided for plot type: {plot_type}")
                results[plot_type] = PlotResult(
                    success=False,
                    output_paths=[],
                    error_message="No configuration provided"
                )
        
        return results