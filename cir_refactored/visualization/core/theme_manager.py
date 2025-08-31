#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Theme Manager Module for CIR Visualization System
Provides unified theming and styling capabilities across all plot types

This module implements a comprehensive theming system that ensures visual
consistency across all visualization components while supporting customization
and extensibility.

Author: AI Assistant
Date: 2025-08-31
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import logging
import json
import colorsys

from .base_plotter import ThemeProvider

logger = logging.getLogger(__name__)

@dataclass
class ColorPalette:
    """Color palette configuration"""
    name: str
    primary_colors: List[str]
    accent_colors: List[str] = field(default_factory=list)
    background_color: str = '#FFFFFF'
    text_color: str = '#000000'
    grid_color: str = '#E0E0E0'
    
    def __post_init__(self):
        """Validate color palette after initialization"""
        if not self.primary_colors:
            raise ValueError("Primary colors cannot be empty")
        
        # Generate accent colors if not provided
        if not self.accent_colors:
            self.accent_colors = self._generate_accent_colors()
    
    def _generate_accent_colors(self) -> List[str]:
        """Generate accent colors from primary colors"""
        accents = []
        for color in self.primary_colors:
            # Create lighter and darker variants
            try:
                # Convert hex to RGB
                color = color.lstrip('#')
                rgb = tuple(int(color[i:i+2], 16) / 255.0 for i in (0, 2, 4))
                
                # Convert to HSV for manipulation
                hsv = colorsys.rgb_to_hsv(*rgb)
                
                # Create lighter variant (increase value)
                light_hsv = (hsv[0], hsv[1] * 0.7, min(1.0, hsv[2] * 1.3))
                light_rgb = colorsys.hsv_to_rgb(*light_hsv)
                light_hex = '#{:02x}{:02x}{:02x}'.format(
                    int(light_rgb[0] * 255),
                    int(light_rgb[1] * 255),
                    int(light_rgb[2] * 255)
                )
                accents.append(light_hex)
                
            except (ValueError, IndexError):
                # Fallback for invalid colors
                accents.append('#CCCCCC')
        
        return accents
    
    def get_color(self, index: int, accent: bool = False) -> str:
        """Get color by index with cycling"""
        colors = self.accent_colors if accent else self.primary_colors
        return colors[index % len(colors)]
    
    def get_colors(self, n: int, accent: bool = False) -> List[str]:
        """Get n colors with cycling if necessary"""
        colors = self.accent_colors if accent else self.primary_colors
        result = []
        for i in range(n):
            result.append(colors[i % len(colors)])
        return result

@dataclass
class Typography:
    """Typography configuration"""
    font_family: str = 'DejaVu Sans'
    font_size_base: int = 10
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_legend: int = 10
    font_size_annotation: int = 9
    font_weight_title: str = 'bold'
    font_weight_label: str = 'normal'
    line_height: float = 1.2

@dataclass
class PlotStyle:
    """Plot styling configuration"""
    line_width: float = 1.5
    line_width_thin: float = 1.0
    line_width_thick: float = 2.0
    marker_size: float = 3.0
    marker_size_small: float = 2.0
    marker_size_large: float = 5.0
    alpha_default: float = 0.8
    alpha_highlight: float = 1.0
    alpha_background: float = 0.3
    grid_alpha: float = 0.3
    grid_linewidth: float = 0.5
    
    # 3D specific settings
    elevation_3d: float = 30.0
    azimuth_3d: float = 45.0
    
    # Subplot spacing
    subplot_wspace: float = 0.3
    subplot_hspace: float = 0.3

@dataclass
class Theme:
    """Complete theme configuration"""
    name: str
    description: str
    color_palette: ColorPalette
    typography: Typography
    plot_style: PlotStyle
    dpi: int = 300
    figure_facecolor: str = '#FFFFFF'
    savefig_facecolor: str = '#FFFFFF'
    
    def to_matplotlib_params(self) -> Dict[str, Any]:
        """Convert theme to matplotlib rcParams"""
        return {
            'font.family': [self.typography.font_family],
            'font.size': self.typography.font_size_base,
            'axes.titlesize': self.typography.font_size_title,
            'axes.labelsize': self.typography.font_size_label,
            'legend.fontsize': self.typography.font_size_legend,
            'xtick.labelsize': self.typography.font_size_base,
            'ytick.labelsize': self.typography.font_size_base,
            'axes.titleweight': self.typography.font_weight_title,
            'axes.labelweight': self.typography.font_weight_label,
            'figure.facecolor': self.figure_facecolor,
            'savefig.facecolor': self.savefig_facecolor,
            'figure.dpi': self.dpi,
            'savefig.dpi': self.dpi,
            'axes.facecolor': self.color_palette.background_color,
            'axes.edgecolor': self.color_palette.text_color,
            'axes.labelcolor': self.color_palette.text_color,
            'text.color': self.color_palette.text_color,
            'xtick.color': self.color_palette.text_color,
            'ytick.color': self.color_palette.text_color,
            'grid.color': self.color_palette.grid_color,
            'grid.alpha': self.plot_style.grid_alpha,
            'grid.linewidth': self.plot_style.grid_linewidth,
            'lines.linewidth': self.plot_style.line_width,
            'lines.markersize': self.plot_style.marker_size,
            'axes.prop_cycle': plt.cycler('color', self.color_palette.primary_colors)
        }
    
    def apply_to_matplotlib(self) -> None:
        """Apply theme to matplotlib globally"""
        plt.rcParams.update(self.to_matplotlib_params())

class ThemeManager(ThemeProvider):
    """
    Manager for visualization themes with support for multiple built-in
    themes and custom theme loading
    """
    
    def __init__(self):
        self._themes: Dict[str, Theme] = {}
        self._current_theme: Optional[Theme] = None
        self._create_builtin_themes()
        
        # Set default theme
        self.set_theme('professional')
    
    def _create_builtin_themes(self) -> None:
        """Create built-in theme definitions"""
        
        # Professional theme (default)
        professional_palette = ColorPalette(
            name="professional",
            primary_colors=[
                '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                '#bcbd22', '#17becf'
            ],
            background_color='#FFFFFF',
            text_color='#2E3440',
            grid_color='#E5E9F0'
        )
        
        professional_typography = Typography(
            font_family='DejaVu Sans',
            font_size_base=10,
            font_size_title=14,
            font_size_label=12
        )
        
        professional_style = PlotStyle(
            line_width=1.8,
            marker_size=4.0,
            alpha_default=0.85,
            grid_alpha=0.4
        )
        
        self._themes['professional'] = Theme(
            name='professional',
            description='Clean, professional theme suitable for publications',
            color_palette=professional_palette,
            typography=professional_typography,
            plot_style=professional_style,
            dpi=300
        )
        
        # Scientific theme
        scientific_palette = ColorPalette(
            name="scientific",
            primary_colors=[
                '#0173B2', '#DE8F05', '#029E73', '#CC78BC',
                '#CA9161', '#FBAFE4', '#949494', '#ECE133',
                '#56B4E9', '#F0E442'
            ],
            background_color='#FEFEFE',
            text_color='#1C1C1C',
            grid_color='#D3D3D3'
        )
        
        scientific_typography = Typography(
            font_family='Times New Roman',
            font_size_base=11,
            font_size_title=16,
            font_size_label=13
        )
        
        scientific_style = PlotStyle(
            line_width=2.0,
            marker_size=5.0,
            alpha_default=0.9,
            grid_alpha=0.5
        )
        
        self._themes['scientific'] = Theme(
            name='scientific',
            description='Scientific publication theme with high contrast',
            color_palette=scientific_palette,
            typography=scientific_typography,
            plot_style=scientific_style,
            dpi=600
        )
        
        # Dark theme
        dark_palette = ColorPalette(
            name="dark",
            primary_colors=[
                '#8FBCBB', '#EBCB8B', '#A3BE8C', '#BF616A',
                '#B48EAD', '#D08770', '#5E81AC', '#81A1C1',
                '#88C0D0', '#ECEFF4'
            ],
            background_color='#2E3440',
            text_color='#ECEFF4',
            grid_color='#4C566A'
        )
        
        dark_typography = Typography(
            font_family='DejaVu Sans',
            font_size_base=10,
            font_size_title=14,
            font_size_label=12
        )
        
        dark_style = PlotStyle(
            line_width=1.8,
            marker_size=4.0,
            alpha_default=0.9,
            grid_alpha=0.6
        )
        
        self._themes['dark'] = Theme(
            name='dark',
            description='Dark theme for presentations and digital displays',
            color_palette=dark_palette,
            typography=dark_typography,
            plot_style=dark_style,
            dpi=300,
            figure_facecolor='#2E3440',
            savefig_facecolor='#2E3440'
        )
        
        # Colorblind-friendly theme
        colorblind_palette = ColorPalette(
            name="colorblind",
            primary_colors=[
                '#1170aa', '#fc7d0b', '#a3acb9', '#57606c',
                '#5fa2ce', '#c85200', '#7b848f', '#a3cce9',
                '#ffbc79', '#c8d0d9'
            ],
            background_color='#FFFFFF',
            text_color='#2E3440',
            grid_color='#E5E9F0'
        )
        
        colorblind_typography = Typography(
            font_family='DejaVu Sans',
            font_size_base=11,
            font_size_title=15,
            font_size_label=13
        )
        
        colorblind_style = PlotStyle(
            line_width=2.5,
            marker_size=6.0,
            alpha_default=0.9,
            grid_alpha=0.4
        )
        
        self._themes['colorblind'] = Theme(
            name='colorblind',
            description='Colorblind-friendly theme with distinct patterns',
            color_palette=colorblind_palette,
            typography=colorblind_typography,
            plot_style=colorblind_style,
            dpi=300
        )
    
    def get_theme(self, name: str) -> Optional[Theme]:
        """Get theme by name"""
        return self._themes.get(name)
    
    def get_available_themes(self) -> Dict[str, str]:
        """Get available themes with descriptions"""
        return {name: theme.description for name, theme in self._themes.items()}
    
    def set_theme(self, name: str) -> bool:
        """
        Set current theme
        
        Args:
            name: Theme name
            
        Returns:
            True if theme was set successfully
        """
        if name not in self._themes:
            logger.error(f"Theme '{name}' not found")
            return False
        
        self._current_theme = self._themes[name]
        self._current_theme.apply_to_matplotlib()
        logger.info(f"Applied theme: {name}")
        return True
    
    def get_current_theme(self) -> Optional[Theme]:
        """Get currently active theme"""
        return self._current_theme
    
    def register_theme(self, theme: Theme) -> None:
        """Register a custom theme"""
        self._themes[theme.name] = theme
        logger.info(f"Registered custom theme: {theme.name}")
    
    def load_theme_from_file(self, file_path: Path) -> bool:
        """
        Load theme from JSON file
        
        Args:
            file_path: Path to theme JSON file
            
        Returns:
            True if loaded successfully
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                theme_data = json.load(f)
            
            # Convert data to theme objects
            palette = ColorPalette(**theme_data['color_palette'])
            typography = Typography(**theme_data['typography'])
            plot_style = PlotStyle(**theme_data['plot_style'])
            
            theme = Theme(
                name=theme_data['name'],
                description=theme_data['description'],
                color_palette=palette,
                typography=typography,
                plot_style=plot_style,
                dpi=theme_data.get('dpi', 300),
                figure_facecolor=theme_data.get('figure_facecolor', '#FFFFFF'),
                savefig_facecolor=theme_data.get('savefig_facecolor', '#FFFFFF')
            )
            
            self.register_theme(theme)
            logger.info(f"Loaded theme from file: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load theme from {file_path}: {e}")
            return False
    
    def save_theme_to_file(self, theme_name: str, file_path: Path) -> bool:
        """
        Save theme to JSON file
        
        Args:
            theme_name: Name of theme to save
            file_path: Output file path
            
        Returns:
            True if saved successfully
        """
        if theme_name not in self._themes:
            logger.error(f"Theme '{theme_name}' not found")
            return False
        
        theme = self._themes[theme_name]
        
        try:
            theme_data = {
                'name': theme.name,
                'description': theme.description,
                'dpi': theme.dpi,
                'figure_facecolor': theme.figure_facecolor,
                'savefig_facecolor': theme.savefig_facecolor,
                'color_palette': {
                    'name': theme.color_palette.name,
                    'primary_colors': theme.color_palette.primary_colors,
                    'accent_colors': theme.color_palette.accent_colors,
                    'background_color': theme.color_palette.background_color,
                    'text_color': theme.color_palette.text_color,
                    'grid_color': theme.color_palette.grid_color
                },
                'typography': {
                    'font_family': theme.typography.font_family,
                    'font_size_base': theme.typography.font_size_base,
                    'font_size_title': theme.typography.font_size_title,
                    'font_size_label': theme.typography.font_size_label,
                    'font_size_legend': theme.typography.font_size_legend,
                    'font_size_annotation': theme.typography.font_size_annotation,
                    'font_weight_title': theme.typography.font_weight_title,
                    'font_weight_label': theme.typography.font_weight_label,
                    'line_height': theme.typography.line_height
                },
                'plot_style': {
                    'line_width': theme.plot_style.line_width,
                    'line_width_thin': theme.plot_style.line_width_thin,
                    'line_width_thick': theme.plot_style.line_width_thick,
                    'marker_size': theme.plot_style.marker_size,
                    'marker_size_small': theme.plot_style.marker_size_small,
                    'marker_size_large': theme.plot_style.marker_size_large,
                    'alpha_default': theme.plot_style.alpha_default,
                    'alpha_highlight': theme.plot_style.alpha_highlight,
                    'alpha_background': theme.plot_style.alpha_background,
                    'grid_alpha': theme.plot_style.grid_alpha,
                    'grid_linewidth': theme.plot_style.grid_linewidth,
                    'elevation_3d': theme.plot_style.elevation_3d,
                    'azimuth_3d': theme.plot_style.azimuth_3d,
                    'subplot_wspace': theme.plot_style.subplot_wspace,
                    'subplot_hspace': theme.plot_style.subplot_hspace
                }
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(theme_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved theme '{theme_name}' to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save theme to {file_path}: {e}")
            return False
    
    # ThemeProvider protocol implementation
    def get_colors(self) -> List[str]:
        """Get current theme color palette"""
        if self._current_theme:
            return self._current_theme.color_palette.primary_colors
        return ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # fallback
    
    def get_style_params(self) -> Dict[str, Any]:
        """Get current theme matplotlib parameters"""
        if self._current_theme:
            return self._current_theme.to_matplotlib_params()
        return {}
    
    def apply_to_axes(self, ax: plt.Axes) -> None:
        """Apply current theme styling to axes"""
        if not self._current_theme:
            return
        
        theme = self._current_theme
        
        # Apply colors
        ax.set_facecolor(theme.color_palette.background_color)
        
        # Apply grid styling
        ax.grid(True, 
                color=theme.color_palette.grid_color, 
                alpha=theme.plot_style.grid_alpha,
                linewidth=theme.plot_style.grid_linewidth)
        
        # Apply text colors
        ax.tick_params(colors=theme.color_palette.text_color)
        ax.xaxis.label.set_color(theme.color_palette.text_color)
        ax.yaxis.label.set_color(theme.color_palette.text_color)
        ax.title.set_color(theme.color_palette.text_color)
        
        # Apply spines
        for spine in ax.spines.values():
            spine.set_edgecolor(theme.color_palette.text_color)

# Global theme manager instance
_global_theme_manager: Optional[ThemeManager] = None

def get_theme_manager() -> ThemeManager:
    """Get global theme manager instance"""
    global _global_theme_manager
    
    if _global_theme_manager is None:
        _global_theme_manager = ThemeManager()
    
    return _global_theme_manager

def set_global_theme(theme_name: str) -> bool:
    """Set global theme by name"""
    return get_theme_manager().set_theme(theme_name)