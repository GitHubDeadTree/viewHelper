#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot Generator Module for CIR Calculator
Provides independent visualization generation from persistent data

This module implements data-driven visualization generation that reads from
persistent storage, enabling complete decoupling of data processing and
visualization. Supports multiple plot types, themes, and export formats.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import logging
from datetime import datetime
import json

# Set matplotlib backend for compatibility
import matplotlib
matplotlib.use('Agg')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

logger = logging.getLogger(__name__)

@dataclass
class PlotTheme:
    """Plot theme configuration"""
    name: str
    background_color: str = 'white'
    grid_color: str = '#E0E0E0'
    grid_alpha: float = 0.3
    line_colors: List[str] = field(default_factory=lambda: ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    marker_size: int = 3
    line_width: float = 1.5
    font_size: int = 10
    title_size: int = 14
    label_size: int = 12
    legend_size: int = 10
    dpi: int = 300
    
    def apply_to_axes(self, ax):
        """Apply theme to matplotlib axes"""
        ax.set_facecolor(self.background_color)
        ax.grid(True, color=self.grid_color, alpha=self.grid_alpha)
        ax.tick_params(labelsize=self.font_size)

@dataclass
class PlotConfig:
    """Configuration for individual plots"""
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    width_inches: float = 10.0
    height_inches: float = 6.0
    show_grid: bool = True
    show_legend: bool = True
    log_scale_x: bool = False
    log_scale_y: bool = False
    xlim: Optional[Tuple[float, float]] = None
    ylim: Optional[Tuple[float, float]] = None
    subplot_label: str = ""
    
@dataclass
class PlotData:
    """Container for plot data"""
    x_data: np.ndarray
    y_data: np.ndarray
    label: str = ""
    color: Optional[str] = None
    linestyle: str = '-'
    marker: str = ''
    alpha: float = 1.0

class PlotGenerator:
    """Base class for plot generators"""
    
    def __init__(self, theme: Optional[PlotTheme] = None):
        """
        Initialize plot generator
        
        Args:
            theme: Plot theme configuration
        """
        self.theme = theme or PlotTheme("default")
        self._setup_matplotlib()
    
    def _setup_matplotlib(self):
        """Configure matplotlib with theme settings"""
        plt.rcParams.update({
            'font.size': self.theme.font_size,
            'axes.titlesize': self.theme.title_size,
            'axes.labelsize': self.theme.label_size,
            'legend.fontsize': self.theme.legend_size,
            'figure.dpi': self.theme.dpi,
            'savefig.dpi': self.theme.dpi,
            'figure.facecolor': self.theme.background_color,
            'axes.facecolor': self.theme.background_color
        })
    
    def create_figure(self, config: PlotConfig) -> Tuple[plt.Figure, plt.Axes]:
        """Create figure and axes with theme applied"""
        fig, ax = plt.subplots(figsize=(config.width_inches, config.height_inches))
        
        # Apply theme
        self.theme.apply_to_axes(ax)
        
        # Configure axes
        if config.title:
            ax.set_title(config.title)
        if config.xlabel:
            ax.set_xlabel(config.xlabel)
        if config.ylabel:
            ax.set_ylabel(config.ylabel)
        
        if config.log_scale_x:
            ax.set_xscale('log')
        if config.log_scale_y:
            ax.set_yscale('log')
        
        if config.xlim:
            ax.set_xlim(config.xlim)
        if config.ylim:
            ax.set_ylim(config.ylim)
        
        # Add subplot label if specified
        if config.subplot_label:
            ax.text(0.02, 0.98, config.subplot_label, transform=ax.transAxes,
                   fontsize=self.theme.title_size, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                   verticalalignment='top')
        
        return fig, ax
    
    def save_plot(self, fig: plt.Figure, output_path: Path, 
                 formats: List[str] = ['png']) -> List[Path]:
        """
        Save plot in multiple formats
        
        Args:
            fig: Figure to save
            output_path: Base output path (without extension)
            formats: List of formats to save ('png', 'pdf', 'svg', 'eps')
            
        Returns:
            List of saved file paths
        """
        saved_paths = []
        
        for fmt in formats:
            file_path = output_path.with_suffix(f'.{fmt}')
            
            try:
                fig.savefig(file_path, format=fmt, bbox_inches='tight', 
                          facecolor=self.theme.background_color, 
                          edgecolor='none')
                saved_paths.append(file_path)
                logger.debug(f"Saved plot: {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to save plot in {fmt} format: {e}")
        
        plt.close(fig)  # Clean up memory
        return saved_paths

class CIRPlotGenerator(PlotGenerator):
    """Specialized plot generator for CIR analysis"""
    
    def plot_impulse_response(self, time_axis: np.ndarray, cir_data: np.ndarray,
                            output_path: Path, linear_and_log: bool = True) -> List[Path]:
        """
        Generate CIR impulse response plots
        
        Args:
            time_axis: Time axis in seconds
            cir_data: CIR discrete values
            output_path: Output file path
            linear_and_log: Create both linear and log scale plots
            
        Returns:
            List of saved plot paths
        """
        saved_paths = []
        
        # Convert to numpy arrays for consistent processing
        time_ns = np.asarray(time_axis) * 1e9
        cir_array = np.asarray(cir_data)
        
        if linear_and_log:
            # Create subplot with linear and log scales
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            
            # Linear scale plot
            ax1.plot(time_ns, cir_array, color=self.theme.line_colors[0], 
                    linewidth=self.theme.line_width, alpha=0.8)
            ax1.set_xlabel('Time Delay (ns)')
            ax1.set_ylabel('Received Power (W)')
            ax1.set_title('CIR - Linear Scale')
            ax1.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
            ax1.text(0.02, 0.98, '(a)', transform=ax1.transAxes, 
                    fontsize=self.theme.title_size, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                    verticalalignment='top')
            
            # Log scale plot
            nonzero_mask = cir_array > 0
            if np.any(nonzero_mask):
                ax2.semilogy(time_ns[nonzero_mask], cir_array[nonzero_mask],
                            color=self.theme.line_colors[1], marker='.',
                            linewidth=self.theme.line_width, 
                            markersize=self.theme.marker_size, alpha=0.8)
            ax2.set_xlabel('Time Delay (ns)')
            ax2.set_ylabel('Received Power (W) [Log Scale]')
            ax2.set_title('CIR - Log Scale')
            ax2.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
            ax2.text(0.02, 0.98, '(b)', transform=ax2.transAxes,
                    fontsize=self.theme.title_size, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                    verticalalignment='top')
            
            plt.tight_layout()
            
        else:
            # Single linear scale plot
            config = PlotConfig(
                title="Channel Impulse Response (CIR)",
                xlabel="Time Delay (ns)",
                ylabel="Received Power (W)"
            )
            fig, ax = self.create_figure(config)
            ax.plot(time_ns, cir_array, color=self.theme.line_colors[0],
                   linewidth=self.theme.line_width, alpha=0.8)
        
        saved_paths.extend(self.save_plot(fig, output_path, ['png', 'pdf']))
        return saved_paths
    
    def plot_path_length_distribution(self, path_lengths: np.ndarray, 
                                    output_path: Path, bins: int = 50) -> List[Path]:
        """Generate path length distribution plot"""
        config = PlotConfig(
            title="Distribution of Path Lengths",
            xlabel="Path Length (m)",
            ylabel="Number of Paths"
        )
        
        fig, ax = self.create_figure(config)
        
        ax.hist(path_lengths, bins=bins, alpha=0.7, 
               color=self.theme.line_colors[2], edgecolor='black', linewidth=0.5)
        
        # Add statistics text
        stats_text = f'Mean: {np.mean(path_lengths):.2f} m\n'
        stats_text += f'Std: {np.std(path_lengths):.2f} m\n'
        stats_text += f'Min: {np.min(path_lengths):.2f} m\n'
        stats_text += f'Max: {np.max(path_lengths):.2f} m'
        
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
               fontsize=self.theme.font_size, verticalalignment='top',
               horizontalalignment='right',
               bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8))
        
        saved_paths = self.save_plot(fig, output_path, ['png'])
        return saved_paths
    
    def plot_angle_analysis(self, emission_angles: np.ndarray, 
                          reception_angles: np.ndarray, output_path: Path) -> List[Path]:
        """Generate angle analysis plots"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Emission angles
        ax1.hist(np.degrees(emission_angles), bins=30, alpha=0.7,
                color=self.theme.line_colors[0], edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Emission Angle (degrees)')
        ax1.set_ylabel('Number of Paths')
        ax1.set_title('Emission Angle Distribution')
        ax1.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
        ax1.text(0.02, 0.98, '(a)', transform=ax1.transAxes,
                fontsize=self.theme.title_size, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        # Reception angles
        ax2.hist(np.degrees(reception_angles), bins=30, alpha=0.7,
                color=self.theme.line_colors[1], edgecolor='black', linewidth=0.5)
        ax2.set_xlabel('Reception Angle (degrees)')
        ax2.set_ylabel('Number of Paths')
        ax2.set_title('Reception Angle Distribution')
        ax2.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
        ax2.text(0.02, 0.98, '(b)', transform=ax2.transAxes,
                fontsize=self.theme.title_size, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        plt.tight_layout()
        
        saved_paths = self.save_plot(fig, output_path, ['png'])
        return saved_paths
    
    def plot_power_vs_delay(self, delays: np.ndarray, powers: np.ndarray,
                          output_path: Path, log_scale: bool = True) -> List[Path]:
        """Generate power vs delay scatter plot"""
        config = PlotConfig(
            title="Received Power vs Propagation Delay",
            xlabel="Propagation Delay (ns)",
            ylabel="Received Power (W)",
            log_scale_y=log_scale
        )
        
        fig, ax = self.create_figure(config)
        
        delays_ns = np.asarray(delays) * 1e9  # Convert to nanoseconds
        
        scatter = ax.scatter(delays_ns, powers, c=powers, cmap='viridis',
                           s=self.theme.marker_size * 2, alpha=0.6)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Received Power (W)')
        
        saved_paths = self.save_plot(fig, output_path, ['png'])
        return saved_paths

class ComparisonPlotGenerator(PlotGenerator):
    """Generator for comparison plots (LoS vs NLoS, etc.)"""
    
    def plot_los_vs_nlos_cir(self, time_axis: np.ndarray, 
                           los_cir: np.ndarray, nlos_cir: np.ndarray,
                           output_path: Path) -> List[Path]:
        """Generate LoS vs NLoS CIR comparison plot"""
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))
        
        time_ns = np.asarray(time_axis) * 1e9
        
        # LoS component
        ax1.plot(time_ns, los_cir, color=self.theme.line_colors[0],
                linewidth=self.theme.line_width, label='LoS Component')
        ax1.set_ylabel('Power (W)')
        ax1.set_title('LoS Component')
        ax1.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
        ax1.text(0.02, 0.98, '(a)', transform=ax1.transAxes,
                fontsize=self.theme.title_size, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        # NLoS component
        ax2.plot(time_ns, nlos_cir, color=self.theme.line_colors[1],
                linewidth=self.theme.line_width, label='NLoS Component')
        ax2.set_ylabel('Power (W)')
        ax2.set_title('NLoS Component')
        ax2.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
        ax2.text(0.02, 0.98, '(b)', transform=ax2.transAxes,
                fontsize=self.theme.title_size, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        # Combined
        total_cir = los_cir + nlos_cir
        ax3.plot(time_ns, los_cir, color=self.theme.line_colors[0],
                linewidth=self.theme.line_width, label='LoS', alpha=0.7)
        ax3.plot(time_ns, nlos_cir, color=self.theme.line_colors[1],
                linewidth=self.theme.line_width, label='NLoS', alpha=0.7)
        ax3.plot(time_ns, total_cir, color=self.theme.line_colors[3],
                linewidth=self.theme.line_width * 1.2, label='Total', alpha=0.9)
        ax3.set_xlabel('Time Delay (ns)')
        ax3.set_ylabel('Power (W)')
        ax3.set_title('Combined CIR')
        ax3.legend()
        ax3.grid(True, color=self.theme.grid_color, alpha=self.theme.grid_alpha)
        ax3.text(0.02, 0.98, '(c)', transform=ax3.transAxes,
                fontsize=self.theme.title_size, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        plt.tight_layout()
        
        saved_paths = self.save_plot(fig, output_path, ['png', 'pdf'])
        return saved_paths
    
    def plot_path_type_comparison(self, path_data: pd.DataFrame, 
                                output_path: Path) -> List[Path]:
        """Generate path type comparison plots"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Separate LoS and NEE paths: prefer IsNEEPath==1 if the tag exists
        is_nee_available = ('IsNEEPath' in path_data.columns)
        los_paths = path_data[path_data['ReflectionCount'] == 0] if 'ReflectionCount' in path_data.columns else path_data.iloc[0:0]
        nlos_paths = path_data[path_data['IsNEEPath'] == 1] if is_nee_available else (
            path_data[path_data['ReflectionCount'] > 0] if 'ReflectionCount' in path_data.columns else path_data.iloc[0:0]
        )
        
        # Path length comparison
        if len(los_paths) > 0:
            ax1.hist(los_paths['PathLength_m'], bins=20, alpha=0.7,
                    color=self.theme.line_colors[0], label='LoS', density=True)
        if len(nlos_paths) > 0:
            ax1.hist(nlos_paths['PathLength_m'], bins=50, alpha=0.7,
                    color=self.theme.line_colors[1], label='NLoS', density=True)
        ax1.set_xlabel('Path Length (m)')
        ax1.set_ylabel('Density')
        ax1.set_title('Path Length Distribution')
        ax1.legend()
        ax1.grid(True, alpha=self.theme.grid_alpha)
        
        # Power comparison
        if len(los_paths) > 0 and 'ReceivedPower' in los_paths.columns:
            ax2.scatter(los_paths['PathLength_m'], los_paths['ReceivedPower'],
                       c=self.theme.line_colors[0], label='LoS', alpha=0.7, s=20)
        if len(nlos_paths) > 0 and 'ReceivedPower' in nlos_paths.columns:
            ax2.scatter(nlos_paths['PathLength_m'], nlos_paths['ReceivedPower'],
                       c=self.theme.line_colors[1], label='NLoS', alpha=0.5, s=10)
        ax2.set_xlabel('Path Length (m)')
        ax2.set_ylabel('Received Power (W)')
        ax2.set_title('Power vs Path Length')
        ax2.set_yscale('log')
        ax2.legend()
        ax2.grid(True, alpha=self.theme.grid_alpha)
        
        # Reflection count distribution
        reflection_counts = path_data['ReflectionCount'].value_counts().sort_index()
        ax3.bar(reflection_counts.index, reflection_counts.values,
               color=self.theme.line_colors[2], alpha=0.7)
        ax3.set_xlabel('Number of Reflections')
        ax3.set_ylabel('Number of Paths')
        ax3.set_title('Reflection Count Distribution')
        ax3.grid(True, alpha=self.theme.grid_alpha)
        
        # Angle distributions
        if len(los_paths) > 0:
            ax4.hist(np.degrees(los_paths['EmissionAngle_rad']), bins=15, alpha=0.7,
                    color=self.theme.line_colors[0], label='LoS Emission', density=True)
        if len(nlos_paths) > 0:
            ax4.hist(np.degrees(nlos_paths['EmissionAngle_rad']), bins=30, alpha=0.7,
                    color=self.theme.line_colors[1], label='NLoS Emission', density=True)
        ax4.set_xlabel('Emission Angle (degrees)')
        ax4.set_ylabel('Density')
        ax4.set_title('Emission Angle Distribution')
        ax4.legend()
        ax4.grid(True, alpha=self.theme.grid_alpha)
        
        plt.tight_layout()
        
        saved_paths = self.save_plot(fig, output_path, ['png'])
        return saved_paths

class StatisticsPlotGenerator(PlotGenerator):
    """Generator for statistical analysis plots"""
    
    def plot_channel_statistics(self, statistics: Dict[str, float],
                              output_path: Path) -> List[Path]:
        """Generate channel statistics visualization"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # Extract statistics
        stats_names = list(statistics.keys())
        stats_values = list(statistics.values())
        
        # Key metrics bar plot
        key_metrics = ['total_power', 'mean_delay_ns', 'rms_delay_spread_ns']
        key_values = [statistics.get(metric, 0) for metric in key_metrics]
        key_labels = ['Total Power\n(W)', 'Mean Delay\n(ns)', 'RMS Delay Spread\n(ns)']
        
        bars1 = ax1.bar(key_labels, key_values, color=self.theme.line_colors[:len(key_values)])
        ax1.set_title('Key Channel Metrics')
        ax1.set_ylabel('Value')
        
        # Add value labels on bars
        for bar, value in zip(bars1, key_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.3g}', ha='center', va='bottom')
        
        # Power statistics
        power_metrics = ['peak_power', 'mean_power', 'power_std']
        power_values = [statistics.get(metric, 0) for metric in power_metrics]
        power_labels = ['Peak\nPower', 'Mean\nPower', 'Std\nPower']
        
        bars2 = ax2.bar(power_labels, power_values, color=self.theme.line_colors[1])
        ax2.set_title('Power Statistics')
        ax2.set_ylabel('Power (W)')
        ax2.set_yscale('log')
        
        # Efficiency metrics (if available)
        efficiency_metrics = ['los_contribution', 'nlos_contribution']
        if all(metric in statistics for metric in efficiency_metrics):
            efficiency_values = [statistics[metric] for metric in efficiency_metrics]
            wedges, texts, autotexts = ax3.pie(efficiency_values, 
                                             labels=['LoS', 'NLoS'],
                                             colors=self.theme.line_colors[:2],
                                             autopct='%1.1f%%')
            ax3.set_title('LoS vs NLoS Contribution')
        else:
            ax3.text(0.5, 0.5, 'Efficiency data\nnot available', 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Component Contribution')
        
        # Quality metrics
        quality_metrics = ['snr_db', 'bandwidth_mhz', 'coherence_time_ns']
        available_quality = {k: statistics.get(k, 0) for k in quality_metrics if k in statistics}
        
        if available_quality:
            quality_names = list(available_quality.keys())
            quality_values = list(available_quality.values())
            
            bars4 = ax4.bar(range(len(quality_names)), quality_values,
                          color=self.theme.line_colors[2])
            ax4.set_xticks(range(len(quality_names)))
            ax4.set_xticklabels([name.replace('_', '\n').title() for name in quality_names])
            ax4.set_title('Channel Quality Metrics')
            ax4.set_ylabel('Value')
            
            # Add value labels
            for i, (bar, value) in enumerate(zip(bars4, quality_values)):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.2g}', ha='center', va='bottom')
        else:
            ax4.text(0.5, 0.5, 'Quality metrics\nnot available',
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Quality Metrics')
        
        plt.tight_layout()
        
        saved_paths = self.save_plot(fig, output_path, ['png'])
        return saved_paths

class IndependentVisualizationEngine:
    """
    Independent visualization engine for CIR analysis
    
    Reads data from persistent storage and generates comprehensive
    visualizations without depending on calculation objects.
    """
    
    def __init__(self, theme: Optional[PlotTheme] = None,
                 output_dir: Optional[Path] = None):
        """
        Initialize visualization engine
        
        Args:
            theme: Plot theme configuration
            output_dir: Base output directory
        """
        self.theme = theme or PlotTheme("default")
        self.output_dir = Path(output_dir) if output_dir else Path("visualizations")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize plot generators
        self.cir_generator = CIRPlotGenerator(self.theme)
        self.comparison_generator = ComparisonPlotGenerator(self.theme)
        self.statistics_generator = StatisticsPlotGenerator(self.theme)
    
    def generate_complete_analysis(self, data: Dict[str, Any], 
                                 analysis_name: str) -> Dict[str, List[Path]]:
        """
        Generate complete visualization analysis from data
        
        Args:
            data: Analysis data dictionary
            analysis_name: Name for the analysis (used in filenames)
            
        Returns:
            Dictionary of plot type -> list of file paths
        """
        results = {}
        
        # Create analysis-specific output directory
        analysis_dir = self.output_dir / analysis_name
        analysis_dir.mkdir(exist_ok=True)
        
        # Generate CIR plots
        if 'time_axis' in data and 'cir_discrete' in data:
            if data['time_axis'] is not None and data['cir_discrete'] is not None:
                cir_path = analysis_dir / f"{analysis_name}_cir"
                results['cir'] = self.cir_generator.plot_impulse_response(
                    data['time_axis'], data['cir_discrete'], cir_path
                )
        
        # Generate path analysis plots
        if 'path_data' in data and data['path_data'] is not None:
            path_data = data['path_data']
            
            # Path length distribution
            if 'PathLength_m' in path_data.columns:
                path_dist_path = analysis_dir / f"{analysis_name}_path_distribution"
                results['path_distribution'] = self.cir_generator.plot_path_length_distribution(
                    path_data['PathLength_m'].values, path_dist_path
                )
            
            # Angle analysis
            if 'EmissionAngle_rad' in path_data.columns and 'ReceptionAngle_rad' in path_data.columns:
                angles_path = analysis_dir / f"{analysis_name}_angles"
                results['angles'] = self.cir_generator.plot_angle_analysis(
                    path_data['EmissionAngle_rad'].values,
                    path_data['ReceptionAngle_rad'].values,
                    angles_path
                )
            
            # Path type comparison
            if 'ReflectionCount' in path_data.columns:
                comparison_path = analysis_dir / f"{analysis_name}_path_comparison"
                results['path_comparison'] = self.comparison_generator.plot_path_type_comparison(
                    path_data, comparison_path
                )
        
        # Generate power vs delay plot
        if ('propagation_delays' in data and 'received_powers' in data and
            data['propagation_delays'] is not None and data['received_powers'] is not None):
            power_delay_path = analysis_dir / f"{analysis_name}_power_delay"
            results['power_delay'] = self.cir_generator.plot_power_vs_delay(
                data['propagation_delays'], data['received_powers'], power_delay_path
            )
        
        # Generate LoS vs NLoS comparison if available
        if ('los_cir' in data and 'nlos_cir' in data and 'time_axis' in data and
            all(data[key] is not None for key in ['los_cir', 'nlos_cir', 'time_axis'])):
            los_nlos_path = analysis_dir / f"{analysis_name}_los_nlos_comparison"
            results['los_nlos'] = self.comparison_generator.plot_los_vs_nlos_cir(
                data['time_axis'], data['los_cir'], data['nlos_cir'], los_nlos_path
            )
        
        # Generate statistics visualization
        if 'statistics' in data and data['statistics']:
            stats_path = analysis_dir / f"{analysis_name}_statistics"
            results['statistics'] = self.statistics_generator.plot_channel_statistics(
                data['statistics'], stats_path
            )
        
        logger.info(f"Generated {len(results)} plot types for analysis: {analysis_name}")
        return results
    
    def load_and_visualize(self, data_file: Path, 
                          analysis_name: Optional[str] = None) -> Dict[str, List[Path]]:
        """
        Load data from file and generate visualizations
        
        Args:
            data_file: Path to data file (JSON, HDF5, etc.)
            analysis_name: Name for analysis (defaults to filename)
            
        Returns:
            Dictionary of generated plots
        """
        if analysis_name is None:
            analysis_name = data_file.stem
        
        # Load data based on file extension
        if data_file.suffix == '.json':
            with open(data_file, 'r') as f:
                data = json.load(f)
        elif data_file.suffix == '.h5':
            # Load HDF5 data (simplified)
            import h5py
            data = {}
            with h5py.File(data_file, 'r') as f:
                for key in f.keys():
                    if isinstance(f[key], h5py.Dataset):
                        data[key] = f[key][:]
        else:
            raise ValueError(f"Unsupported data file format: {data_file.suffix}")
        
        # Convert numpy arrays if loaded from JSON
        for key, value in data.items():
            if isinstance(value, list):
                data[key] = np.array(value)
        
        return self.generate_complete_analysis(data, analysis_name)
    
    def create_visualization_summary(self, analysis_results: Dict[str, List[Path]],
                                   summary_name: str) -> Path:
        """
        Create HTML summary of generated visualizations
        
        Args:
            analysis_results: Results from generate_complete_analysis
            summary_name: Name for summary file
            
        Returns:
            Path to generated HTML summary
        """
        summary_path = self.output_dir / f"{summary_name}_summary.html"
        
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>CIR Analysis Visualization Summary</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .plot-section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; }}
        .plot-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }}
        .plot-item {{ text-align: center; }}
        .plot-item img {{ max-width: 100%; height: auto; border: 1px solid #ccc; }}
        h1, h2 {{ color: #333; }}
    </style>
</head>
<body>
    <h1>CIR Analysis Visualization Summary</h1>
    <p>Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
    
"""
        
        for plot_type, file_paths in analysis_results.items():
            if file_paths:
                html_content += f"""
    <div class="plot-section">
        <h2>{plot_type.replace('_', ' ').title()}</h2>
        <div class="plot-grid">
"""
                
                for file_path in file_paths:
                    if file_path.suffix in ['.png', '.jpg', '.jpeg']:
                        rel_path = file_path.relative_to(self.output_dir)
                        html_content += f"""
            <div class="plot-item">
                <img src="{rel_path}" alt="{file_path.name}">
                <p>{file_path.name}</p>
            </div>
"""
                
                html_content += """
        </div>
    </div>
"""
        
        html_content += """
</body>
</html>
"""
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Created visualization summary: {summary_path}")
        return summary_path