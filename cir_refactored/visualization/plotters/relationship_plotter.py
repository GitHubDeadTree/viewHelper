#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relationship Plotter for CIR Visualization System
Specialized plotter for multi-dimensional relationship visualization

This module provides sophisticated visualization of relationships between
multiple variables, particularly angle-power relationships in VLC systems.
Supports 2D/3D scatter plots, heatmaps, contour plots, and polar representations.

Author: AI Assistant
Date: 2025-08-31
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata
from scipy.stats import gaussian_kde
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
import time

from ..core.base_plotter import BasePlotter, PlotConfig, PlotResult, PlotData
from ..utils.data_adapter import get_data_validator, get_data_sampler, PerformanceOptimizer

logger = logging.getLogger(__name__)

class RelationshipPlotter(BasePlotter):
    """
    Advanced plotter for multi-dimensional relationship visualization
    
    Specializes in visualizing complex relationships between variables,
    particularly emission angle, reception angle, and received power.
    """
    
    def get_supported_plot_types(self) -> List[str]:
        """Get supported plot types"""
        return [
            'angle_power_3d',
            'angle_power_heatmap',
            'angle_power_contour',
            'angle_power_scatter',
            'angle_power_polar',
            'dual_angle_analysis',
            'power_distribution_by_angle',
            'angle_correlation_matrix',
            'power_delay',
            'reflection_statistics'
        ]
    
    def can_handle_data(self, data: Dict[str, Any]) -> bool:
        """Check if this plotter can handle the given data"""
        # Check for angle-power relationship data
        angle_fields = ['EmissionAngle_rad', 'ReceptionAngle_rad']
        has_angle_data = all(field in data for field in angle_fields)
        
        # Check for power-delay relationship data
        power_delay_fields = ['propagation_delays', 'received_powers']
        has_power_delay_data = all(field in data for field in power_delay_fields)
        
        # Check if power data is available for relationship plots
        power_fields = ['ReceivedPower', 'received_powers', 'power']
        has_power = any(field in data for field in power_fields)
        
        # Can handle if we have angle data with power, or power-delay data
        return (has_angle_data and has_power) or has_power_delay_data
    
    def generate_plot(self, plot_type: str, data: Dict[str, Any], 
                     config: PlotConfig, output_path: Path) -> PlotResult:
        """Generate relationship plot"""
        start_time = time.time()
        
        try:
            # Validate and prepare data
            validation_result = get_data_validator().validate(data, 'relationship')
            if not validation_result.is_valid:
                return PlotResult(
                    success=False,
                    output_paths=[],
                    error_message=f"Data validation failed: {validation_result.errors}"
                )
            
            # Optimize data for plotting
            optimized_data = PerformanceOptimizer.optimize_for_plotting(data, 'relationship')
            
            # Disable sampling for all relationship plots to preserve full path counts
            sampled_data = optimized_data
            optimization_result = None
            
            # Generate specific plot type
            if plot_type == 'angle_power_3d':
                return self._generate_3d_scatter(sampled_data, config, output_path)
            elif plot_type == 'angle_power_heatmap':
                return self._generate_heatmap(sampled_data, config, output_path)
            elif plot_type == 'angle_power_contour':
                return self._generate_contour(sampled_data, config, output_path)
            elif plot_type == 'angle_power_scatter':
                return self._generate_2d_scatter(sampled_data, config, output_path)
            elif plot_type == 'angle_power_polar':
                return self._generate_polar_plot(sampled_data, config, output_path)
            elif plot_type == 'dual_angle_analysis':
                return self._generate_dual_angle_analysis(sampled_data, config, output_path)
            elif plot_type == 'power_distribution_by_angle':
                return self._generate_power_distribution(sampled_data, config, output_path)
            elif plot_type == 'angle_correlation_matrix':
                return self._generate_correlation_matrix(sampled_data, config, output_path)
            elif plot_type == 'power_delay':
                return self._generate_power_delay_plot(sampled_data, config, output_path)
            elif plot_type == 'reflection_statistics':
                return self._generate_reflection_statistics(sampled_data, config, output_path)
            else:
                return PlotResult(
                    success=False,
                    output_paths=[],
                    error_message=f"Unsupported plot type: {plot_type}"
                )
                
        except Exception as e:
            logger.error(f"Failed to generate {plot_type} plot: {e}")
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=str(e),
                generation_time_ms=(time.time() - start_time) * 1000
            )
    
    def _extract_angle_power_data(self, data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract emission angles, reception angles, and power data"""
        emission_angles = np.degrees(np.asarray(data['EmissionAngle_rad']))
        reception_angles = np.degrees(np.asarray(data['ReceptionAngle_rad']))
        
        # Find power data
        power_data = None
        for field in ['ReceivedPower', 'received_powers', 'power']:
            if field in data:
                power_data = np.asarray(data[field])
                break
        
        if power_data is None:
            raise ValueError("No power data found for relationship plotting")
        
        return emission_angles, reception_angles, power_data
    
    def _generate_3d_scatter(self, data: Dict[str, Any], config: PlotConfig, 
                           output_path: Path) -> PlotResult:
        """Generate 3D scatter plot of emission angle vs reception angle vs power"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Create 3D figure
        fig = plt.figure(figsize=(config.width_inches, config.height_inches), dpi=config.dpi)
        ax = fig.add_subplot(111, projection='3d')
        
        # Create scatter plot with color coding
        scatter = ax.scatter(emission_angles, reception_angles, powers,
                           c=powers, cmap=config.colormap, 
                           alpha=config.alpha, s=20)
        
        # Customize plot
        ax.set_xlabel('Emission Angle (degrees)')
        ax.set_ylabel('Reception Angle (degrees)')
        ax.set_zlabel('Received Power (W)')
        ax.set_title(config.title or 'Emission Angle vs Reception Angle vs Power')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, aspect=20)
        cbar.set_label('Received Power (W)')
        
        # Apply theme if available
        if self.theme_provider:
            self.theme_provider.apply_to_axes(ax)
        
        # Add statistics annotation
        stats_text = f'Points: {len(powers)}\n'
        stats_text += f'Power Range: {np.min(powers):.2e} - {np.max(powers):.2e} W\n'
        stats_text += f'Emission: {np.min(emission_angles):.1f}° - {np.max(emission_angles):.1f}°\n'
        stats_text += f'Reception: {np.min(reception_angles):.1f}° - {np.max(reception_angles):.1f}°'
        
        ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes,
                  fontsize=9, verticalalignment='top',
                  bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_heatmap(self, data: Dict[str, Any], config: PlotConfig,
                         output_path: Path) -> PlotResult:
        """Generate 2D heatmap of angle-power relationships"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, ax = engine.create_figure(config)
        
        # Create grid for interpolation
        n_bins = 50
        emission_grid = np.linspace(np.min(emission_angles), np.max(emission_angles), n_bins)
        reception_grid = np.linspace(np.min(reception_angles), np.max(reception_angles), n_bins)
        
        # Create meshgrid
        E_grid, R_grid = np.meshgrid(emission_grid, reception_grid)
        
        # Interpolate power values onto grid
        points = np.column_stack([emission_angles, reception_angles])
        grid_points = np.column_stack([E_grid.ravel(), R_grid.ravel()])
        
        try:
            # Use griddata for interpolation
            interpolated_powers = griddata(points, powers, grid_points, method='linear')
            interpolated_powers = interpolated_powers.reshape(E_grid.shape)
            
            # Create heatmap
            im = ax.imshow(interpolated_powers, extent=[
                np.min(emission_angles), np.max(emission_angles),
                np.min(reception_angles), np.max(reception_angles)
            ], aspect='auto', origin='lower', cmap=config.colormap)
            
        except Exception as e:
            logger.warning(f"Griddata interpolation failed, using histogram: {e}")
            
            # Fallback to 2D histogram
            hist, xe, ye = np.histogram2d(emission_angles, reception_angles, 
                                        bins=n_bins, weights=powers)
            
            im = ax.imshow(hist.T, extent=[xe[0], xe[-1], ye[0], ye[-1]], 
                          aspect='auto', origin='lower', cmap=config.colormap)
        
        # Customize plot
        ax.set_xlabel('Emission Angle (degrees)')
        ax.set_ylabel('Reception Angle (degrees)')
        ax.set_title(config.title or 'Angle-Power Relationship Heatmap')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Received Power (W)')
        
        # Overlay scatter points for reference
        ax.scatter(emission_angles[::max(1, len(emission_angles)//1000)], 
                  reception_angles[::max(1, len(reception_angles)//1000)],
                  c='white', s=0.5, alpha=0.3)
        
        # Apply theme
        if self.theme_provider:
            self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_contour(self, data: Dict[str, Any], config: PlotConfig,
                         output_path: Path) -> PlotResult:
        """Generate contour plot of angle-power relationships"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, ax = engine.create_figure(config)
        
        # Create grid for contour
        n_points = 100
        emission_grid = np.linspace(np.min(emission_angles), np.max(emission_angles), n_points)
        reception_grid = np.linspace(np.min(reception_angles), np.max(reception_angles), n_points)
        E_grid, R_grid = np.meshgrid(emission_grid, reception_grid)
        
        # Interpolate data
        points = np.column_stack([emission_angles, reception_angles])
        grid_points = np.column_stack([E_grid.ravel(), R_grid.ravel()])
        
        try:
            interpolated_powers = griddata(points, powers, grid_points, method='cubic')
            interpolated_powers = interpolated_powers.reshape(E_grid.shape)
            
            # Remove NaN values for contour
            mask = ~np.isnan(interpolated_powers)
            if np.sum(mask) < len(interpolated_powers.ravel()) * 0.5:
                # Too many NaN values, use linear interpolation
                interpolated_powers = griddata(points, powers, grid_points, method='linear')
                interpolated_powers = interpolated_powers.reshape(E_grid.shape)
            
            # Create contour plot
            levels = np.logspace(np.log10(np.nanmin(interpolated_powers[interpolated_powers > 0])),
                               np.log10(np.nanmax(interpolated_powers)), 20)
            
            cs = ax.contour(E_grid, R_grid, interpolated_powers, levels=levels, colors='black', alpha=0.6)
            cs_filled = ax.contourf(E_grid, R_grid, interpolated_powers, levels=levels, 
                                  cmap=config.colormap, alpha=0.8)
            
            # Add labels
            ax.clabel(cs, inline=True, fontsize=8, fmt='%.2e')
            
            # Add colorbar
            cbar = plt.colorbar(cs_filled, ax=ax)
            cbar.set_label('Received Power (W)')
            
        except Exception as e:
            logger.error(f"Contour plot failed: {e}")
            # Fallback to scatter plot
            scatter = ax.scatter(emission_angles, reception_angles, c=powers,
                               cmap=config.colormap, alpha=0.6, s=10)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Received Power (W)')
        
        # Customize plot
        ax.set_xlabel('Emission Angle (degrees)')
        ax.set_ylabel('Reception Angle (degrees)')
        ax.set_title(config.title or 'Angle-Power Contour Plot')
        
        # Apply theme
        if self.theme_provider:
            self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_2d_scatter(self, data: Dict[str, Any], config: PlotConfig,
                           output_path: Path) -> PlotResult:
        """Generate 2D scatter plots showing different angle-power relationships"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Create subplots
        fig, axes = engine.create_subplots(config, 2, 2)
        axes = axes.flatten()
        
        # Plot 1: Emission Angle vs Power
        scatter1 = axes[0].scatter(emission_angles, powers, c=reception_angles,
                                 cmap=config.colormap, alpha=config.alpha, s=15)
        axes[0].set_xlabel('Emission Angle (degrees)')
        axes[0].set_ylabel('Received Power (W)')
        axes[0].set_title('Power vs Emission Angle')
        axes[0].set_yscale('log')
        
        cbar1 = plt.colorbar(scatter1, ax=axes[0])
        cbar1.set_label('Reception Angle (degrees)')
        
        # Plot 2: Reception Angle vs Power
        scatter2 = axes[1].scatter(reception_angles, powers, c=emission_angles,
                                 cmap=config.colormap, alpha=config.alpha, s=15)
        axes[1].set_xlabel('Reception Angle (degrees)')
        axes[1].set_ylabel('Received Power (W)')
        axes[1].set_title('Power vs Reception Angle')
        axes[1].set_yscale('log')
        
        cbar2 = plt.colorbar(scatter2, ax=axes[1])
        cbar2.set_label('Emission Angle (degrees)')
        
        # Plot 3: Emission vs Reception Angle (colored by power)
        scatter3 = axes[2].scatter(emission_angles, reception_angles, c=powers,
                                 cmap=config.colormap, alpha=config.alpha, s=15)
        axes[2].set_xlabel('Emission Angle (degrees)')
        axes[2].set_ylabel('Reception Angle (degrees)')
        axes[2].set_title('Emission vs Reception Angle')
        
        cbar3 = plt.colorbar(scatter3, ax=axes[2])
        cbar3.set_label('Received Power (W)')
        
        # Plot 4: Combined analysis with marginal distributions
        axes[3].hist2d(emission_angles, reception_angles, bins=30, 
                      weights=powers, cmap=config.colormap)
        axes[3].set_xlabel('Emission Angle (degrees)')
        axes[3].set_ylabel('Reception Angle (degrees)')
        axes[3].set_title('Weighted Angle Distribution')
        
        # Add subplot labels
        for i, ax in enumerate(axes):
            self.add_subplot_label(ax, f'({chr(97+i)})', 'top-left')
            if self.theme_provider:
                self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_polar_plot(self, data: Dict[str, Any], config: PlotConfig,
                           output_path: Path) -> PlotResult:
        """Generate polar plot representation of angle-power relationships"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Create figure with polar subplots
        fig = plt.figure(figsize=(config.width_inches, config.height_inches), dpi=config.dpi)
        
        # Emission angle polar plot
        ax1 = fig.add_subplot(121, projection='polar')
        emission_rad = np.radians(emission_angles)
        scatter1 = ax1.scatter(emission_rad, powers, c=reception_angles,
                             cmap=config.colormap, alpha=config.alpha, s=20)
        ax1.set_title('Power vs Emission Angle\n(Polar)', pad=20)
        ax1.set_yscale('log')
        ax1.set_ylabel('Received Power (W)', labelpad=30)
        
        # Reception angle polar plot  
        ax2 = fig.add_subplot(122, projection='polar')
        reception_rad = np.radians(reception_angles)
        scatter2 = ax2.scatter(reception_rad, powers, c=emission_angles,
                             cmap=config.colormap, alpha=config.alpha, s=20)
        ax2.set_title('Power vs Reception Angle\n(Polar)', pad=20)
        ax2.set_yscale('log')
        ax2.set_ylabel('Received Power (W)', labelpad=30)
        
        # Add colorbars
        cbar1 = plt.colorbar(scatter1, ax=ax1, shrink=0.8, pad=0.1)
        cbar1.set_label('Reception Angle (degrees)')
        
        cbar2 = plt.colorbar(scatter2, ax=ax2, shrink=0.8, pad=0.1)
        cbar2.set_label('Emission Angle (degrees)')
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_dual_angle_analysis(self, data: Dict[str, Any], config: PlotConfig,
                                    output_path: Path) -> PlotResult:
        """Generate comprehensive dual-angle analysis"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Create comprehensive analysis figure
        fig = plt.figure(figsize=(16, 12), dpi=config.dpi)
        
        # Main scatter plot (large subplot)
        ax_main = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=2)
        scatter_main = ax_main.scatter(emission_angles, reception_angles, c=powers,
                                     cmap=config.colormap, alpha=config.alpha, s=30)
        ax_main.set_xlabel('Emission Angle (degrees)')
        ax_main.set_ylabel('Reception Angle (degrees)')
        ax_main.set_title('Emission vs Reception Angle (Colored by Power)')
        
        cbar_main = plt.colorbar(scatter_main, ax=ax_main)
        cbar_main.set_label('Received Power (W)')
        
        # Marginal distribution - emission angle
        ax_top = plt.subplot2grid((3, 3), (0, 2))
        ax_top.hist(emission_angles, bins=30, orientation='vertical', alpha=0.7,
                   weights=powers, color=self.get_color_palette(1)[0])
        ax_top.set_ylabel('Weighted Count')
        ax_top.set_xlabel('Emission Angle (degrees)')
        ax_top.set_title('Emission Distribution')
        
        # Marginal distribution - reception angle
        ax_right = plt.subplot2grid((3, 3), (1, 2))
        ax_right.hist(reception_angles, bins=30, orientation='vertical', alpha=0.7,
                     weights=powers, color=self.get_color_palette(1)[0])
        ax_right.set_ylabel('Weighted Count')
        ax_right.set_xlabel('Reception Angle (degrees)')
        ax_right.set_title('Reception Distribution')
        
        # Power statistics by angle bins
        ax_stats1 = plt.subplot2grid((3, 3), (2, 0))
        
        # Bin emission angles and calculate power statistics
        n_bins = 10
        emission_bins = np.linspace(np.min(emission_angles), np.max(emission_angles), n_bins+1)
        bin_centers = (emission_bins[:-1] + emission_bins[1:]) / 2
        bin_means = []
        bin_stds = []
        
        for i in range(n_bins):
            mask = (emission_angles >= emission_bins[i]) & (emission_angles < emission_bins[i+1])
            if np.sum(mask) > 0:
                bin_means.append(np.mean(powers[mask]))
                bin_stds.append(np.std(powers[mask]))
            else:
                bin_means.append(0)
                bin_stds.append(0)
        
        ax_stats1.errorbar(bin_centers, bin_means, yerr=bin_stds, 
                          marker='o', capsize=5, capthick=2)
        ax_stats1.set_xlabel('Emission Angle (degrees)')
        ax_stats1.set_ylabel('Mean Power (W)')
        ax_stats1.set_title('Power vs Emission Angle')
        ax_stats1.set_yscale('log')
        
        # Power statistics by reception angle bins
        ax_stats2 = plt.subplot2grid((3, 3), (2, 1))
        
        reception_bins = np.linspace(np.min(reception_angles), np.max(reception_angles), n_bins+1)
        bin_centers_r = (reception_bins[:-1] + reception_bins[1:]) / 2
        bin_means_r = []
        bin_stds_r = []
        
        for i in range(n_bins):
            mask = (reception_angles >= reception_bins[i]) & (reception_angles < reception_bins[i+1])
            if np.sum(mask) > 0:
                bin_means_r.append(np.mean(powers[mask]))
                bin_stds_r.append(np.std(powers[mask]))
            else:
                bin_means_r.append(0)
                bin_stds_r.append(0)
        
        ax_stats2.errorbar(bin_centers_r, bin_means_r, yerr=bin_stds_r,
                          marker='s', capsize=5, capthick=2, color='orange')
        ax_stats2.set_xlabel('Reception Angle (degrees)')
        ax_stats2.set_ylabel('Mean Power (W)')
        ax_stats2.set_title('Power vs Reception Angle')
        ax_stats2.set_yscale('log')
        
        # Summary statistics
        ax_summary = plt.subplot2grid((3, 3), (2, 2))
        ax_summary.axis('off')
        
        summary_text = f'''SUMMARY STATISTICS
        
Data Points: {len(powers):,}

Power Statistics:
Min: {np.min(powers):.2e} W
Max: {np.max(powers):.2e} W
Mean: {np.mean(powers):.2e} W
Std: {np.std(powers):.2e} W

Emission Angle:
Range: {np.min(emission_angles):.1f}° - {np.max(emission_angles):.1f}°
Mean: {np.mean(emission_angles):.1f}°

Reception Angle:
Range: {np.min(reception_angles):.1f}° - {np.max(reception_angles):.1f}°
Mean: {np.mean(reception_angles):.1f}°

Correlation:
Emission-Power: {np.corrcoef(emission_angles, powers)[0,1]:.3f}
Reception-Power: {np.corrcoef(reception_angles, powers)[0,1]:.3f}
Emission-Reception: {np.corrcoef(emission_angles, reception_angles)[0,1]:.3f}'''
        
        ax_summary.text(0.1, 0.9, summary_text, transform=ax_summary.transAxes,
                       fontsize=9, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.8))
        
        # Apply theme to all axes
        if self.theme_provider:
            for ax in [ax_main, ax_top, ax_right, ax_stats1, ax_stats2]:
                self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_power_distribution(self, data: Dict[str, Any], config: PlotConfig,
                                   output_path: Path) -> PlotResult:
        """Generate power distribution analysis by angle ranges"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, axes = engine.create_subplots(config, 2, 2)
        axes = axes.flatten()
        
        # Define angle ranges
        emission_ranges = [(0, 15), (15, 30), (30, 45), (45, 90)]
        reception_ranges = [(0, 15), (15, 30), (30, 45), (45, 90)]
        
        colors = self.get_color_palette(len(emission_ranges))
        
        # Plot 1: Power distribution by emission angle ranges
        for i, (min_angle, max_angle) in enumerate(emission_ranges):
            mask = (emission_angles >= min_angle) & (emission_angles < max_angle)
            if np.sum(mask) > 0:
                axes[0].hist(powers[mask], bins=30, alpha=0.6, 
                           label=f'{min_angle}°-{max_angle}°', color=colors[i])
        
        axes[0].set_xlabel('Received Power (W)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Power Distribution by Emission Angle Range')
        axes[0].set_xscale('log')
        axes[0].legend()
        
        # Plot 2: Power distribution by reception angle ranges
        for i, (min_angle, max_angle) in enumerate(reception_ranges):
            mask = (reception_angles >= min_angle) & (reception_angles < max_angle)
            if np.sum(mask) > 0:
                axes[1].hist(powers[mask], bins=30, alpha=0.6,
                           label=f'{min_angle}°-{max_angle}°', color=colors[i])
        
        axes[1].set_xlabel('Received Power (W)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Power Distribution by Reception Angle Range')
        axes[1].set_xscale('log')
        axes[1].legend()
        
        # Plot 3: Box plot by emission angle ranges
        emission_data = []
        emission_labels = []
        for min_angle, max_angle in emission_ranges:
            mask = (emission_angles >= min_angle) & (emission_angles < max_angle)
            if np.sum(mask) > 0:
                emission_data.append(powers[mask])
                emission_labels.append(f'{min_angle}°-{max_angle}°')
        
        if emission_data:
            bp1 = axes[2].boxplot(emission_data, labels=emission_labels, patch_artist=True)
            for patch, color in zip(bp1['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        axes[2].set_ylabel('Received Power (W)')
        axes[2].set_xlabel('Emission Angle Range')
        axes[2].set_title('Power Distribution by Emission Range')
        axes[2].set_yscale('log')
        
        # Plot 4: Box plot by reception angle ranges  
        reception_data = []
        reception_labels = []
        for min_angle, max_angle in reception_ranges:
            mask = (reception_angles >= min_angle) & (reception_angles < max_angle)
            if np.sum(mask) > 0:
                reception_data.append(powers[mask])
                reception_labels.append(f'{min_angle}°-{max_angle}°')
        
        if reception_data:
            bp2 = axes[3].boxplot(reception_data, labels=reception_labels, patch_artist=True)
            for patch, color in zip(bp2['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        axes[3].set_ylabel('Received Power (W)')
        axes[3].set_xlabel('Reception Angle Range')
        axes[3].set_title('Power Distribution by Reception Range')
        axes[3].set_yscale('log')
        
        # Add subplot labels and apply theme
        for i, ax in enumerate(axes):
            self.add_subplot_label(ax, f'({chr(97+i)})', 'top-left')
            if self.theme_provider:
                self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )
    
    def _generate_correlation_matrix(self, data: Dict[str, Any], config: PlotConfig,
                                   output_path: Path) -> PlotResult:
        """Generate correlation matrix of angle and power relationships"""
        emission_angles, reception_angles, powers = self._extract_angle_power_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Prepare correlation data
        correlation_data = pd.DataFrame({
            'Emission_Angle': emission_angles,
            'Reception_Angle': reception_angles,
            'Received_Power': powers,
            'Log_Power': np.log10(powers + 1e-15),  # Avoid log(0)
            'Angle_Sum': emission_angles + reception_angles,
            'Angle_Diff': np.abs(emission_angles - reception_angles),
        })
        
        # Add path length if available
        if 'PathLength_m' in data:
            correlation_data['Path_Length'] = np.asarray(data['PathLength_m'])
        
        # Add reflection count if available
        if 'ReflectionCount' in data:
            correlation_data['Reflection_Count'] = np.asarray(data['ReflectionCount'])
        
        fig, (ax1, ax2) = engine.create_subplots(config, 1, 2)
        
        # Correlation heatmap
        correlation_matrix = correlation_data.corr()
        
        im1 = ax1.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax1.set_xticks(range(len(correlation_matrix.columns)))
        ax1.set_yticks(range(len(correlation_matrix.columns)))
        ax1.set_xticklabels(correlation_matrix.columns, rotation=45, ha='right')
        ax1.set_yticklabels(correlation_matrix.columns)
        ax1.set_title('Correlation Matrix')
        
        # Add correlation values as text
        for i in range(len(correlation_matrix.columns)):
            for j in range(len(correlation_matrix.columns)):
                value = correlation_matrix.iloc[i, j]
                color = 'white' if abs(value) > 0.5 else 'black'
                ax1.text(j, i, f'{value:.2f}', ha='center', va='center', color=color)
        
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('Correlation Coefficient')
        
        # Scatter matrix of key relationships
        # Focus on most important relationships
        key_vars = ['Emission_Angle', 'Reception_Angle', 'Log_Power']
        
        # Create custom scatter plot matrix
        n_vars = len(key_vars)
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        
        ax2.remove()  # Remove the single axis
        
        for idx, (i, j) in enumerate([(0, 1), (0, 2), (1, 2), (1, 0)]):
            if idx < 3:  # Only first 3 combinations
                ax = fig.add_subplot(2, 4, 5 + idx)  # Position in right half
                
                var1, var2 = key_vars[i], key_vars[j]
                x_data = correlation_data[var1]
                y_data = correlation_data[var2]
                
                scatter = ax.scatter(x_data, y_data, c=powers, 
                                   cmap=config.colormap, alpha=0.6, s=10)
                ax.set_xlabel(var1.replace('_', ' '))
                ax.set_ylabel(var2.replace('_', ' '))
                ax.set_title(f'{var1} vs {var2}')
                
                # Add correlation coefficient
                corr_coef = np.corrcoef(x_data, y_data)[0, 1]
                ax.text(0.05, 0.95, f'r = {corr_coef:.3f}', 
                       transform=ax.transAxes, fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
        
        # Add a final subplot for summary statistics
        ax_summary = fig.add_subplot(2, 4, 8)
        ax_summary.axis('off')
        
        # Calculate key statistics
        strong_correlations = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > 0.3:  # Threshold for "strong" correlation
                    var1 = correlation_matrix.columns[i]
                    var2 = correlation_matrix.columns[j]
                    strong_correlations.append((var1, var2, corr_val))
        
        summary_text = "STRONG CORRELATIONS (|r| > 0.3):\n\n"
        for var1, var2, corr in sorted(strong_correlations, key=lambda x: abs(x[2]), reverse=True):
            summary_text += f"{var1} - {var2}: {corr:.3f}\n"
        
        ax_summary.text(0.1, 0.9, summary_text, transform=ax_summary.transAxes,
                       fontsize=9, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8))
        
        # Apply theme
        if self.theme_provider:
            self.theme_provider.apply_to_axes(ax1)
        
        plt.tight_layout()
        
        # Save plot
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(
            success=True,
            output_paths=saved_paths,
            data_points=len(powers)
        )    
    def _generate_power_delay_plot(self, data: Dict[str, Any], config: PlotConfig,
                                 output_path: Path) -> PlotResult:
        """Generate professional power vs delay scatter plot with reflection-based coloring"""
        try:
            # Extract power, delay, and reflection count data
            received_powers = np.asarray(data['received_powers'])
            propagation_delays = np.asarray(data['propagation_delays'])
            reflection_counts = np.asarray(data.get('ReflectionCount', np.zeros_like(received_powers)))
            
            if not self.rendering_engine:
                from ..engines.matplotlib_engine import MatplotlibEngine
                engine = MatplotlibEngine()
            else:
                engine = self.rendering_engine
            
            # Set professional style
            plt.style.use('seaborn-v0_8-whitegrid')
            
            # Create figure with custom layout
            fig = plt.figure(figsize=(12, 8), dpi=config.dpi, facecolor='white')
            
            # Main plot (left 70%)
            ax_main = plt.subplot2grid((4, 4), (0, 0), colspan=3, rowspan=3)
            
            # Statistics panel (right 30%)  
            ax_stats = plt.subplot2grid((4, 4), (0, 3), rowspan=2)
            ax_legend = plt.subplot2grid((4, 4), (2, 3), rowspan=1)
            
            # Convert delays to nanoseconds
            delays_ns = propagation_delays * 1e9
            
            # Generate gradient color scheme based on reflection count
            max_reflections = int(np.max(reflection_counts)) if len(reflection_counts) > 0 else 5
            
            # Use a professional colormap for gradient colors
            import matplotlib.cm as cm
            colormap = cm.get_cmap('plasma')  # Professional gradient: purple->pink->orange->yellow
            
            # Generate colors for each reflection count
            reflection_colors = {}
            for refl in range(max_reflections + 1):
                # Normalize to [0,1] range for colormap
                normalized_refl = refl / max(max_reflections, 1)
                reflection_colors[refl] = colormap(normalized_refl)
            
            # Group data by reflection count
            unique_reflections = np.unique(reflection_counts)
            scatter_handles = []
            
            for refl_count in sorted(unique_reflections):
                mask = reflection_counts == refl_count
                if np.sum(mask) == 0:
                    continue
                    
                color = reflection_colors.get(refl_count, (0.5, 0.5, 0.5, 1.0))  # Gray for undefined reflections
                
                # Consistent sizes for all reflection counts
                size = 12
                alpha = 0.7
                
                if refl_count == 0:
                    label = 'LoS Path'  # 0 reflections = LoS theoretical calculation
                elif refl_count == 1:
                    label = '1 NEE Path'  # 1 reflection = NEE path
                elif refl_count >= 5:
                    label = '5+ NEE Paths'  # 5+ reflections = multiple NEE paths
                else:
                    label = f'{int(refl_count)} NEE Paths'  # Multiple NEE paths
                
                scatter = ax_main.scatter(
                    delays_ns[mask], received_powers[mask],
                    color=color, s=size, alpha=alpha, edgecolors='white', linewidth=0.3,
                    label=label, zorder=10-refl_count  # LoS on top
                )
                scatter_handles.append(scatter)
            
            # Professional styling for main plot
            ax_main.set_xlabel('Propagation Delay (ns)', fontsize=12, fontweight='bold')
            ax_main.set_ylabel('Received Power (W)', fontsize=12, fontweight='bold')  
            ax_main.set_title('VLC Channel: Power vs Delay Analysis\n(Colored by Reflection Count)', 
                            fontsize=14, fontweight='bold', pad=20)
            ax_main.set_yscale('log')
            
            # Enhanced grid
            ax_main.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
            ax_main.set_facecolor('#FAFAFA')
            
            # Professional legend in dedicated panel
            ax_legend.axis('off')
            legend_elements = []
            
            for refl_count in sorted(unique_reflections):
                if refl_count >= 5 and any(rc >= 5 for rc in unique_reflections if rc != refl_count):
                    continue  # Skip individual 5+ entries, use combined
                    
                color = reflection_colors.get(refl_count, (0.5, 0.5, 0.5, 1.0))
                size = 6  # Consistent size for legend
                
                if refl_count == 0:
                    label = 'LoS Path'  # 0 reflections = LoS theoretical calculation
                elif refl_count == 1:
                    label = '1 NEE Path'  # 1 reflection = NEE path
                elif refl_count >= 5:
                    label = '5+ NEE Paths'  # 5+ reflections = multiple NEE paths
                else:
                    label = f'{int(refl_count)} NEE Paths'  # Multiple NEE paths
                
                legend_elements.append(plt.scatter([], [], color=color, s=size*10, alpha=0.8, 
                                                 edgecolors='white', linewidth=0.5, label=label))
            
            ax_legend.legend(handles=legend_elements, loc='center', frameon=True, 
                           fancybox=True, shadow=True, fontsize=9, title='Path Types',
                           title_fontsize=10)
            
            # Enhanced statistics panel
            ax_stats.axis('off')
            
            # Calculate LoS/NEE statistics (prefer IsNEEPath==1 when available)
            if 'IsNEEPath' in data:
                try:
                    nee_mask = (data['IsNEEPath'] == 1)
                    los_mask = ~nee_mask
                except Exception:
                    los_mask = reflection_counts == 0
                    nee_mask = reflection_counts > 0
            else:
                los_mask = reflection_counts == 0
                nee_mask = reflection_counts > 0
            
            los_power = np.sum(received_powers[los_mask]) if np.any(los_mask) else 0
            nee_power = np.sum(received_powers[nee_mask]) if np.any(nee_mask) else 0
            total_power = los_power + nee_power
            
            los_percentage = (los_power / total_power * 100) if total_power > 0 else 0
            nee_percentage = (nee_power / total_power * 100) if total_power > 0 else 0
            
            max_reflections = int(np.max(reflection_counts)) if len(reflection_counts) > 0 else 0
            
            # Create professional statistics text
            stats_text = f'''CHANNEL ANALYSIS
            
Total Paths: {len(received_powers):,}
            
POWER DISTRIBUTION:
LoS Contribution: {los_percentage:.1f}%
NEE Contribution: {nee_percentage:.1f}%

PATH CHARACTERISTICS:
Max Reflections: {max_reflections}
LoS Paths: {np.sum(los_mask):,}
NEE Paths: {np.sum(nee_mask):,}

DELAY SPREAD:
Min Delay: {np.min(delays_ns):.2f} ns
Max Delay: {np.max(delays_ns):.2f} ns
RMS Spread: {np.std(delays_ns):.2f} ns

POWER RANGE:
Min: {np.min(received_powers):.2e} W
Max: {np.max(received_powers):.2e} W
Dynamic Range: {np.max(received_powers)/np.min(received_powers):.1e}'''
            
            ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes,
                         fontsize=9, verticalalignment='top', fontfamily='monospace',
                         bbox=dict(boxstyle="round,pad=0.8", facecolor='lightblue', 
                                 alpha=0.1, edgecolor='navy', linewidth=1))
            
            # Add a subtle background pattern for LoS vs NEE regions
            if np.any(los_mask) and np.any(nee_mask):
                los_delay_max = np.max(delays_ns[los_mask]) if np.any(los_mask) else 0
                ax_main.axvspan(0, los_delay_max * 1.1, alpha=0.05, color='red', 
                               label='_nolegend_', zorder=0)
            
            # Add reflection count colorbar below the main plot
            ax_colorbar = plt.subplot2grid((4, 4), (3, 0), colspan=3)
            
            # Create reflection count colorbar
            refl_norm = plt.Normalize(vmin=0, vmax=max_reflections)
            refl_sm = plt.cm.ScalarMappable(cmap=colormap, norm=refl_norm)
            refl_sm.set_array([])
            
            cbar = plt.colorbar(refl_sm, cax=ax_colorbar, orientation='horizontal')
            cbar.set_label('Reflection Count', fontsize=10, fontweight='bold')
            cbar.set_ticks(range(0, max_reflections + 1))
            cbar.set_ticklabels([str(i) for i in range(0, max_reflections + 1)])
            
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Save plot
            saved_paths = engine.save_figure(fig, output_path, config.save_formats)
            engine.cleanup(fig)
            
            return PlotResult(
                success=True,
                output_paths=saved_paths,
                data_points=len(received_powers)
            )
            
        except Exception as e:
            logger.error(f"Failed to generate enhanced power-delay plot: {e}")
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=str(e)
            )

    def _generate_reflection_statistics(self, data: Dict[str, Any], config: PlotConfig,
                                      output_path: Path) -> PlotResult:
        """Generate comprehensive reflection statistics visualization"""
        try:
            # Extract necessary data
            received_powers = np.asarray(data.get('received_powers', []))
            reflection_counts = np.asarray(data.get('ReflectionCount', []))

            if len(received_powers) == 0 or len(reflection_counts) == 0:
                return PlotResult(
                    success=False,
                    output_paths=[],
                    error_message="No reflection data available for statistics"
                )

            if not self.rendering_engine:
                from ..engines.matplotlib_engine import MatplotlibEngine
                engine = MatplotlibEngine()
            else:
                engine = self.rendering_engine

            # Set professional style
            plt.style.use('seaborn-v0_8-whitegrid')

            # Create figure with custom layout
            fig = plt.figure(figsize=(16, 12), dpi=config.dpi, facecolor='white')

            # Define four quadrants layout
            ax_path_count = plt.subplot2grid((3, 3), (0, 0), colspan=1, rowspan=1)
            ax_power_pie = plt.subplot2grid((3, 3), (0, 1), colspan=1, rowspan=1)
            ax_power_bars = plt.subplot2grid((3, 3), (1, 0), colspan=1, rowspan=1)
            ax_cumulative = plt.subplot2grid((3, 3), (1, 1), colspan=1, rowspan=1)
            ax_stats = plt.subplot2grid((3, 3), (0, 2), colspan=1, rowspan=2)
            ax_detailed = plt.subplot2grid((3, 3), (2, 0), colspan=2, rowspan=1)

            # Process reflection data with intelligent grouping
            unique_reflections = np.unique(reflection_counts)
            max_reflections = int(np.max(reflection_counts))

            # Smart grouping: group 5+ reflections together
            grouped_reflections = []
            grouped_labels = []
            grouped_colors = []

            # Use professional color scheme
            import matplotlib.cm as cm
            colormap = cm.get_cmap('viridis')

            # Separate LOS and NEE data
            if 'IsNEEPath' in data:
                try:
                    nee_mask = (data['IsNEEPath'] == 1)
                    los_mask = ~nee_mask
                except Exception:
                    los_mask = reflection_counts == 0
                    nee_mask = reflection_counts > 0
            else:
                los_mask = reflection_counts == 0
                nee_mask = reflection_counts > 0

            # Calculate statistics for each reflection count
            reflection_stats = {}
            for refl in unique_reflections:
                if refl <= 4:
                    mask = reflection_counts == refl
                    grouped_reflections.append(refl)
                    if refl == 0:
                        grouped_labels.append('LoS (0 ref)')
                    else:
                        grouped_labels.append(f'{int(refl)} NEE')
                    reflection_stats[refl] = {
                        'count': np.sum(mask),
                        'power': np.sum(received_powers[mask]),
                        'avg_power': np.mean(received_powers[mask]) if np.sum(mask) > 0 else 0
                    }
                else:
                    # Group 5+ reflections
                    if '5+' not in reflection_stats:
                        reflection_stats['5+'] = {'count': 0, 'power': 0, 'avg_power': 0}
                    mask = reflection_counts == refl
                    reflection_stats['5+']['count'] += np.sum(mask)
                    reflection_stats['5+']['power'] += np.sum(received_powers[mask])

            # Handle 5+ group
            if '5+' in reflection_stats and reflection_stats['5+']['count'] > 0:
                reflection_stats['5+']['avg_power'] = reflection_stats['5+']['power'] / reflection_stats['5+']['count']
                grouped_reflections.append('5+')
                grouped_labels.append('5+ NEE')

            # Generate colors for each group
            n_groups = len(grouped_reflections)
            for i in range(n_groups):
                if grouped_reflections[i] == 0:
                    grouped_colors.append('#FF6B6B')  # Red for LoS
                elif grouped_reflections[i] == '5+':
                    grouped_colors.append('#4ECDC4')  # Teal for 5+
                else:
                    # Gradient for NEE
                    normalized = (i-1) / max(n_groups-2, 1) if n_groups > 2 else 0
                    grouped_colors.append(colormap(normalized))

            # Plot 1: Path count distribution (bar chart)
            counts = [reflection_stats[refl]['count'] for refl in grouped_reflections]
            bars1 = ax_path_count.bar(grouped_labels, counts, color=grouped_colors, alpha=0.8, edgecolor='white', linewidth=1)
            ax_path_count.set_title('Path Count Distribution', fontsize=14, fontweight='bold', pad=15)
            ax_path_count.set_ylabel('Number of Paths', fontsize=12)
            ax_path_count.tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for bar, count in zip(bars1, counts):
                height = bar.get_height()
                ax_path_count.text(bar.get_x() + bar.get_width()/2., height,
                                  f'{count:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

            # Plot 2: Power contribution pie chart
            powers = [reflection_stats[refl]['power'] for refl in grouped_reflections]
            total_power = sum(powers)
            percentages = [p/total_power*100 for p in powers]

            wedges, texts, autotexts = ax_power_pie.pie(powers, labels=grouped_labels, colors=grouped_colors,
                                                       autopct='%1.1f%%', startangle=90, textprops={'fontsize': 10})
            ax_power_pie.set_title('Power Contribution', fontsize=14, fontweight='bold', pad=15)

            # Enhance pie chart text
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')

            # Plot 3: Power contribution bars
            bars3 = ax_power_bars.bar(grouped_labels, powers, color=grouped_colors, alpha=0.8, edgecolor='white', linewidth=1)
            ax_power_bars.set_title('Power Contribution (Linear)', fontsize=14, fontweight='bold', pad=15)
            ax_power_bars.set_ylabel('Total Power (W)', fontsize=12)
            ax_power_bars.set_yscale('log')
            ax_power_bars.tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for bar, power in zip(bars3, powers):
                height = bar.get_height()
                ax_power_bars.text(bar.get_x() + bar.get_width()/2., height,
                                  f'{power:.2e}', ha='center', va='bottom', fontsize=9, rotation=90)

            # Plot 4: Cumulative power contribution
            cumulative_powers = np.cumsum(powers)
            cumulative_percentages = cumulative_powers / total_power * 100

            ax_cumulative.plot(grouped_labels, cumulative_percentages, marker='o', linewidth=3,
                              markersize=8, color='#2E86AB', markerfacecolor='white', markeredgewidth=2)
            ax_cumulative.set_title('Cumulative Power Contribution', fontsize=14, fontweight='bold', pad=15)
            ax_cumulative.set_ylabel('Cumulative Power (%)', fontsize=12)
            ax_cumulative.set_ylim(0, 100)
            ax_cumulative.tick_params(axis='x', rotation=45)
            ax_cumulative.grid(True, alpha=0.3, linestyle='--')

            # Add value labels on points
            for i, (label, pct) in enumerate(zip(grouped_labels, cumulative_percentages)):
                ax_cumulative.text(i, pct + 2, f'{pct:.1f}%', ha='center', va='bottom',
                                  fontsize=10, fontweight='bold')

            # Plot 5: Statistics table
            ax_stats.axis('off')

            # Calculate LOS vs NEE statistics
            los_power = np.sum(received_powers[los_mask]) if np.any(los_mask) else 0
            nee_power = np.sum(received_powers[nee_mask]) if np.any(nee_mask) else 0
            los_percentage = (los_power / total_power * 100) if total_power > 0 else 0
            nee_percentage = (nee_power / total_power * 100) if total_power > 0 else 0

            stats_text = f'''REFLECTION STATISTICS SUMMARY

OVERVIEW:
Total Paths: {len(received_powers):,}
Total Power: {total_power:.2e} W
Max Reflections: {max_reflections}

LOS vs NEE ANALYSIS:
LoS Paths: {np.sum(los_mask):,} ({np.sum(los_mask)/len(received_powers)*100:.1f}%)
NEE Paths: {np.sum(nee_mask):,} ({np.sum(nee_mask)/len(received_powers)*100:.1f}%)

LoS Power: {los_power:.2e} W ({los_percentage:.1f}%)
NEE Power: {nee_power:.2e} W ({nee_percentage:.1f}%)

DETAILED BREAKDOWN:'''

            for refl in grouped_reflections:
                stats = reflection_stats[refl]
                power_pct = stats['power'] / total_power * 100
                path_pct = stats['count'] / len(received_powers) * 100
                stats_text += f'''
{grouped_labels[grouped_reflections.index(refl)]}:
  Paths: {stats['count']:,} ({path_pct:.1f}%)
  Power: {stats['power']:.2e} W ({power_pct:.1f}%)
  Avg Power: {stats['avg_power']:.2e} W'''

            ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes,
                         fontsize=10, verticalalignment='top', fontfamily='monospace',
                         bbox=dict(boxstyle="round,pad=1.0", facecolor='lightblue',
                                 alpha=0.1, edgecolor='navy', linewidth=1))

            # Plot 6: Detailed comparison table
            ax_detailed.axis('off')

            # Create comparison table
            table_data = []
            headers = ['Reflection Type', 'Path Count', 'Path %', 'Total Power (W)', 'Power %', 'Avg Power (W)']

            for i, refl in enumerate(grouped_reflections):
                stats = reflection_stats[refl]
                power_pct = stats['power'] / total_power * 100
                path_pct = stats['count'] / len(received_powers) * 100

                table_data.append([
                    grouped_labels[i],
                    f"{stats['count']:,}",
                    f"{path_pct:.1f}%",
                    f"{stats['power']:.2e}",
                    f"{power_pct:.1f}%",
                    f"{stats['avg_power']:.2e}"
                ])

            # Create table
            table = ax_detailed.table(cellText=table_data, colLabels=headers, loc='center',
                                     cellLoc='center', colWidths=[0.2, 0.15, 0.1, 0.2, 0.1, 0.2])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)

            # Style the table
            for i in range(len(headers)):
                table[(0, i)].set_facecolor('#4472C4')
                table[(0, i)].set_text_props(weight='bold', color='white')

            for i in range(1, len(table_data) + 1):
                for j in range(len(headers)):
                    if i % 2 == 0:
                        table[(i, j)].set_facecolor('#F2F2F2')
                    table[(i, j)].set_text_props(fontsize=9)

            ax_detailed.set_title('Detailed Statistics Table', fontsize=14, fontweight='bold', pad=20)

            # Apply professional styling to all axes
            for ax in [ax_path_count, ax_power_pie, ax_power_bars, ax_cumulative]:
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                if ax != ax_power_pie:
                    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
                    ax.set_facecolor('#FAFAFA')

            # Add main title
            fig.suptitle('VLC Channel Reflection Statistics Analysis',
                        fontsize=18, fontweight='bold', y=0.95)

            plt.tight_layout(rect=[0, 0, 1, 0.92])

            # Save plot
            saved_paths = engine.save_figure(fig, output_path, config.save_formats)
            engine.cleanup(fig)

            return PlotResult(
                success=True,
                output_paths=saved_paths,
                data_points=len(received_powers)
            )

        except Exception as e:
            logger.error(f"Failed to generate reflection statistics plot: {e}")
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=str(e)
            )
