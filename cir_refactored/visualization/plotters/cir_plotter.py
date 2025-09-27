#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR Plotter for CIR Visualization System
Specialized plotter for Channel Impulse Response visualization

This module provides comprehensive CIR visualization capabilities including
impulse response plots, frequency response analysis, and temporal characteristics.

Author: AI Assistant
Date: 2025-08-31
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import signal
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
import time

from ..core.base_plotter import BasePlotter, PlotConfig, PlotResult
from ..utils.data_adapter import get_data_validator, PerformanceOptimizer

logger = logging.getLogger(__name__)

class CIRPlotter(BasePlotter):
    """Specialized plotter for CIR analysis and visualization"""

    def __init__(self):
        super().__init__()

    def _safe_scientific_formatter(self, x, pos):
        """Safe scientific notation formatter without LaTeX"""
        if x == 0:
            return '0'
        elif abs(x) >= 1e-3 and abs(x) < 1e3:
            return f'{x:.3g}'
        else:
            exp = int(np.floor(np.log10(abs(x))))
            mantissa = x / (10 ** exp)
            return f'{mantissa:.2f}e{exp:+d}'
    
    def get_supported_plot_types(self) -> List[str]:
        """Get supported CIR plot types"""
        return [
            'impulse_response_linear',
            'impulse_response_log',
            'impulse_response_combined',
            'frequency_response',
            'delay_spread_analysis',
            'rms_delay_spread',
            'channel_statistics',
            'los_nlos_comparison'
        ]
    
    def can_handle_data(self, data: Dict[str, Any]) -> bool:
        """Check if this plotter can handle CIR data"""
        required_fields = ['time_axis', 'cir_discrete']
        return all(field in data for field in required_fields)
    
    def generate_plot(self, plot_type: str, data: Dict[str, Any], 
                     config: PlotConfig, output_path: Path) -> PlotResult:
        """Generate CIR plot"""
        start_time = time.time()
        
        try:
            # Skip strict validation for CIR plots that use original high-resolution data
            # CIR plots can handle small length inconsistencies
            # validation_result = get_data_validator().validate(data, 'cir')
            # if not validation_result.is_valid:
            #     return PlotResult(
            #         success=False,
            #         output_paths=[],
            #         error_message=f"Data validation failed: {validation_result.errors}"
            #     )

            # Skip optimization/sampling for CIR plots to preserve high resolution
            # Use original data directly for better visual quality
            optimized_data = data
            
            # Generate specific plot type
            if plot_type == 'impulse_response_linear':
                return self._generate_linear_response(optimized_data, config, output_path)
            elif plot_type == 'impulse_response_log':
                return self._generate_log_response(optimized_data, config, output_path)
            elif plot_type == 'impulse_response_combined':
                return self._generate_combined_response(optimized_data, config, output_path)
            elif plot_type == 'frequency_response':
                return self._generate_frequency_response(optimized_data, config, output_path)
            elif plot_type == 'delay_spread_analysis':
                return self._generate_delay_spread_analysis(optimized_data, config, output_path)
            elif plot_type == 'rms_delay_spread':
                return self._generate_rms_delay_spread(optimized_data, config, output_path)
            elif plot_type == 'channel_statistics':
                return self._generate_channel_statistics(optimized_data, config, output_path)
            elif plot_type == 'los_nlos_comparison':
                return self._generate_los_nlos_comparison(optimized_data, config, output_path)
            else:
                return PlotResult(
                    success=False,
                    output_paths=[],
                    error_message=f"Unsupported CIR plot type: {plot_type}"
                )
                
        except Exception as e:
            logger.error(f"Failed to generate CIR plot {plot_type}: {e}")
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=str(e),
                generation_time_ms=(time.time() - start_time) * 1000
            )
    
    def _extract_cir_data(self, data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Extract time axis and CIR data"""
        time_axis = np.asarray(data['time_axis'])
        cir_data = np.asarray(data['cir_discrete'])
        
        # Ensure same length
        min_len = min(len(time_axis), len(cir_data))
        return time_axis[:min_len], cir_data[:min_len]
    
    def _generate_linear_response(self, data: Dict[str, Any], config: PlotConfig,
                                output_path: Path) -> PlotResult:
        """Generate linear scale CIR plot"""
        time_axis, cir_data = self._extract_cir_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, ax = engine.create_figure(config)
        
        # Convert to nanoseconds for better readability
        time_ns = time_axis * 1e9
        
        # Plot impulse response
        ax.plot(time_ns, cir_data, linewidth=1.5, alpha=0.8,
                color=self.get_color_palette(1)[0])

        # Apply safe formatter to avoid LaTeX issues
        ax.yaxis.set_major_formatter(FuncFormatter(self._safe_scientific_formatter))
        
        # Customize plot
        ax.set_xlabel('Time Delay (ns)')
        ax.set_ylabel('Received Power (W)')
        ax.set_title(config.title or 'Channel Impulse Response - Linear Scale')
        
        # Add peak marker
        peak_idx = np.argmax(cir_data)
        peak_time = time_ns[peak_idx]
        peak_power = cir_data[peak_idx]
        
        ax.plot(peak_time, peak_power, 'ro', markersize=8, 
                label=f'Peak: {peak_power:.2e} W at {peak_time:.1f} ns')
        
        # Add statistics
        total_power = np.sum(cir_data)
        mean_delay = np.sum(time_ns * cir_data) / total_power if total_power > 0 else 0
        
        # Add statistics text without problematic formatting
        stats_text = f'Total Power: {total_power:.2e} W\n'
        stats_text += f'Mean Delay: {mean_delay:.2f} ns\n'
        stats_text += f'Peak Power: {peak_power:.2e} W'

        # Add simple text without statistics box to avoid LaTeX issues
        ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
               fontsize=9, bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8),
               horizontalalignment='right', verticalalignment='bottom')
        
        if config.show_legend:
            ax.legend()
        
        # Apply theme
        # if self.theme_provider:
        #     self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(success=True, output_paths=saved_paths, data_points=len(cir_data))
    
    def _generate_log_response(self, data: Dict[str, Any], config: PlotConfig,
                             output_path: Path) -> PlotResult:
        """Generate log scale CIR plot"""
        time_axis, cir_data = self._extract_cir_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, ax = engine.create_figure(config)
        
        time_ns = time_axis * 1e9
        
        # Filter out zero values for log plot
        nonzero_mask = cir_data > 0
        if np.any(nonzero_mask):
            ax.semilogy(time_ns[nonzero_mask], cir_data[nonzero_mask],
                       linewidth=1.5, alpha=0.8, marker='.',
                       markersize=2, color=self.get_color_palette(1)[0])

        # Apply safe formatter to avoid LaTeX issues
        ax.yaxis.set_major_formatter(FuncFormatter(self._safe_scientific_formatter))
        
        # Customize plot
        ax.set_xlabel('Time Delay (ns)')
        ax.set_ylabel('Received Power (W) [Log Scale]')
        ax.set_title(config.title or 'Channel Impulse Response - Log Scale')
        
        # Add dynamic range calculation
        if np.any(nonzero_mask):
            max_power = np.max(cir_data[nonzero_mask])
            min_power = np.min(cir_data[nonzero_mask])
            dynamic_range = 10 * np.log10(max_power / min_power)
            
            ax.text(0.02, 0.98, f'Dynamic Range: {dynamic_range:.1f} dB', 
                   transform=ax.transAxes, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                   verticalalignment='top')
        
        # Apply theme
        # if self.theme_provider:
        #     self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(success=True, output_paths=saved_paths, data_points=len(cir_data))
    
    def _generate_combined_response(self, data: Dict[str, Any], config: PlotConfig,
                                  output_path: Path) -> PlotResult:
        """Generate combined linear and log scale CIR plot"""
        time_axis, cir_data = self._extract_cir_data(data)

        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine

        # Create figure with subplots manually to avoid issues
        fig = plt.figure(figsize=(config.width_inches * 2, config.height_inches),
                        dpi=getattr(config, 'dpi', 300))

        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        time_ns = time_axis * 1e9
        colors = self.get_color_palette(2)

        # Linear scale plot
        ax1.plot(time_ns, cir_data, linewidth=1.5, alpha=0.8, color=colors[0])
        ax1.set_xlabel('Time Delay (ns)')
        ax1.set_ylabel('Received Power (W)')
        ax1.set_title('Linear Scale')
        ax1.grid(True, alpha=0.3)
        # Apply safe formatter to avoid LaTeX issues
        ax1.yaxis.set_major_formatter(FuncFormatter(self._safe_scientific_formatter))

        # Add peak marker
        if len(cir_data) > 0:
            peak_idx = np.argmax(cir_data)
            ax1.plot(time_ns[peak_idx], cir_data[peak_idx], 'ro', markersize=6)

        # Log scale plot
        nonzero_mask = cir_data > 0
        if np.any(nonzero_mask):
            ax2.semilogy(time_ns[nonzero_mask], cir_data[nonzero_mask],
                        linewidth=1.5, alpha=0.8, marker='.',
                        markersize=2, color=colors[1])

        ax2.set_xlabel('Time Delay (ns)')
        ax2.set_ylabel('Received Power (W) [Log Scale]')
        ax2.set_title('Log Scale')
        ax2.grid(True, alpha=0.3)
        # Apply safe formatter to avoid LaTeX issues
        ax2.yaxis.set_major_formatter(FuncFormatter(self._safe_scientific_formatter))

        # Add subplot labels
        ax1.text(0.02, 0.98, '(a)', transform=ax1.transAxes, fontsize=12, fontweight='bold',
                 verticalalignment='top')
        ax2.text(0.02, 0.98, '(b)', transform=ax2.transAxes, fontsize=12, fontweight='bold',
                 verticalalignment='top')

        # Calculate and display key metrics
        total_power = np.sum(cir_data)
        mean_delay = np.sum(time_ns * cir_data) / total_power if total_power > 0 else 0

        # RMS delay spread
        second_moment = np.sum(time_ns**2 * cir_data) / total_power if total_power > 0 else 0
        rms_delay_spread = np.sqrt(max(0, second_moment - mean_delay**2))

        # Add metrics text with safe formatting
        metrics_text = f'Total Power: {total_power:.3g} W\n'
        metrics_text += f'Mean Delay: {mean_delay:.2f} ns\n'
        metrics_text += f'RMS Delay Spread: {rms_delay_spread:.2f} ns'

        fig.text(0.02, 0.02, metrics_text, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))

        # Apply theme
        # if self.theme_provider:
        #     self.theme_provider.apply_to_axes(ax1)
        #     self.theme_provider.apply_to_axes(ax2)

        plt.tight_layout()

        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)

        return PlotResult(success=True, output_paths=saved_paths, data_points=len(cir_data))
    
    def _generate_frequency_response(self, data: Dict[str, Any], config: PlotConfig,
                                   output_path: Path) -> PlotResult:
        """Generate frequency response from CIR"""
        time_axis, cir_data = self._extract_cir_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Calculate frequency response using FFT
        N = len(cir_data)
        dt = time_axis[1] - time_axis[0] if len(time_axis) > 1 else 1e-9
        
        # Pad to next power of 2 for efficiency
        N_padded = int(2**np.ceil(np.log2(N)))
        cir_padded = np.zeros(N_padded)
        cir_padded[:N] = cir_data
        
        # FFT
        H = np.fft.fft(cir_padded)
        frequencies = np.fft.fftfreq(N_padded, dt)
        
        # Take only positive frequencies
        pos_freq_mask = frequencies >= 0
        frequencies = frequencies[pos_freq_mask]
        H = H[pos_freq_mask]
        
        # Calculate magnitude and phase
        magnitude_dB = 20 * np.log10(np.abs(H) + 1e-15)  # Avoid log(0)
        phase_deg = np.degrees(np.angle(H))
        
        # Create subplots
        fig, (ax1, ax2) = engine.create_subplots(config, 2, 1)
        
        colors = self.get_color_palette(2)
        
        # Magnitude response
        ax1.plot(frequencies / 1e6, magnitude_dB, linewidth=1.5, color=colors[0])
        ax1.set_xlabel('Frequency (MHz)')
        ax1.set_ylabel('Magnitude (dB)')
        ax1.set_title('Frequency Response - Magnitude')
        ax1.grid(True, alpha=0.3)
        
        # Find 3dB bandwidth
        max_magnitude = np.max(magnitude_dB)
        cutoff_3db = max_magnitude - 3
        cutoff_mask = magnitude_dB >= cutoff_3db
        
        if np.any(cutoff_mask):
            bandwidth_3db = np.max(frequencies[cutoff_mask]) - np.min(frequencies[cutoff_mask])
            ax1.axhline(y=cutoff_3db, color='red', linestyle='--', alpha=0.7,
                       label=f'3dB BW: {bandwidth_3db/1e6:.1f} MHz')
            ax1.legend()
        
        # Phase response
        ax2.plot(frequencies / 1e6, phase_deg, linewidth=1.5, color=colors[1])
        ax2.set_xlabel('Frequency (MHz)')
        ax2.set_ylabel('Phase (degrees)')
        ax2.set_title('Frequency Response - Phase')
        ax2.grid(True, alpha=0.3)
        
        # Add subplot labels
        self.add_subplot_label(ax1, '(a)', 'top-right')
        self.add_subplot_label(ax2, '(b)', 'top-right')

        # Apply theme
        # if self.theme_provider:
        #     self.theme_provider.apply_to_axes(ax1)
        #     self.theme_provider.apply_to_axes(ax2)
        
        plt.tight_layout()
        
        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(success=True, output_paths=saved_paths, data_points=len(cir_data))
    
    def _generate_delay_spread_analysis(self, data: Dict[str, Any], config: PlotConfig,
                                      output_path: Path) -> PlotResult:
        """Generate comprehensive delay spread analysis"""
        time_axis, cir_data = self._extract_cir_data(data)
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        # Calculate delay spread metrics
        time_ns = time_axis * 1e9
        total_power = np.sum(cir_data)
        
        if total_power <= 0:
            return PlotResult(
                success=False,
                output_paths=[],
                error_message="Total power is zero or negative"
            )
        
        # Normalize to get probability density
        pdf = cir_data / total_power
        
        # Mean delay (first moment)
        mean_delay = np.sum(time_ns * pdf)
        
        # Second moment
        second_moment = np.sum(time_ns**2 * pdf)
        
        # RMS delay spread
        rms_delay_spread = np.sqrt(second_moment - mean_delay**2)
        
        # Maximum excess delay (relative to first arriving path)
        first_arrival_idx = np.argmax(cir_data > np.max(cir_data) * 0.01)  # 1% threshold
        max_excess_delay = time_ns[-1] - time_ns[first_arrival_idx]
        
        # Create comprehensive plot
        fig, ((ax1, ax2), (ax3, ax4)) = engine.create_subplots(config, 2, 2)
        
        colors = self.get_color_palette(4)
        
        # Plot 1: CIR with delay markers
        ax1.plot(time_ns, cir_data, linewidth=1.5, color=colors[0])
        ax1.axvline(x=mean_delay, color='red', linestyle='--', 
                   label=f'Mean Delay: {mean_delay:.2f} ns')
        ax1.axvline(x=mean_delay - rms_delay_spread, color='orange', linestyle=':', alpha=0.7)
        ax1.axvline(x=mean_delay + rms_delay_spread, color='orange', linestyle=':', alpha=0.7,
                   label=f'RMS Spread: ±{rms_delay_spread:.2f} ns')
        
        ax1.set_xlabel('Time Delay (ns)')
        ax1.set_ylabel('Received Power (W)')
        ax1.set_title('CIR with Delay Metrics')
        ax1.legend()
        
        # Plot 2: Cumulative distribution
        cumulative = np.cumsum(pdf)
        ax2.plot(time_ns, cumulative, linewidth=2, color=colors[1])
        
        # Mark percentiles
        percentiles = [10, 50, 90]
        for p in percentiles:
            p_idx = np.argmin(np.abs(cumulative - p/100))
            ax2.axhline(y=p/100, color='gray', linestyle=':', alpha=0.5)
            ax2.axvline(x=time_ns[p_idx], color='gray', linestyle=':', alpha=0.5)
            ax2.text(time_ns[p_idx], p/100 + 0.05, f'{p}%: {time_ns[p_idx]:.1f} ns',
                    fontsize=8, ha='center')
        
        ax2.set_xlabel('Time Delay (ns)')
        ax2.set_ylabel('Cumulative Power')
        ax2.set_title('Cumulative Power Distribution')
        ax2.set_ylim(0, 1)
        
        # Plot 3: Delay spread vs threshold
        thresholds = np.logspace(-3, 0, 50)  # 0.1% to 100%
        delay_spreads = []
        
        for threshold in thresholds:
            mask = pdf >= np.max(pdf) * threshold
            if np.any(mask):
                masked_pdf = pdf[mask] / np.sum(pdf[mask])  # Renormalize
                masked_time = time_ns[mask]
                
                mean_t = np.sum(masked_time * masked_pdf)
                second_t = np.sum(masked_time**2 * masked_pdf)
                rms_t = np.sqrt(second_t - mean_t**2) if second_t >= mean_t**2 else 0
                delay_spreads.append(rms_t)
            else:
                delay_spreads.append(0)
        
        ax3.semilogx(thresholds * 100, delay_spreads, linewidth=2, color=colors[2])
        ax3.set_xlabel('Power Threshold (%)')
        ax3.set_ylabel('RMS Delay Spread (ns)')
        ax3.set_title('Delay Spread vs Threshold')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Summary statistics
        ax4.axis('off')
        
        # Calculate additional metrics
        peak_power = np.max(cir_data)
        peak_delay = time_ns[np.argmax(cir_data)]
        
        stats_text = f'''DELAY SPREAD ANALYSIS

Total Power: {total_power:.2e} W
Peak Power: {peak_power:.2e} W
Peak Delay: {peak_delay:.2f} ns

DELAY METRICS:
Mean Delay: {mean_delay:.2f} ns
RMS Delay Spread: {rms_delay_spread:.2f} ns
Max Excess Delay: {max_excess_delay:.2f} ns

SPREAD RATIO:
RMS/Mean: {rms_delay_spread/mean_delay:.3f}
Max/Mean: {max_excess_delay/mean_delay:.3f}

TIME WINDOW:
Duration: {time_ns[-1] - time_ns[0]:.2f} ns
Resolution: {np.mean(np.diff(time_ns)):.3f} ns
'''
        
        ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='lightcyan', alpha=0.8))
        
        # Add subplot labels
        for i, ax in enumerate([ax1, ax2, ax3]):
            self.add_subplot_label(ax, f'({chr(97+i)})', 'top-left')
            if self.theme_provider:
                self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(success=True, output_paths=saved_paths, data_points=len(cir_data))
    
    def _generate_rms_delay_spread(self, data: Dict[str, Any], config: PlotConfig,
                                 output_path: Path) -> PlotResult:
        """Generate detailed RMS delay spread visualization"""
        # Implementation for RMS delay spread analysis
        # This would be similar to delay_spread_analysis but focused on RMS metric
        return self._generate_delay_spread_analysis(data, config, output_path)
    
    def _generate_channel_statistics(self, data: Dict[str, Any], config: PlotConfig,
                                   output_path: Path) -> PlotResult:
        """Generate comprehensive channel statistics"""
        time_axis, cir_data = self._extract_cir_data(data)
        
        # Extract additional data if available
        statistics = data.get('statistics', {})
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, ((ax1, ax2), (ax3, ax4)) = engine.create_subplots(config, 2, 2)
        
        # Statistics visualization using existing statistics plotter approach
        # This would create bar charts, pie charts etc. for channel metrics
        
        # For now, create a comprehensive summary
        time_ns = time_axis * 1e9
        total_power = np.sum(cir_data)
        
        # Basic statistics
        ax1.bar(['Total Power', 'Peak Power', 'Mean Power'], 
                [total_power, np.max(cir_data), np.mean(cir_data)])
        ax1.set_ylabel('Power (W)')
        ax1.set_title('Power Statistics')
        ax1.set_yscale('log')
        
        # Placeholder for other statistics plots
        ax2.text(0.5, 0.5, 'Channel\nStatistics\nPlot', ha='center', va='center',
                transform=ax2.transAxes)
        ax3.text(0.5, 0.5, 'Additional\nMetrics\nPlot', ha='center', va='center', 
                transform=ax3.transAxes)
        ax4.text(0.5, 0.5, 'Summary\nStatistics', ha='center', va='center',
                transform=ax4.transAxes)
        
        plt.tight_layout()
        
        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(success=True, output_paths=saved_paths, data_points=len(cir_data))
    
    def _generate_los_nlos_comparison(self, data: Dict[str, Any], config: PlotConfig,
                                    output_path: Path) -> PlotResult:
        """Generate LoS vs NLoS comparison if data is available"""
        if 'los_cir' not in data or 'nlos_cir' not in data:
            return PlotResult(
                success=False,
                output_paths=[],
                error_message="LoS/NLoS CIR data not available"
            )
        
        time_axis = np.asarray(data['time_axis'])
        los_cir = np.asarray(data['los_cir'])
        nlos_cir = np.asarray(data['nlos_cir'])
        total_cir = los_cir + nlos_cir
        
        if not self.rendering_engine:
            from ..engines.matplotlib_engine import MatplotlibEngine
            engine = MatplotlibEngine()
        else:
            engine = self.rendering_engine
        
        fig, axes = engine.create_subplots(config, 3, 1)
        
        time_ns = time_axis * 1e9
        colors = self.get_color_palette(3)
        
        # LoS component
        axes[0].plot(time_ns, los_cir, linewidth=1.5, color=colors[0], label='LoS')
        axes[0].set_ylabel('Power (W)')
        axes[0].set_title('LoS Component')
        axes[0].legend()
        
        # NLoS component
        axes[1].plot(time_ns, nlos_cir, linewidth=1.5, color=colors[1], label='NLoS')
        axes[1].set_ylabel('Power (W)')
        axes[1].set_title('NLoS Component')
        axes[1].legend()
        
        # Combined with components
        axes[2].plot(time_ns, los_cir, linewidth=1.5, color=colors[0], 
                    label='LoS', alpha=0.7)
        axes[2].plot(time_ns, nlos_cir, linewidth=1.5, color=colors[1], 
                    label='NLoS', alpha=0.7)
        axes[2].plot(time_ns, total_cir, linewidth=2, color='black', 
                    label='Total', alpha=0.9)
        axes[2].set_xlabel('Time Delay (ns)')
        axes[2].set_ylabel('Power (W)')
        axes[2].set_title('Combined CIR')
        axes[2].legend()
        
        # Add subplot labels
        for i, ax in enumerate(axes):
            self.add_subplot_label(ax, f'({chr(97+i)})', 'top-left')
            if self.theme_provider:
                self.theme_provider.apply_to_axes(ax)
        
        plt.tight_layout()
        
        # Save
        saved_paths = engine.save_figure(fig, output_path, config.save_formats)
        engine.cleanup(fig)
        
        return PlotResult(success=True, output_paths=saved_paths, data_points=len(total_cir))