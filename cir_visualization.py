#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIR Visualization Module for Visible Light Communication
Separated visualization components for better maintainability

This module contains all visualization functionality including:
- CIR results plotting
- Evaluation results visualization
- Comprehensive analysis dashboards
- Statistical visualization components

Dependencies:
- matplotlib
- seaborn
- numpy
- pandas

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import warnings

# Set matplotlib to use a non-interactive backend for Windows compatibility
matplotlib.use('Agg')
warnings.filterwarnings('ignore')


class CIRVisualizer:
    """
    Visualization class for CIR analysis results
    Handles all plotting and visualization without calculation dependencies
    """

    def __init__(self):
        """
        Initialize the CIR visualizer
        """
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

    def create_cir_analysis_plots(self, calculator, save_path=None):
        """
        Create comprehensive visualization of CIR results

        Args:
            calculator: CIRCalculator instance with computed results
            save_path (str): Path to save the plots (optional)
        """
        if calculator.cir_discrete is None or calculator.time_axis is None:
            print("CIR not calculated yet. Running calculation...")
            calculator.calculate_cir_discrete()

        print("Creating visualizations...")

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))

        # 1. CIR Impulse Response (linear scale)
        ax1 = plt.subplot(3, 2, 1)
        time_ns = calculator.time_axis * 1e9  # Convert to nanoseconds
        plt.plot(time_ns, calculator.cir_discrete, 'b-', linewidth=1.5, alpha=0.8)
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W)')
        plt.title('Channel Impulse Response (CIR) - Linear Scale')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. CIR Impulse Response (log scale)
        ax2 = plt.subplot(3, 2, 2)
        # Only plot non-zero values for log scale
        nonzero_mask = calculator.cir_discrete > 0
        if np.any(nonzero_mask):
            plt.semilogy(time_ns[nonzero_mask], calculator.cir_discrete[nonzero_mask],
                        'r.-', linewidth=1.5, markersize=3, alpha=0.8)
        plt.xlabel('Time Delay (ns)')
        plt.ylabel('Received Power (W) [Log Scale]')
        plt.title('Channel Impulse Response (CIR) - Log Scale')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. Path Length Distribution
        ax3 = plt.subplot(3, 2, 3)
        plt.hist(calculator.path_data['PathLength_m'], bins=50, alpha=0.7, color='green')
        plt.xlabel('Path Length (m)')
        plt.ylabel('Number of Paths')
        plt.title('Distribution of Path Lengths')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Power vs Path Length
        ax4 = plt.subplot(3, 2, 4)
        received_powers = calculator.calculate_path_powers()
        plt.scatter(calculator.path_data['PathLength_m'], received_powers,
                   alpha=0.6, s=20, c=calculator.path_data['ReflectionCount'],
                   cmap='viridis')
        plt.xlabel('Path Length (m)')
        plt.ylabel('Received Power (W)')
        plt.title('Received Power vs Path Length')
        plt.colorbar(label='Reflection Count')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 5. Angle Analysis - Using 2D histogram for better visualization
        ax5 = plt.subplot(3, 2, 5)
        emission_deg = np.degrees(calculator.path_data['EmissionAngle_rad'])
        reception_deg = np.degrees(calculator.path_data['ReceptionAngle_rad'])

        # Create 2D histogram with power weighting
        try:
            # Use power-weighted 2D histogram
            hist, xedges, yedges = np.histogram2d(emission_deg, reception_deg,
                                                bins=[50, 50], weights=received_powers)

            # Mask zero values to avoid log issues
            hist_masked = np.ma.masked_where(hist <= 0, hist)

            # Create meshgrid for plotting
            X, Y = np.meshgrid(xedges[:-1], yedges[:-1])

            # Use log scale for better visualization of power distribution
            im = plt.pcolormesh(X, Y, hist_masked.T, cmap='hot',
                              norm=matplotlib.colors.LogNorm(vmin=hist_masked.min(),
                                                            vmax=hist_masked.max()))

            plt.xlabel('Emission Angle (degrees)')
            plt.ylabel('Reception Angle (degrees)')
            plt.title('Emission vs Reception Angles (Power-Weighted)')
            plt.colorbar(im, label='Received Power (W)')
            plt.grid(True, alpha=0.3)

        except (ValueError, RuntimeError) as e:
            # Fallback to improved scatter plot if histogram fails
            print(f"Warning: Using fallback scatter plot due to: {e}")

            # Use log-scaled colors and smaller, more transparent points
            nonzero_mask = received_powers > 0
            if np.any(nonzero_mask):
                scatter = plt.scatter(emission_deg[nonzero_mask], reception_deg[nonzero_mask],
                                    alpha=0.3, s=5, c=received_powers[nonzero_mask],
                                    cmap='hot', norm=matplotlib.colors.LogNorm())
                plt.colorbar(scatter, label='Received Power (W)')
            else:
                # If no valid powers, use simple scatter
                plt.scatter(emission_deg, reception_deg, alpha=0.5, s=5, c='blue')

            plt.xlabel('Emission Angle (degrees)')
            plt.ylabel('Reception Angle (degrees)')
            plt.title('Emission vs Reception Angles')
            plt.grid(True, alpha=0.3)

        # Add subplot number
        ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 6. Reflection Analysis
        ax6 = plt.subplot(3, 2, 6)
        reflection_counts = calculator.path_data['ReflectionCount'].values
        reflection_stats = []
        for ref_count in sorted(set(reflection_counts)):
            mask = reflection_counts == ref_count
            total_power = received_powers[mask].sum()
            reflection_stats.append((ref_count, len(received_powers[mask]), total_power))

        ref_counts, path_nums, total_powers = zip(*reflection_stats)
        x_pos = np.arange(len(ref_counts))

        bar1 = plt.bar(x_pos - 0.2, path_nums, 0.4, label='Number of Paths', alpha=0.7)
        ax6_twin = ax6.twinx()
        bar2 = ax6_twin.bar(x_pos + 0.2, total_powers, 0.4, label='Total Power (W)',
                           alpha=0.7, color='orange')

        ax6.set_xlabel('Number of Reflections')
        ax6.set_ylabel('Number of Paths')
        ax6_twin.set_ylabel('Total Received Power (W)')
        ax6.set_title('Path Statistics by Reflection Count')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(ref_counts)
        ax6.legend(loc='upper left')
        ax6_twin.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        # Add subplot number
        ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")

        plt.show()

    def create_evaluation_dashboard(self, evaluation_results, calculator, save_path=None):
        """
        Create comprehensive visualization of CIR evaluation results

        Args:
            evaluation_results (dict): Results from comprehensive evaluation
            calculator: CIRCalculator instance with computed results
            save_path (str): Path to save the plots (optional)
        """
        print("Creating evaluation visualizations...")

        # Create figure with subplots for evaluation results
        fig = plt.figure(figsize=(20, 16))

        # 1. Quality Score Dashboard (Top Left)
        ax1 = plt.subplot(4, 4, (1, 2))
        if 'quality_score' in evaluation_results:
            quality_score = evaluation_results['quality_score']

            # Create a gauge-like visualization
            categories = ['RMS Delay\nSpread', 'LOS Ratio', 'Coherence\nBandwidth', 'SNR']

            # Extract individual scores (assuming 25 points each)
            individual_scores = []

            # RMS delay spread score
            if 'temporal' in evaluation_results:
                rms_delay = evaluation_results['temporal'].get('rms_delay_spread_ns', 0)
                if rms_delay < 5.0:
                    individual_scores.append(25)
                elif rms_delay < 10.0:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # LOS ratio score
            if 'temporal' in evaluation_results:
                los_ratio = evaluation_results['temporal'].get('los_ratio', 0)
                if los_ratio > 0.7:
                    individual_scores.append(25)
                elif los_ratio > 0.5:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # Coherence bandwidth score
            if 'frequency' in evaluation_results:
                coherence_bw = evaluation_results['frequency'].get('coherence_bandwidth_MHz', 0)
                if coherence_bw > 100:
                    individual_scores.append(25)
                elif coherence_bw > 50:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # SNR score
            if 'link_budget' in evaluation_results:
                snr_db = evaluation_results['link_budget'].get('estimated_snr_db', 0)
                if snr_db > 20:
                    individual_scores.append(25)
                elif snr_db > 10:
                    individual_scores.append(15)
                else:
                    individual_scores.append(5)
            else:
                individual_scores.append(0)

            # Create bar chart
            colors = ['red' if score <= 5 else 'orange' if score <= 15 else 'green' for score in individual_scores]
            bars = ax1.bar(categories, individual_scores, color=colors, alpha=0.7)
            ax1.set_ylim(0, 25)
            ax1.set_ylabel('Score (0-25)')
            ax1.set_title(f'Quality Score Breakdown\nOverall: {quality_score}/100', fontsize=14, fontweight='bold')

            # Add score labels on bars
            for bar, score in zip(bars, individual_scores):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5, f'{score}',
                        ha='center', va='bottom', fontweight='bold')

            ax1.grid(True, alpha=0.3)
            # Add subplot number
            ax1.text(0.02, 0.02, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 2. Data Quality Validation (Top Right)
        ax2 = plt.subplot(4, 4, (3, 4))
        if 'data_quality' in evaluation_results:
            dq = evaluation_results['data_quality']

            # Create pie chart for data validity
            valid_paths = dq.get('valid_paths', 0)
            invalid_paths = dq.get('total_paths', 0) - valid_paths

            sizes = [valid_paths, invalid_paths]
            labels = ['Valid Paths', 'Invalid Paths']
            colors = ['lightgreen', 'lightcoral']

            if invalid_paths > 0:
                wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            else:
                wedges, texts, autotexts = ax2.pie([1], labels=['All Valid'], colors=['lightgreen'], autopct='%1.0f%%', startangle=90)

            ax2.set_title(f'Data Quality\n{valid_paths:,}/{dq.get("total_paths", 0):,} Paths Valid', fontweight='bold')
            # Add subplot number
            ax2.text(0.02, 0.02, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 3. Multipath Power Distribution (Second Row Left)
        ax3 = plt.subplot(4, 4, (5, 6))
        if 'multipath' in evaluation_results:
            mp = evaluation_results['multipath']
            bounce_groups = mp.get('bounce_groups', {})

            if bounce_groups:
                orders = sorted(bounce_groups.keys())
                power_ratios = [bounce_groups[order]['power_ratio'] * 100 for order in orders]
                path_counts = [bounce_groups[order]['count'] for order in orders]

                # Create bar chart for power distribution
                bars = ax3.bar([f'{order} bounces' for order in orders], power_ratios, alpha=0.7, color='skyblue')
                ax3.set_ylabel('Power Ratio (%)')
                ax3.set_title('Multipath Power Distribution', fontweight='bold')
                ax3.tick_params(axis='x', rotation=45)

                # Add count labels on bars
                for bar, count in zip(bars, path_counts):
                    height = bar.get_height()
                    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1, f'{count}',
                            ha='center', va='bottom', fontsize=8)

                ax3.grid(True, alpha=0.3)
                # Add subplot number
                ax3.text(0.02, 0.02, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 4. Angular Distribution (Second Row Right)
        ax4 = plt.subplot(4, 4, (7, 8))
        if 'angular' in evaluation_results:
            ang = evaluation_results['angular']

            # Create radar chart for angular characteristics
            angles = ['Emission\nSpread', 'Reception\nSpread', 'Lambertian\nCorrelation', 'Mean Emission\nAngle']
            values = [
                min(ang.get('emission_angle_spread_deg', 0) / 90 * 100, 100),  # Normalize to 90 degrees
                min(ang.get('reception_angle_spread_deg', 0) / 90 * 100, 100),
                ang.get('lambertian_correlation', 0) * 100,  # Convert to percentage
                min(ang.get('mean_emission_angle_deg', 0) / 45 * 100, 100)  # Normalize to 45 degrees
            ]

            # Create simple bar chart instead of radar for clarity
            bars = ax4.bar(range(len(angles)), values, color=['lightblue', 'lightgreen', 'orange', 'pink'], alpha=0.7)
            ax4.set_xticks(range(len(angles)))
            ax4.set_xticklabels(angles, rotation=45, ha='right')
            ax4.set_ylabel('Normalized Value (%)')
            ax4.set_title('Angular Distribution Metrics', fontweight='bold')
            ax4.set_ylim(0, 100)

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 1, f'{value:.1f}',
                        ha='center', va='bottom', fontsize=8)

            ax4.grid(True, alpha=0.3)
            # Add subplot number
            ax4.text(0.02, 0.02, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 5. Temporal Characteristics (Third Row Left)
        ax5 = plt.subplot(4, 4, (9, 10))
        if 'temporal' in evaluation_results and calculator.cir_discrete is not None:
            temp = evaluation_results['temporal']

            # Plot CIR with LOS identification
            time_ns = calculator.time_axis * 1e9
            ax5.plot(time_ns, calculator.cir_discrete, 'b-', linewidth=1.5, alpha=0.8, label='CIR')

            # Highlight LOS component
            if temp.get('los_power_W', 0) > 0:
                max_idx = np.argmax(calculator.cir_discrete)
                ax5.axvline(time_ns[max_idx], color='red', linestyle='--', linewidth=2, label='LOS Component')
                ax5.scatter(time_ns[max_idx], calculator.cir_discrete[max_idx], color='red', s=100, zorder=5)

            ax5.set_xlabel('Time Delay (ns)')
            ax5.set_ylabel('Received Power (W)')
            ax5.set_title(f'Temporal Analysis\nRMS Delay Spread: {temp.get("rms_delay_spread_ns", 0):.2f} ns', fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            # Add subplot number
            ax5.text(0.02, 0.02, '(e)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 6. Frequency Response (Third Row Right)
        ax6 = plt.subplot(4, 4, (11, 12))
        if 'frequency' in evaluation_results and calculator.cir_discrete is not None:
            freq_results = evaluation_results['frequency']

            # Calculate and plot frequency response
            freq_response = np.fft.fft(calculator.cir_discrete)
            freqs = np.fft.fftfreq(len(calculator.cir_discrete), freq_results.get('time_resolution_ns', 1) * 1e-9)

            # Only plot positive frequencies
            positive_mask = freqs >= 0
            freqs_mhz = freqs[positive_mask] / 1e6  # Convert to MHz
            magnitude_db = 20 * np.log10(np.abs(freq_response[positive_mask]) / np.max(np.abs(freq_response)))

            # Plot up to 1 GHz for visibility
            plot_mask = freqs_mhz <= 1000
            if np.any(plot_mask):
                ax6.plot(freqs_mhz[plot_mask], magnitude_db[plot_mask], 'g-', linewidth=1.5)

                # Mark -3dB bandwidth
                coherence_bw_mhz = freq_results.get('coherence_bandwidth_MHz', 0)
                if coherence_bw_mhz > 0 and coherence_bw_mhz < 1000:
                    ax6.axvline(coherence_bw_mhz, color='red', linestyle='--', linewidth=2,
                               label=f'Coherence BW: {coherence_bw_mhz:.1f} MHz')
                    ax6.axhline(-3, color='red', linestyle=':', alpha=0.5, label='-3dB Line')

                ax6.set_xlabel('Frequency (MHz)')
                ax6.set_ylabel('Magnitude (dB)')
                ax6.set_title('Frequency Response', fontweight='bold')
                ax6.legend()
                ax6.grid(True, alpha=0.3)
                ax6.set_ylim(-40, 5)
                # Add subplot number
                ax6.text(0.02, 0.02, '(f)', transform=ax6.transAxes, fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 7. Link Budget Analysis (Fourth Row Left)
        ax7 = plt.subplot(4, 4, (13, 14))
        if 'link_budget' in evaluation_results:
            lb = evaluation_results['link_budget']

            # Create performance metrics chart
            metrics = ['Path Loss\n(dB)', 'SNR\n(dB)', 'Capacity\n(Mbps)', 'Received\nPower (dBm)']

            # Convert values for visualization
            path_loss = lb.get('path_loss_db', 0)
            snr = lb.get('estimated_snr_db', 0)
            capacity = lb.get('estimated_channel_capacity_Mbps', 0)
            received_power_dbm = 10 * np.log10(lb.get('total_received_power_W', 1e-12) * 1000)  # Convert to dBm

            values = [path_loss, snr, capacity, received_power_dbm]
            colors = ['red', 'blue', 'green', 'orange']

            bars = ax7.bar(metrics, values, color=colors, alpha=0.7)
            ax7.set_title('Link Budget Metrics', fontweight='bold')
            ax7.set_ylabel('Value')

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                if height >= 0:
                    va = 'bottom'
                    y_pos = height + abs(height) * 0.01
                else:
                    va = 'top'
                    y_pos = height - abs(height) * 0.01

                ax7.text(bar.get_x() + bar.get_width()/2., y_pos, f'{value:.1f}',
                        ha='center', va=va, fontsize=8, fontweight='bold')

            ax7.grid(True, alpha=0.3)
            # Add subplot number
            ax7.text(0.02, 0.02, '(g)', transform=ax7.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        # 8. Summary Statistics (Fourth Row Right)
        ax8 = plt.subplot(4, 4, (15, 16))
        if 'summary' in evaluation_results:
            summary = evaluation_results['summary']

            # Create text summary
            ax8.axis('off')

            summary_text = f"""
EVALUATION SUMMARY

Total Paths: {summary.get('total_paths_collected', 0):,}
CIR Time Bins: {summary.get('cir_time_bins', 0):,}
Evaluation Time: {summary.get('evaluation_timestamp', 'N/A')}

QUALITY RATING:
"""

            quality_score = evaluation_results.get('quality_score', 0)
            if quality_score >= 80:
                rating = "EXCELLENT ⭐⭐⭐⭐⭐"
                color = 'green'
            elif quality_score >= 60:
                rating = "GOOD ⭐⭐⭐⭐"
                color = 'blue'
            elif quality_score >= 40:
                rating = "FAIR ⭐⭐⭐"
                color = 'orange'
            else:
                rating = "POOR ⭐⭐"
                color = 'red'

            summary_text += f"{rating}\nScore: {quality_score}/100"

            ax8.text(0.1, 0.9, summary_text, transform=ax8.transAxes, fontsize=12,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.8))

            # Add large quality score display
            ax8.text(0.5, 0.3, f"{quality_score}", transform=ax8.transAxes, fontsize=48,
                    horizontalalignment='center', verticalalignment='center',
                    color=color, fontweight='bold')

            ax8.text(0.5, 0.1, "/ 100", transform=ax8.transAxes, fontsize=24,
                    horizontalalignment='center', verticalalignment='center',
                    color='gray', fontweight='bold')
            # Add subplot number
            ax8.text(0.02, 0.02, '(h)', transform=ax8.transAxes, fontsize=14, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()

        # Save the plot if path is provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation plots saved to: {save_path}")

        plt.show()

    def create_custom_plot(self, data, plot_type, title="Custom Plot", save_path=None, **kwargs):
        """
        Create custom plots with flexible parameters
        
        Args:
            data: Data to plot
            plot_type (str): Type of plot ('line', 'scatter', 'histogram', 'bar')
            title (str): Plot title
            save_path (str): Path to save the plot (optional)
            **kwargs: Additional plotting parameters
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if plot_type == 'line':
            ax.plot(data, **kwargs)
        elif plot_type == 'scatter':
            x, y = data
            ax.scatter(x, y, **kwargs)
        elif plot_type == 'histogram':
            ax.hist(data, **kwargs)
        elif plot_type == 'bar':
            ax.bar(range(len(data)), data, **kwargs)
        else:
            raise ValueError(f"Unsupported plot type: {plot_type}")
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Custom plot saved to: {save_path}")
            
        plt.show()

    def create_comparison_plots(self, data_sets, labels, title="Comparison Plot", save_path=None):
        """
        Create comparison plots for multiple data sets
        
        Args:
            data_sets (list): List of data sets to compare
            labels (list): Labels for each data set
            title (str): Plot title
            save_path (str): Path to save the plot (optional)
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Line plot comparison
        for i, (data, label) in enumerate(zip(data_sets, labels)):
            ax1.plot(data, label=label, alpha=0.8)
        
        ax1.set_title(f"{title} - Line Comparison")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Histogram comparison
        for i, (data, label) in enumerate(zip(data_sets, labels)):
            ax2.hist(data, alpha=0.6, label=label, bins=30)
        
        ax2.set_title(f"{title} - Distribution Comparison")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plots saved to: {save_path}")
            
        plt.show()

    def close_all_figures(self):
        """
        Close all matplotlib figures to free memory
        """
        plt.close('all')
        print("All figures closed")