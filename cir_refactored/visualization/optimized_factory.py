#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized Visualization Factory for CIR Calculator
High-performance plotting with parallel execution and smart sampling

This module integrates all optimization components to provide a drop-in
replacement for the existing visualization system while maintaining
exact visual compatibility.

Author: AI Assistant
Date: 2025-01-22
"""

import time
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
import multiprocessing as mp

# Import optimization components
from .core.parallel_engine import (
    ParallelVisualizationEngine, PlotTask, ParallelConfig,
    create_parallel_engine
)
from .utils.smart_sampler import SmartDataSampler, SamplingConfig, create_smart_sampler
from .engines.matplotlib_engine import MatplotlibEngine, RenderingOptions

# Import existing plotters
from .plotters.cir_plotter import CIRPlotter
from .plotters.relationship_plotter import RelationshipPlotter
from .core.base_plotter import PlotConfig

logger = logging.getLogger(__name__)

@dataclass
class OptimizedVisualizationConfig:
    """Configuration for optimized visualization system"""
    # Parallel execution
    enable_parallel: bool = True
    max_workers: int = 4

    # Data sampling
    enable_sampling: bool = True
    sampling_threshold: int = 50000
    target_sample_size: int = 20000

    # Rendering optimization
    fast_mode: bool = False
    memory_limit_mb: float = 2000.0
    timeout_seconds: float = 300.0

    # Style preservation
    preserve_exact_style: bool = True
    high_quality_output: bool = True

class OptimizedVisualizationFactory:
    """
    High-performance visualization factory with style preservation

    Provides a drop-in replacement for existing visualization generation
    with significant performance improvements through parallel execution
    and intelligent data sampling.
    """

    def __init__(self, config: Optional[OptimizedVisualizationConfig] = None):
        """
        Initialize optimized visualization factory

        Args:
            config: Optimization configuration
        """
        self.config = config or OptimizedVisualizationConfig()

        # Initialize components
        self._setup_parallel_engine()
        self._setup_data_sampler()
        self._setup_rendering_engine()
        self._setup_plotters()

        logger.info(f"Initialized optimized visualization factory "
                   f"(parallel: {self.config.enable_parallel}, "
                   f"sampling: {self.config.enable_sampling})")

    def _setup_parallel_engine(self):
        """Setup parallel execution engine"""
        parallel_config = ParallelConfig(
            max_workers=self.config.max_workers,
            enable_parallel=self.config.enable_parallel,
            enable_smart_sampling=self.config.enable_sampling,
            sampling_threshold=self.config.sampling_threshold,
            memory_limit_mb=self.config.memory_limit_mb,
            timeout_seconds=self.config.timeout_seconds
        )

        self.parallel_engine = ParallelVisualizationEngine(parallel_config)

    def _setup_data_sampler(self):
        """Setup intelligent data sampler"""
        sampling_config = SamplingConfig(
            method='stratified_systematic',
            target_size=self.config.target_sample_size,
            preserve_extremes=True,
            preserve_outliers=True,
            quality_threshold=0.95
        )

        self.data_sampler = SmartDataSampler(sampling_config)

    def _setup_rendering_engine(self):
        """Setup optimized rendering engine"""
        rendering_options = RenderingOptions(
            optimize_memory=True,
            high_quality=self.config.high_quality_output,
            fast_mode=self.config.fast_mode,
            max_memory_mb=self.config.memory_limit_mb,
            chunk_size=10000 if not self.config.fast_mode else 5000
        )

        self.rendering_engine = MatplotlibEngine(rendering_options)

    def _setup_plotters(self):
        """Initialize plotters with optimized engines"""
        # Note: Plotters will use their existing configuration to preserve style
        self.plotters = {
            'cir': CIRPlotter,
            'relationship': RelationshipPlotter
        }

    def generate_all_plots(self, data: Dict[str, Any],
                          analysis_name: str,
                          output_dir: Path) -> Dict[str, List[Path]]:
        """
        Generate all plots with optimal performance

        Args:
            data: Analysis data dictionary
            analysis_name: Name for the analysis
            output_dir: Output directory for plots

        Returns:
            Dictionary of plot_type -> list of output paths
        """
        start_time = time.time()

        # Determine which plots to generate based on data availability
        plot_tasks = self._create_plot_tasks(data, analysis_name, output_dir)

        if not plot_tasks:
            logger.warning("No plots could be generated with available data")
            return {}

        # Apply intelligent sampling if enabled and needed, but skip for specific plot types
        # that require high resolution (CIR and reflection statistics)
        processed_tasks = []
        sampling_applied = False

        for task in plot_tasks:
            # Skip sampling for CIR and reflection statistics plots
            if task.plot_type in ['impulse_response_combined', 'reflection_statistics']:
                processed_tasks.append(task)  # Use original data
            else:
                # Apply sampling for other plots if enabled
                if self.config.enable_sampling:
                    sampled_data, sampling_result = self.data_sampler.sample_data(task.data)
                    if sampling_result.compression_ratio < 1.0:
                        # Create new task with sampled data
                        sampled_task = PlotTask(
                            task_id=task.task_id,
                            plot_type=task.plot_type,
                            plotter_class=task.plotter_class,
                            data=sampled_data,
                            config=task.config,
                            output_path=task.output_path,
                            priority=task.priority
                        )
                        processed_tasks.append(sampled_task)
                        sampling_applied = True
                        logger.info(f"Applied intelligent sampling to {task.task_id}: "
                                   f"{sampling_result.original_size} -> {sampling_result.sampled_size} points "
                                   f"(quality: {sampling_result.quality_score:.3f})")
                    else:
                        processed_tasks.append(task)
                else:
                    processed_tasks.append(task)

        # Execute plots (parallel or sequential based on configuration)
        if self.config.enable_parallel and len(processed_tasks) > 1:
            results = self._execute_parallel_plots(processed_tasks)
        else:
            results = self._execute_sequential_plots(processed_tasks)

        # Organize results by plot type
        organized_results = self._organize_results(results)

        total_time = time.time() - start_time
        logger.info(f"Generated {len(processed_tasks)} plots in {total_time:.2f}s "
                   f"(sampling: {'Yes' if sampling_applied else 'No'}, "
                   f"parallel: {'Yes' if self.config.enable_parallel and len(processed_tasks) > 1 else 'No'})")

        return organized_results

    def _create_plot_tasks(self, data: Dict[str, Any],
                          analysis_name: str,
                          output_dir: Path) -> List[PlotTask]:
        """Create plot tasks based on available data"""
        tasks = []

        # Standard CIR plots
        if 'time_axis' in data and 'cir_discrete' in data:
            if data['time_axis'] is not None and data['cir_discrete'] is not None:
                config = PlotConfig(
                    title="Channel Impulse Response",
                    xlabel="Time Delay (ns)",
                    ylabel="Received Power (W)"
                )

                task = PlotTask(
                    task_id="cir_impulse_response",
                    plot_type="impulse_response_combined",
                    plotter_class=CIRPlotter,
                    data=data,
                    config=config,
                    output_path=output_dir / f"{analysis_name}_impulse_response_combined",
                    priority=1
                )
                tasks.append(task)

        # Angle-power relationship plots
        relationship_data_available = all(
            field in data and data[field] is not None
            for field in ['EmissionAngle_rad', 'ReceptionAngle_rad']
        )

        if relationship_data_available:
            # 3D scatter plot
            task_3d = PlotTask(
                task_id="angle_power_3d",
                plot_type="angle_power_3d",
                plotter_class=RelationshipPlotter,
                data=data,
                config=PlotConfig(title="Angle-Power Relationship (3D)"),
                output_path=output_dir / f"{analysis_name}_angle_power_3d",
                priority=2
            )
            tasks.append(task_3d)

            # Heatmap
            task_heatmap = PlotTask(
                task_id="angle_power_heatmap",
                plot_type="angle_power_heatmap",
                plotter_class=RelationshipPlotter,
                data=data,
                config=PlotConfig(title="Angle-Power Heatmap"),
                output_path=output_dir / f"{analysis_name}_angle_power_heatmap",
                priority=3
            )
            tasks.append(task_heatmap)

        # Power-delay scatter plot
        if 'propagation_delays' in data and 'received_powers' in data:
            if data['propagation_delays'] is not None and data['received_powers'] is not None:
                task_power_delay = PlotTask(
                    task_id="power_delay_scatter",
                    plot_type="power_delay",
                    plotter_class=RelationshipPlotter,
                    data=data,
                    config=PlotConfig(title="Power vs Delay"),
                    output_path=output_dir / f"{analysis_name}_power_delay",
                    priority=4
                )
                tasks.append(task_power_delay)

        # Reflection statistics plot
        if 'ReflectionCount' in data and 'received_powers' in data:
            if data['ReflectionCount'] is not None and data['received_powers'] is not None:
                task_reflection_stats = PlotTask(
                    task_id="reflection_statistics",
                    plot_type="reflection_statistics",
                    plotter_class=RelationshipPlotter,
                    data=data,
                    config=PlotConfig(title="Reflection Count Statistics"),
                    output_path=output_dir / f"{analysis_name}_reflection_statistics",
                    priority=3
                )
                tasks.append(task_reflection_stats)

        return tasks

    def _execute_parallel_plots(self, tasks: List[PlotTask]) -> Dict[str, Any]:
        """Execute plot tasks in parallel"""
        # Add tasks to parallel engine
        for task in tasks:
            self.parallel_engine.add_plot_task(task)

        # Execute in parallel
        return self.parallel_engine.execute_parallel()

    def _execute_sequential_plots(self, tasks: List[PlotTask]) -> Dict[str, Any]:
        """Execute plot tasks sequentially (fallback)"""
        results = {}

        for task in tasks:
            try:
                # Create plotter instance
                plotter = task.plotter_class()

                # Generate plot
                result = plotter.generate_plot(
                    plot_type=task.plot_type,
                    data=task.data,
                    config=task.config,
                    output_path=task.output_path
                )

                results[task.task_id] = result

            except Exception as e:
                logger.error(f"Sequential plot task {task.task_id} failed: {e}")
                results[task.task_id] = {
                    'success': False,
                    'error_message': str(e)
                }

        return results

    def _organize_results(self, results: Dict[str, Any]) -> Dict[str, List[Path]]:
        """Organize results by plot type"""
        organized = {}

        for task_id, result in results.items():
            # Extract plot type from task_id
            plot_type = task_id.replace('_', ' ').title()

            if hasattr(result, 'output_paths') and result.output_paths:
                organized[plot_type] = result.output_paths
            elif isinstance(result, dict) and 'output_paths' in result:
                organized[plot_type] = result['output_paths']
            else:
                # Handle legacy result format
                organized[plot_type] = []

        return organized

def create_optimized_visualization_factory(
    enable_parallel: bool = True,
    enable_sampling: bool = True,
    fast_mode: bool = False
) -> OptimizedVisualizationFactory:
    """
    Create an optimized visualization factory with default settings

    Args:
        enable_parallel: Enable parallel plot generation
        enable_sampling: Enable intelligent data sampling
        fast_mode: Trade some quality for speed

    Returns:
        Configured optimization factory
    """
    config = OptimizedVisualizationConfig(
        enable_parallel=enable_parallel,
        max_workers=min(4, mp.cpu_count()),
        enable_sampling=enable_sampling,
        fast_mode=fast_mode
    )

    return OptimizedVisualizationFactory(config)