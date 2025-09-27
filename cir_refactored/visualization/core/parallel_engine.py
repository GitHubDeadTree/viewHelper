#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parallel Visualization Engine for CIR Calculator
High-performance parallel plotting with style preservation

This module implements parallel plot generation while maintaining
exact visual compatibility with existing plots. Focuses purely on
performance optimization without changing plot appearance.

Author: AI Assistant
Date: 2025-01-22
"""

import asyncio
import concurrent.futures
import multiprocessing as mp
import threading
import time
import logging
import psutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class PlotTask:
    """Individual plot generation task"""
    task_id: str
    plot_type: str
    plotter_class: type
    data: Dict[str, Any]
    config: Any
    output_path: Path
    priority: int = 1
    estimated_time_ms: float = 0.0

    def __post_init__(self):
        """Estimate task complexity"""
        if isinstance(self.data, dict):
            # Estimate based on data size
            data_points = 0
            for key, value in self.data.items():
                if isinstance(value, (list, np.ndarray, pd.Series)):
                    data_points += len(value)
                elif isinstance(value, pd.DataFrame):
                    data_points += len(value)

            # Rough time estimation (ms)
            if self.plot_type in ['angle_power_3d', 'angle_power_heatmap']:
                self.estimated_time_ms = data_points * 0.1  # Complex plots
            else:
                self.estimated_time_ms = data_points * 0.05  # Simple plots

@dataclass
class PlotResult:
    """Result from plot generation task"""
    task_id: str
    success: bool
    output_paths: List[Path] = field(default_factory=list)
    error_message: str = ""
    execution_time_ms: float = 0.0
    memory_used_mb: float = 0.0

@dataclass
class ParallelConfig:
    """Configuration for parallel plotting"""
    max_workers: int = 4
    enable_parallel: bool = True
    enable_smart_sampling: bool = True
    sampling_threshold: int = 50000
    memory_limit_mb: float = 2000.0
    timeout_seconds: float = 300.0
    preserve_order: bool = False

    def __post_init__(self):
        """Validate and adjust configuration"""
        # Limit workers to available CPU cores
        max_cores = mp.cpu_count()
        if self.max_workers > max_cores:
            self.max_workers = max_cores
            logger.warning(f"Limited workers to available CPU cores: {max_cores}")

        # Ensure minimum values
        self.max_workers = max(1, self.max_workers)
        self.sampling_threshold = max(1000, self.sampling_threshold)
        self.memory_limit_mb = max(500.0, self.memory_limit_mb)

class MemoryMonitor:
    """Monitor memory usage during parallel plotting"""

    def __init__(self, limit_mb: float):
        self.limit_mb = limit_mb
        self.peak_usage_mb = 0.0
        self._monitoring = False
        self._monitor_thread = None

    def start_monitoring(self):
        """Start memory monitoring in background thread"""
        if self._monitoring:
            return

        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop_monitoring(self):
        """Stop memory monitoring"""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1.0)

    def _monitor_loop(self):
        """Background monitoring loop"""
        while self._monitoring:
            try:
                current_usage = self.get_current_usage_mb()
                self.peak_usage_mb = max(self.peak_usage_mb, current_usage)

                if current_usage > self.limit_mb:
                    logger.warning(f"Memory usage {current_usage:.1f}MB exceeds limit {self.limit_mb:.1f}MB")

                time.sleep(0.5)  # Check every 500ms
            except Exception as e:
                logger.error(f"Memory monitoring error: {e}")
                break

    def get_current_usage_mb(self) -> float:
        """Get current memory usage in MB"""
        try:
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except Exception:
            return 0.0

class TaskScheduler:
    """Intelligent task scheduling for optimal performance"""

    def __init__(self, config: ParallelConfig):
        self.config = config
        self.memory_monitor = MemoryMonitor(config.memory_limit_mb)

    def schedule_tasks(self, tasks: List[PlotTask]) -> List[List[PlotTask]]:
        """
        Schedule tasks into batches for optimal parallel execution

        Args:
            tasks: List of plot tasks

        Returns:
            List of task batches
        """
        if not self.config.enable_parallel or len(tasks) <= 1:
            return [[task] for task in tasks]

        # Sort tasks by estimated complexity (heaviest first)
        sorted_tasks = sorted(tasks, key=lambda t: t.estimated_time_ms, reverse=True)

        # Create balanced batches
        batches = [[] for _ in range(min(self.config.max_workers, len(tasks)))]
        batch_loads = [0.0] * len(batches)

        for task in sorted_tasks:
            # Find batch with minimum load
            min_batch_idx = batch_loads.index(min(batch_loads))
            batches[min_batch_idx].append(task)
            batch_loads[min_batch_idx] += task.estimated_time_ms

        # Filter out empty batches
        return [batch for batch in batches if batch]

class ParallelVisualizationEngine:
    """
    High-performance parallel visualization engine

    Generates multiple plots in parallel while preserving exact visual
    compatibility with existing matplotlib-based plots.
    """

    def __init__(self, config: Optional[ParallelConfig] = None):
        """
        Initialize parallel visualization engine

        Args:
            config: Parallel plotting configuration
        """
        self.config = config or ParallelConfig()
        self.scheduler = TaskScheduler(self.config)
        self.active_tasks: Dict[str, PlotTask] = {}
        self.completed_results: Dict[str, PlotResult] = {}

        logger.info(f"Initialized parallel engine with {self.config.max_workers} workers")

    def add_plot_task(self, task: PlotTask) -> None:
        """Add a plot task to the queue"""
        self.active_tasks[task.task_id] = task
        logger.debug(f"Added task: {task.task_id} ({task.plot_type})")

    def execute_parallel(self) -> Dict[str, PlotResult]:
        """
        Execute all queued tasks in parallel

        Returns:
            Dictionary of task_id -> PlotResult
        """
        if not self.active_tasks:
            logger.warning("No tasks to execute")
            return {}

        start_time = time.time()
        tasks = list(self.active_tasks.values())

        # Start memory monitoring
        self.scheduler.memory_monitor.start_monitoring()

        try:
            if self.config.enable_parallel and len(tasks) > 1:
                results = self._execute_parallel_batches(tasks)
            else:
                results = self._execute_sequential(tasks)

            total_time = (time.time() - start_time) * 1000
            peak_memory = self.scheduler.memory_monitor.peak_usage_mb

            logger.info(f"Completed {len(tasks)} plotting tasks in {total_time:.1f}ms "
                       f"(peak memory: {peak_memory:.1f}MB)")

            return results

        finally:
            self.scheduler.memory_monitor.stop_monitoring()
            self.active_tasks.clear()

    def _execute_parallel_batches(self, tasks: List[PlotTask]) -> Dict[str, PlotResult]:
        """Execute tasks in parallel batches"""
        batches = self.scheduler.schedule_tasks(tasks)
        all_results = {}

        logger.info(f"Executing {len(tasks)} tasks in {len(batches)} parallel batches")

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.config.max_workers,
            thread_name_prefix="PlotWorker"
        ) as executor:

            # Submit all batches
            future_to_batch = {}
            for batch_idx, batch in enumerate(batches):
                future = executor.submit(self._execute_batch, batch, batch_idx)
                future_to_batch[future] = batch

            # Collect results with timeout
            for future in concurrent.futures.as_completed(
                future_to_batch, timeout=self.config.timeout_seconds
            ):
                try:
                    batch_results = future.result()
                    all_results.update(batch_results)
                except Exception as e:
                    batch = future_to_batch[future]
                    logger.error(f"Batch execution failed: {e}")

                    # Create error results for failed batch
                    for task in batch:
                        all_results[task.task_id] = PlotResult(
                            task_id=task.task_id,
                            success=False,
                            error_message=f"Batch execution failed: {e}"
                        )

        return all_results

    def _execute_batch(self, batch: List[PlotTask], batch_idx: int) -> Dict[str, PlotResult]:
        """Execute a batch of tasks sequentially within one worker"""
        results = {}

        logger.debug(f"Worker {batch_idx} processing {len(batch)} tasks")

        for task in batch:
            try:
                result = self._execute_single_task(task)
                results[task.task_id] = result

                # Log progress
                if result.success:
                    logger.debug(f"Completed task {task.task_id} in {result.execution_time_ms:.1f}ms")
                else:
                    logger.warning(f"Task {task.task_id} failed: {result.error_message}")

            except Exception as e:
                logger.error(f"Task {task.task_id} crashed: {e}")
                results[task.task_id] = PlotResult(
                    task_id=task.task_id,
                    success=False,
                    error_message=f"Task crashed: {e}"
                )

        return results

    def _execute_sequential(self, tasks: List[PlotTask]) -> Dict[str, PlotResult]:
        """Execute tasks sequentially (fallback mode)"""
        results = {}

        logger.info("Executing tasks sequentially")

        for task in tasks:
            try:
                result = self._execute_single_task(task)
                results[task.task_id] = result
            except Exception as e:
                logger.error(f"Sequential task {task.task_id} failed: {e}")
                results[task.task_id] = PlotResult(
                    task_id=task.task_id,
                    success=False,
                    error_message=f"Sequential execution failed: {e}"
                )

        return results

    def _execute_single_task(self, task: PlotTask) -> PlotResult:
        """Execute a single plot task"""
        start_time = time.time()
        start_memory = self.scheduler.memory_monitor.get_current_usage_mb()

        try:
            # Create plotter instance
            plotter = task.plotter_class()

            # Validate plotter can handle data
            if not plotter.can_handle_data(task.data):
                return PlotResult(
                    task_id=task.task_id,
                    success=False,
                    error_message=f"Plotter {task.plotter_class.__name__} cannot handle provided data"
                )

            # Generate plot using original method to preserve style
            plot_result = plotter.generate_plot(
                plot_type=task.plot_type,
                data=task.data,
                config=task.config,
                output_path=task.output_path
            )

            execution_time = (time.time() - start_time) * 1000
            memory_used = self.scheduler.memory_monitor.get_current_usage_mb() - start_memory

            return PlotResult(
                task_id=task.task_id,
                success=plot_result.success,
                output_paths=plot_result.output_paths,
                error_message=plot_result.error_message,
                execution_time_ms=execution_time,
                memory_used_mb=memory_used
            )

        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return PlotResult(
                task_id=task.task_id,
                success=False,
                error_message=str(e),
                execution_time_ms=execution_time
            )

def create_parallel_engine(max_workers: Optional[int] = None,
                          enable_sampling: bool = True) -> ParallelVisualizationEngine:
    """
    Create a parallel visualization engine with default configuration

    Args:
        max_workers: Maximum number of parallel workers
        enable_sampling: Enable smart data sampling for large datasets

    Returns:
        Configured parallel visualization engine
    """
    config = ParallelConfig(
        max_workers=max_workers or min(4, mp.cpu_count()),
        enable_parallel=True,
        enable_smart_sampling=enable_sampling
    )

    return ParallelVisualizationEngine(config)