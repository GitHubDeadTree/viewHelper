#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance Optimizer Module for CIR Calculator
Provides memory monitoring, caching strategies, and computation optimization

This module implements comprehensive performance optimization strategies including
memory usage monitoring, computation parallelization, caching mechanisms,
and performance profiling tools to achieve target performance improvements.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import psutil
import threading
import time
import gc
from typing import Dict, List, Tuple, Optional, Callable, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from functools import wraps, lru_cache
import multiprocessing as mp
import logging
import pickle
import hashlib
import json

logger = logging.getLogger(__name__)

@dataclass
class MemoryUsage:
    """Memory usage metrics"""
    current_mb: float
    peak_mb: float
    available_mb: float
    percent_used: float
    timestamp: float = field(default_factory=time.time)

@dataclass
class ComputationProfile:
    """Computation performance profile"""
    operation_name: str
    execution_time_ms: float
    memory_before_mb: float
    memory_after_mb: float
    memory_peak_mb: float
    data_size_mb: float
    throughput_items_per_sec: float

@dataclass
class CacheStatistics:
    """Cache performance statistics"""
    cache_name: str
    hit_count: int
    miss_count: int
    total_requests: int
    hit_ratio: float
    memory_usage_mb: float
    
    @property
    def efficiency(self) -> str:
        """Cache efficiency classification"""
        if self.hit_ratio >= 0.9:
            return "Excellent"
        elif self.hit_ratio >= 0.7:
            return "Good"
        elif self.hit_ratio >= 0.5:
            return "Fair"
        else:
            return "Poor"

@dataclass
class OptimizationReport:
    """Comprehensive optimization report"""
    memory_savings_percent: float
    speed_improvement_factor: float
    cache_efficiency: Dict[str, CacheStatistics]
    bottlenecks: List[str]
    recommendations: List[str]
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

class MemoryMonitor:
    """Real-time memory usage monitoring"""
    
    def __init__(self, sampling_interval: float = 0.1):
        """
        Initialize memory monitor
        
        Args:
            sampling_interval: Monitoring interval in seconds
        """
        self.sampling_interval = sampling_interval
        self.monitoring = False
        self.samples: List[MemoryUsage] = []
        self._monitor_thread: Optional[threading.Thread] = None
        self._process = psutil.Process()
    
    def start_monitoring(self):
        """Start memory monitoring in background thread"""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.samples.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop)
        self._monitor_thread.daemon = True
        self._monitor_thread.start()
    
    def stop_monitoring(self) -> List[MemoryUsage]:
        """Stop monitoring and return collected samples"""
        self.monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1.0)
        return self.samples.copy()
    
    def _monitor_loop(self):
        """Internal monitoring loop"""
        while self.monitoring:
            try:
                mem_info = self._process.memory_info()
                virtual_mem = psutil.virtual_memory()
                
                usage = MemoryUsage(
                    current_mb=mem_info.rss / 1024 / 1024,
                    peak_mb=getattr(mem_info, 'peak_wset', mem_info.rss) / 1024 / 1024,
                    available_mb=virtual_mem.available / 1024 / 1024,
                    percent_used=virtual_mem.percent
                )
                self.samples.append(usage)
                
                time.sleep(self.sampling_interval)
            except Exception as e:
                logger.error(f"Memory monitoring error: {e}")
                break
    
    def get_current_usage(self) -> MemoryUsage:
        """Get current memory usage"""
        mem_info = self._process.memory_info()
        virtual_mem = psutil.virtual_memory()
        
        return MemoryUsage(
            current_mb=mem_info.rss / 1024 / 1024,
            peak_mb=getattr(mem_info, 'peak_wset', mem_info.rss) / 1024 / 1024,
            available_mb=virtual_mem.available / 1024 / 1024,
            percent_used=virtual_mem.percent
        )
    
    def analyze_usage_pattern(self) -> Dict[str, float]:
        """Analyze memory usage patterns from samples"""
        if not self.samples:
            return {}
        
        current_values = [s.current_mb for s in self.samples]
        
        return {
            'mean_mb': np.mean(current_values),
            'std_mb': np.std(current_values),
            'min_mb': np.min(current_values),
            'max_mb': np.max(current_values),
            'growth_rate_mb_per_sec': (current_values[-1] - current_values[0]) / len(current_values) * (1.0 / self.sampling_interval) if len(current_values) > 1 else 0.0
        }

class AdaptiveCache:
    """Adaptive caching system with automatic size management"""
    
    def __init__(self, name: str, max_size_mb: float = 100.0, ttl_seconds: Optional[float] = None):
        """
        Initialize adaptive cache
        
        Args:
            name: Cache identifier
            max_size_mb: Maximum cache size in MB
            ttl_seconds: Time-to-live for cache entries
        """
        self.name = name
        self.max_size_mb = max_size_mb
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Tuple[Any, float, int]] = {}  # key -> (value, timestamp, size_bytes)
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()
    
    def _calculate_size(self, obj: Any) -> int:
        """Estimate object size in bytes"""
        try:
            return len(pickle.dumps(obj))
        except Exception:
            # Fallback estimation
            if isinstance(obj, np.ndarray):
                return obj.nbytes
            elif isinstance(obj, pd.DataFrame):
                return obj.memory_usage(deep=True).sum()
            elif isinstance(obj, (str, bytes)):
                return len(obj)
            else:
                return 1024  # Default estimate
    
    def _cleanup_expired(self):
        """Remove expired entries"""
        if not self.ttl_seconds:
            return
        
        current_time = time.time()
        expired_keys = []
        
        for key, (_, timestamp, _) in self._cache.items():
            if current_time - timestamp > self.ttl_seconds:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self._cache[key]
    
    def _enforce_size_limit(self):
        """Enforce cache size limit using LRU eviction"""
        total_size_bytes = sum(size for _, _, size in self._cache.values())
        max_size_bytes = self.max_size_mb * 1024 * 1024
        
        if total_size_bytes <= max_size_bytes:
            return
        
        # Sort by timestamp (LRU first)
        sorted_items = sorted(self._cache.items(), key=lambda x: x[1][1])
        
        while total_size_bytes > max_size_bytes and sorted_items:
            key, (_, _, size) = sorted_items.pop(0)
            del self._cache[key]
            total_size_bytes -= size
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        with self._lock:
            self._cleanup_expired()
            
            if key in self._cache:
                value, _, size = self._cache[key]
                # Update timestamp for LRU
                self._cache[key] = (value, time.time(), size)
                self._hits += 1
                return value
            else:
                self._misses += 1
                return None
    
    def put(self, key: str, value: Any):
        """Put value into cache"""
        with self._lock:
            size = self._calculate_size(value)
            self._cache[key] = (value, time.time(), size)
            self._enforce_size_limit()
    
    def clear(self):
        """Clear all cache entries"""
        with self._lock:
            self._cache.clear()
    
    def get_statistics(self) -> CacheStatistics:
        """Get cache statistics"""
        with self._lock:
            total_requests = self._hits + self._misses
            hit_ratio = self._hits / total_requests if total_requests > 0 else 0.0
            
            memory_usage_bytes = sum(size for _, _, size in self._cache.values())
            memory_usage_mb = memory_usage_bytes / 1024 / 1024
            
            return CacheStatistics(
                cache_name=self.name,
                hit_count=self._hits,
                miss_count=self._misses,
                total_requests=total_requests,
                hit_ratio=hit_ratio,
                memory_usage_mb=memory_usage_mb
            )

class ParallelizationManager:
    """Manages parallel computation strategies"""
    
    def __init__(self, max_workers: Optional[int] = None):
        """
        Initialize parallelization manager
        
        Args:
            max_workers: Maximum number of worker processes/threads
        """
        self.max_workers = max_workers or min(mp.cpu_count(), 8)
        self.optimal_chunk_size = 1000  # Will be tuned automatically
    
    def auto_tune_chunk_size(self, data_size: int, target_chunks: int = None) -> int:
        """
        Automatically determine optimal chunk size
        
        Args:
            data_size: Total size of data to process
            target_chunks: Target number of chunks (default: 2x workers)
            
        Returns:
            Optimal chunk size
        """
        if target_chunks is None:
            target_chunks = self.max_workers * 2
        
        chunk_size = max(1, data_size // target_chunks)
        
        # Ensure minimum efficiency threshold
        min_chunk_size = 100
        max_chunk_size = data_size // 2
        
        self.optimal_chunk_size = np.clip(chunk_size, min_chunk_size, max_chunk_size)
        return self.optimal_chunk_size
    
    def parallel_apply(self, func: Callable, data_chunks: List[Any], 
                      use_processes: bool = False) -> List[Any]:
        """
        Apply function to data chunks in parallel
        
        Args:
            func: Function to apply
            data_chunks: List of data chunks
            use_processes: Use processes instead of threads
            
        Returns:
            List of results
        """
        executor_class = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
        
        with executor_class(max_workers=self.max_workers) as executor:
            futures = [executor.submit(func, chunk) for chunk in data_chunks]
            results = []
            
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    logger.error(f"Parallel computation error: {e}")
                    results.append(None)
        
        return results
    
    def chunk_dataframe(self, df: pd.DataFrame, chunk_size: Optional[int] = None) -> List[pd.DataFrame]:
        """
        Split DataFrame into chunks for parallel processing
        
        Args:
            df: DataFrame to split
            chunk_size: Chunk size (auto-determined if None)
            
        Returns:
            List of DataFrame chunks
        """
        if chunk_size is None:
            chunk_size = self.auto_tune_chunk_size(len(df))
        
        chunks = []
        for i in range(0, len(df), chunk_size):
            chunk = df.iloc[i:i + chunk_size].copy()
            chunks.append(chunk)
        
        return chunks

def performance_profiler(operation_name: str = ""):
    """Decorator for profiling function performance"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            monitor = MemoryMonitor(sampling_interval=0.05)
            
            # Start monitoring
            memory_before = monitor.get_current_usage()
            monitor.start_monitoring()
            start_time = time.time()
            
            try:
                # Execute function
                result = func(*args, **kwargs)
                
                # Stop monitoring and collect metrics
                end_time = time.time()
                samples = monitor.stop_monitoring()
                memory_after = monitor.get_current_usage()
                
                # Calculate metrics
                execution_time_ms = (end_time - start_time) * 1000
                peak_memory = max([s.current_mb for s in samples]) if samples else memory_after.current_mb
                
                # Estimate data size (approximate)
                data_size_mb = 0
                if args:
                    for arg in args:
                        if isinstance(arg, (pd.DataFrame, np.ndarray)):
                            if hasattr(arg, 'memory_usage'):
                                data_size_mb += arg.memory_usage(deep=True).sum() / 1024 / 1024
                            elif hasattr(arg, 'nbytes'):
                                data_size_mb += arg.nbytes / 1024 / 1024
                
                # Calculate throughput (items processed per second)
                throughput = 0
                if args and hasattr(args[0], '__len__'):
                    try:
                        items_processed = len(args[0])
                        throughput = items_processed / (execution_time_ms / 1000) if execution_time_ms > 0 else 0
                    except:
                        pass
                
                # Create performance profile
                profile = ComputationProfile(
                    operation_name=operation_name or func.__name__,
                    execution_time_ms=execution_time_ms,
                    memory_before_mb=memory_before.current_mb,
                    memory_after_mb=memory_after.current_mb,
                    memory_peak_mb=peak_memory,
                    data_size_mb=data_size_mb,
                    throughput_items_per_sec=throughput
                )
                
                # Log profile information
                logger.info(f"Performance Profile - {profile.operation_name}: "
                           f"{profile.execution_time_ms:.1f}ms, "
                           f"Memory: {profile.memory_before_mb:.1f}→{profile.memory_after_mb:.1f}MB "
                           f"(peak: {profile.memory_peak_mb:.1f}MB), "
                           f"Throughput: {profile.throughput_items_per_sec:.0f} items/sec")
                
                return result
                
            except Exception as e:
                monitor.stop_monitoring()
                logger.error(f"Error in {operation_name or func.__name__}: {e}")
                raise
        
        return wrapper
    return decorator

class PerformanceOptimizer:
    """
    Comprehensive performance optimization system
    
    Provides memory monitoring, caching, parallelization, and performance analysis
    """
    
    def __init__(self):
        """Initialize performance optimizer"""
        self.memory_monitor = MemoryMonitor()
        self.caches: Dict[str, AdaptiveCache] = {}
        self.parallelization_manager = ParallelizationManager()
        self.performance_profiles: List[ComputationProfile] = []
        
        # Default caches
        self.create_cache("geometry", max_size_mb=50.0, ttl_seconds=3600)
        self.create_cache("calculations", max_size_mb=100.0, ttl_seconds=1800)
        self.create_cache("results", max_size_mb=200.0, ttl_seconds=7200)
    
    def create_cache(self, name: str, max_size_mb: float = 50.0, 
                    ttl_seconds: Optional[float] = None) -> AdaptiveCache:
        """
        Create named cache
        
        Args:
            name: Cache name
            max_size_mb: Maximum size in MB
            ttl_seconds: Time-to-live in seconds
            
        Returns:
            Created cache instance
        """
        cache = AdaptiveCache(name, max_size_mb, ttl_seconds)
        self.caches[name] = cache
        return cache
    
    def get_cache(self, name: str) -> Optional[AdaptiveCache]:
        """Get cache by name"""
        return self.caches.get(name)
    
    @performance_profiler("memory_optimization")
    def optimize_memory_usage(self, force_gc: bool = True) -> Dict[str, Any]:
        """
        Optimize memory usage through garbage collection and cache management
        
        Args:
            force_gc: Force garbage collection
            
        Returns:
            Memory optimization results
        """
        memory_before = self.memory_monitor.get_current_usage()
        
        # Force garbage collection if requested
        if force_gc:
            gc.collect()
        
        # Clean up caches
        total_cache_memory_before = sum(cache.get_statistics().memory_usage_mb 
                                      for cache in self.caches.values())
        
        # Remove least efficient cache entries
        for cache in self.caches.values():
            stats = cache.get_statistics()
            if stats.hit_ratio < 0.3 and stats.memory_usage_mb > 10:
                cache.clear()
        
        total_cache_memory_after = sum(cache.get_statistics().memory_usage_mb 
                                     for cache in self.caches.values())
        
        memory_after = self.memory_monitor.get_current_usage()
        
        return {
            'memory_freed_mb': memory_before.current_mb - memory_after.current_mb,
            'cache_memory_freed_mb': total_cache_memory_before - total_cache_memory_after,
            'memory_before_mb': memory_before.current_mb,
            'memory_after_mb': memory_after.current_mb
        }
    
    def generate_optimization_report(self) -> OptimizationReport:
        """Generate comprehensive optimization report"""
        
        # Calculate memory savings (if we have baseline)
        memory_savings = 0.0  # Would need baseline measurement
        
        # Calculate speed improvements (if we have baseline)
        speed_improvement = 1.0  # Would need baseline measurement
        
        # Collect cache efficiency
        cache_efficiency = {}
        for name, cache in self.caches.items():
            cache_efficiency[name] = cache.get_statistics()
        
        # Identify bottlenecks
        bottlenecks = []
        if self.performance_profiles:
            slow_operations = [p for p in self.performance_profiles 
                             if p.execution_time_ms > 1000]  # > 1 second
            bottlenecks = [f"{p.operation_name}: {p.execution_time_ms:.0f}ms" 
                          for p in slow_operations[:5]]
        
        # Generate recommendations
        recommendations = []
        
        # Memory recommendations
        current_usage = self.memory_monitor.get_current_usage()
        if current_usage.percent_used > 80:
            recommendations.append("High memory usage detected - consider increasing cache TTL or reducing data chunk sizes")
        
        # Cache recommendations
        for name, stats in cache_efficiency.items():
            if stats.hit_ratio < 0.5:
                recommendations.append(f"Cache '{name}' has low hit ratio ({stats.hit_ratio:.1%}) - consider tuning cache parameters")
        
        # Performance recommendations
        if bottlenecks:
            recommendations.append("Consider parallelizing slow operations or optimizing algorithms")
        
        return OptimizationReport(
            memory_savings_percent=memory_savings,
            speed_improvement_factor=speed_improvement,
            cache_efficiency=cache_efficiency,
            bottlenecks=bottlenecks,
            recommendations=recommendations
        )
    
    def benchmark_operation(self, func: Callable, data: Any, iterations: int = 3) -> Dict[str, float]:
        """
        Benchmark operation performance
        
        Args:
            func: Function to benchmark
            data: Test data
            iterations: Number of iterations
            
        Returns:
            Benchmark results
        """
        times = []
        memory_usages = []
        
        for _ in range(iterations):
            memory_before = self.memory_monitor.get_current_usage()
            
            start_time = time.time()
            result = func(data)
            end_time = time.time()
            
            memory_after = self.memory_monitor.get_current_usage()
            
            times.append((end_time - start_time) * 1000)  # Convert to ms
            memory_usages.append(memory_after.current_mb - memory_before.current_mb)
        
        return {
            'mean_time_ms': np.mean(times),
            'std_time_ms': np.std(times),
            'min_time_ms': np.min(times),
            'max_time_ms': np.max(times),
            'mean_memory_delta_mb': np.mean(memory_usages),
            'max_memory_delta_mb': np.max(memory_usages)
        }
    
    def clear_all_caches(self):
        """Clear all caches"""
        for cache in self.caches.values():
            cache.clear()
    
    def get_system_statistics(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        memory_usage = self.memory_monitor.get_current_usage()
        
        cache_stats = {}
        for name, cache in self.caches.items():
            cache_stats[name] = cache.get_statistics()
        
        return {
            'memory_usage': memory_usage,
            'cache_statistics': cache_stats,
            'cpu_count': mp.cpu_count(),
            'max_workers': self.parallelization_manager.max_workers,
            'optimal_chunk_size': self.parallelization_manager.optimal_chunk_size
        }