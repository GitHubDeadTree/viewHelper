#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance Monitoring Module for Extreme Scale CIR Calculator
Real-time performance tracking, bottleneck analysis, and optimization suggestions

This module provides comprehensive performance monitoring capabilities:
- Real-time processing rate tracking
- Memory usage monitoring
- CPU utilization analysis
- Bottleneck identification
- Performance regression detection
- Optimization recommendations

Author: AI Assistant
Date: 2025-01-06
"""

import time
import psutil
import numpy as np
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from collections import deque
import threading
import json
from pathlib import Path

@dataclass
class PerformanceMetric:
    """Data structure for individual performance metrics"""
    timestamp: float
    operation: str
    duration_sec: float
    data_size: int
    processing_rate: float
    memory_usage_mb: float
    cpu_utilization: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'timestamp': self.timestamp,
            'operation': self.operation,
            'duration_sec': self.duration_sec,
            'data_size': self.data_size,
            'processing_rate': self.processing_rate,
            'memory_usage_mb': self.memory_usage_mb,
            'cpu_utilization': self.cpu_utilization
        }

class PerformanceMonitor:
    """
    Comprehensive performance monitoring system for CIR calculations
    """
    
    def __init__(self, history_size: int = 1000, enable_real_time: bool = True):
        """
        Initialize performance monitor
        
        Args:
            history_size: Maximum number of metrics to keep in history
            enable_real_time: Enable real-time monitoring thread
        """
        self.history_size = history_size
        self.enable_real_time = enable_real_time
        
        # Performance data storage
        self.metrics_history = deque(maxlen=history_size)
        self.operation_stats = {}
        
        # Real-time monitoring
        self.monitoring_active = False
        self.monitor_thread = None
        self.real_time_data = {
            'cpu_samples': deque(maxlen=100),
            'memory_samples': deque(maxlen=100),
            'timestamps': deque(maxlen=100)
        }
        
        # Performance baselines and targets
        self.performance_baselines = {}
        self.performance_targets = {
            'processing_rate_target': 100000,  # paths/second
            'memory_efficiency_target': 0.9,   # utilization ratio
            'cpu_efficiency_target': 0.9,      # utilization ratio
        }
        
        # System information
        self.system_info = self._gather_system_info()
        
        if enable_real_time:
            self.start_real_time_monitoring()
    
    def _gather_system_info(self) -> Dict[str, Any]:
        """Gather system information for performance context"""
        try:
            return {
                'cpu_count': psutil.cpu_count(),
                'memory_total_gb': psutil.virtual_memory().total / (1024**3),
                'python_version': f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            }
        except:
            return {}
    
    def start_real_time_monitoring(self):
        """Start real-time system resource monitoring"""
        if self.monitoring_active:
            return
        
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(target=self._monitor_resources, daemon=True)
        self.monitor_thread.start()
    
    def stop_real_time_monitoring(self):
        """Stop real-time monitoring"""
        self.monitoring_active = False
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=1.0)
    
    def _monitor_resources(self):
        """Background thread for real-time resource monitoring"""
        while self.monitoring_active:
            try:
                timestamp = time.time()
                cpu_percent = psutil.cpu_percent(interval=None)
                memory_info = psutil.virtual_memory()
                memory_mb = memory_info.used / (1024**2)
                
                self.real_time_data['timestamps'].append(timestamp)
                self.real_time_data['cpu_samples'].append(cpu_percent)
                self.real_time_data['memory_samples'].append(memory_mb)
                
            except Exception as e:
                print(f"Warning: Real-time monitoring error: {e}")
            
            time.sleep(0.5)  # Sample every 500ms
    
    def record_operation(self, operation_name: str, duration_sec: float, 
                        data_size: int) -> PerformanceMetric:
        """
        Record performance metric for an operation
        
        Args:
            operation_name: Name of the operation
            duration_sec: Time taken in seconds
            data_size: Amount of data processed
            
        Returns:
            PerformanceMetric object
        """
        timestamp = time.time()
        processing_rate = data_size / duration_sec if duration_sec > 0 else 0
        
        # Get current system resources
        try:
            memory_mb = psutil.virtual_memory().used / (1024**2)
            cpu_percent = psutil.cpu_percent(interval=None)
        except:
            memory_mb = 0
            cpu_percent = 0
        
        # Create metric
        metric = PerformanceMetric(
            timestamp=timestamp,
            operation=operation_name,
            duration_sec=duration_sec,
            data_size=data_size,
            processing_rate=processing_rate,
            memory_usage_mb=memory_mb,
            cpu_utilization=cpu_percent
        )
        
        # Store in history
        self.metrics_history.append(metric)
        
        # Update operation statistics
        if operation_name not in self.operation_stats:
            self.operation_stats[operation_name] = {
                'count': 0,
                'total_time': 0,
                'total_data': 0,
                'best_rate': 0,
                'worst_rate': float('inf'),
                'avg_rate': 0
            }
        
        stats = self.operation_stats[operation_name]
        stats['count'] += 1
        stats['total_time'] += duration_sec
        stats['total_data'] += data_size
        stats['best_rate'] = max(stats['best_rate'], processing_rate)
        stats['worst_rate'] = min(stats['worst_rate'], processing_rate)
        stats['avg_rate'] = stats['total_data'] / stats['total_time'] if stats['total_time'] > 0 else 0
        
        return metric
    
    def get_operation_summary(self, operation_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get performance summary for operations
        
        Args:
            operation_name: Specific operation to analyze (None for all)
            
        Returns:
            Performance summary dictionary
        """
        if operation_name:
            # Single operation summary
            if operation_name in self.operation_stats:
                return {
                    operation_name: self.operation_stats[operation_name].copy()
                }
            else:
                return {}
        else:
            # All operations summary
            return {
                'operations': self.operation_stats.copy(),
                'total_operations': len(self.metrics_history),
                'monitoring_duration_sec': self._get_monitoring_duration()
            }
    
    def _get_monitoring_duration(self) -> float:
        """Calculate total monitoring duration"""
        if len(self.metrics_history) < 2:
            return 0.0
        
        oldest = min(self.metrics_history, key=lambda x: x.timestamp)
        newest = max(self.metrics_history, key=lambda x: x.timestamp)
        
        return newest.timestamp - oldest.timestamp
    
    def analyze_performance_trends(self, operation_name: str, 
                                 window_size: int = 10) -> Dict[str, Any]:
        """
        Analyze performance trends for an operation
        
        Args:
            operation_name: Operation to analyze
            window_size: Size of rolling window for trend analysis
            
        Returns:
            Trend analysis results
        """
        # Filter metrics for the operation
        operation_metrics = [m for m in self.metrics_history if m.operation == operation_name]
        
        if len(operation_metrics) < window_size:
            return {"error": f"Insufficient data points for trend analysis (need {window_size}, have {len(operation_metrics)})"}
        
        # Sort by timestamp
        operation_metrics.sort(key=lambda x: x.timestamp)
        
        # Extract processing rates
        rates = [m.processing_rate for m in operation_metrics]
        
        # Calculate rolling averages
        rolling_averages = []
        for i in range(len(rates) - window_size + 1):
            window = rates[i:i + window_size]
            rolling_averages.append(np.mean(window))
        
        # Trend analysis
        if len(rolling_averages) >= 2:
            # Linear regression for trend
            x = np.arange(len(rolling_averages))
            coeffs = np.polyfit(x, rolling_averages, 1)
            trend_slope = coeffs[0]
            
            # Performance change
            recent_avg = np.mean(rolling_averages[-min(5, len(rolling_averages)):])
            early_avg = np.mean(rolling_averages[:min(5, len(rolling_averages))])
            
            performance_change = (recent_avg - early_avg) / early_avg if early_avg > 0 else 0
        else:
            trend_slope = 0
            performance_change = 0
        
        return {
            "operation": operation_name,
            "total_samples": len(operation_metrics),
            "window_size": window_size,
            "trend_slope_paths_per_sec_per_sample": trend_slope,
            "performance_change_percent": performance_change * 100,
            "current_average_rate": rolling_averages[-1] if rolling_averages else 0,
            "best_recent_rate": max(rolling_averages[-min(10, len(rolling_averages)):]) if rolling_averages else 0,
            "worst_recent_rate": min(rolling_averages[-min(10, len(rolling_averages)):]) if rolling_averages else 0,
            "trend_direction": "improving" if trend_slope > 0 else "declining" if trend_slope < 0 else "stable"
        }
    
    def detect_bottlenecks(self) -> Dict[str, Any]:
        """
        Detect performance bottlenecks based on collected metrics
        
        Returns:
            Bottleneck analysis results
        """
        bottlenecks = []
        
        # Analyze recent metrics
        recent_metrics = list(self.metrics_history)[-50:] if len(self.metrics_history) >= 50 else list(self.metrics_history)
        
        if len(recent_metrics) < 10:
            return {"warning": "Insufficient data for bottleneck detection"}
        
        # CPU bottleneck detection
        cpu_values = [m.cpu_utilization for m in recent_metrics]
        avg_cpu = np.mean(cpu_values)
        
        if avg_cpu > 95:
            bottlenecks.append({
                "type": "cpu",
                "severity": "high",
                "description": f"CPU utilization very high ({avg_cpu:.1f}%)",
                "recommendation": "Consider parallel processing or algorithm optimization"
            })
        elif avg_cpu > 80:
            bottlenecks.append({
                "type": "cpu",
                "severity": "medium", 
                "description": f"CPU utilization high ({avg_cpu:.1f}%)",
                "recommendation": "Monitor CPU usage and consider optimization"
            })
        
        # Memory bottleneck detection
        memory_values = [m.memory_usage_mb for m in recent_metrics]
        if memory_values:
            max_memory = max(memory_values)
            memory_growth = (memory_values[-1] - memory_values[0]) / memory_values[0] if memory_values[0] > 0 else 0
            
            if memory_growth > 0.5:  # 50% memory growth
                bottlenecks.append({
                    "type": "memory",
                    "severity": "high",
                    "description": f"Memory usage growing rapidly ({memory_growth*100:.1f}% increase)",
                    "recommendation": "Check for memory leaks or implement streaming processing"
                })
        
        # Processing rate bottleneck detection
        for operation, stats in self.operation_stats.items():
            if stats['count'] >= 5:  # Need minimum samples
                current_rate = stats['avg_rate']
                target_rate = self.performance_targets.get('processing_rate_target', 100000)
                
                if current_rate < target_rate * 0.1:  # Less than 10% of target
                    bottlenecks.append({
                        "type": "processing_rate",
                        "severity": "high",
                        "operation": operation,
                        "description": f"{operation} rate ({current_rate:.0f} paths/sec) far below target ({target_rate} paths/sec)",
                        "recommendation": "Consider vectorization or algorithm improvements"
                    })
        
        return {
            "timestamp": time.time(),
            "bottlenecks_detected": len(bottlenecks),
            "bottlenecks": bottlenecks,
            "system_status": "degraded" if len(bottlenecks) > 0 else "healthy"
        }
    
    def suggest_optimizations(self) -> List[Dict[str, str]]:
        """
        Suggest optimizations based on performance analysis
        
        Returns:
            List of optimization suggestions
        """
        suggestions = []
        
        # Analyze operation performance
        for operation, stats in self.operation_stats.items():
            if stats['count'] < 3:
                continue
                
            avg_rate = stats['avg_rate']
            target_rate = self.performance_targets.get('processing_rate_target', 100000)
            
            if avg_rate < target_rate * 0.5:
                suggestions.append({
                    "type": "algorithm_optimization",
                    "operation": operation,
                    "priority": "high",
                    "suggestion": f"Consider vectorizing {operation} - current rate {avg_rate:.0f} paths/sec is below target",
                    "expected_improvement": "5-50x speedup possible with vectorization"
                })
        
        # Memory optimization suggestions
        if len(self.real_time_data['memory_samples']) > 10:
            memory_usage = np.mean(list(self.real_time_data['memory_samples'])[-10:])
            system_memory = self.system_info.get('memory_total_gb', 8) * 1024  # MB
            
            if memory_usage > system_memory * 0.8:
                suggestions.append({
                    "type": "memory_optimization",
                    "priority": "medium",
                    "suggestion": f"Memory usage high ({memory_usage/1024:.1f}GB of {system_memory/1024:.1f}GB)",
                    "expected_improvement": "Implement streaming processing to reduce memory usage"
                })
        
        # Parallel processing suggestions
        cpu_count = self.system_info.get('cpu_count', 1)
        if cpu_count > 1:
            if len(self.real_time_data['cpu_samples']) > 10:
                cpu_usage = np.mean(list(self.real_time_data['cpu_samples'])[-10:])
                
                if cpu_usage < 50 and cpu_count >= 4:
                    suggestions.append({
                        "type": "parallel_processing",
                        "priority": "medium",
                        "suggestion": f"CPU usage low ({cpu_usage:.1f}%) with {cpu_count} cores available",
                        "expected_improvement": f"Implement parallel processing for up to {cpu_count}x speedup"
                    })
        
        return suggestions
    
    def generate_performance_report(self, include_raw_data: bool = False) -> Dict[str, Any]:
        """
        Generate comprehensive performance report
        
        Args:
            include_raw_data: Include raw metric data in report
            
        Returns:
            Comprehensive performance report
        """
        report = {
            "report_timestamp": time.time(),
            "report_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "monitoring_summary": {
                "total_operations_recorded": len(self.metrics_history),
                "monitoring_duration_sec": self._get_monitoring_duration(),
                "unique_operations": len(self.operation_stats),
                "system_info": self.system_info
            },
            "operation_performance": self.get_operation_summary(),
            "bottleneck_analysis": self.detect_bottlenecks(),
            "optimization_suggestions": self.suggest_optimizations()
        }
        
        # Add trend analysis for each operation
        trend_analysis = {}
        for operation in self.operation_stats.keys():
            trend_analysis[operation] = self.analyze_performance_trends(operation)
        
        report["trend_analysis"] = trend_analysis
        
        # Add performance benchmarks
        benchmarks = {}
        for operation, stats in self.operation_stats.items():
            if stats['count'] > 0:
                target_rate = self.performance_targets.get('processing_rate_target', 100000)
                benchmarks[operation] = {
                    "current_avg_rate": stats['avg_rate'],
                    "target_rate": target_rate,
                    "performance_ratio": stats['avg_rate'] / target_rate,
                    "performance_grade": self._calculate_performance_grade(stats['avg_rate'], target_rate)
                }
        
        report["performance_benchmarks"] = benchmarks
        
        if include_raw_data:
            report["raw_metrics"] = [metric.to_dict() for metric in self.metrics_history]
        
        return report
    
    def _calculate_performance_grade(self, current_rate: float, target_rate: float) -> str:
        """Calculate performance grade based on target achievement"""
        if current_rate >= target_rate:
            return "A+"
        elif current_rate >= target_rate * 0.8:
            return "A"
        elif current_rate >= target_rate * 0.6:
            return "B"
        elif current_rate >= target_rate * 0.4:
            return "C"
        elif current_rate >= target_rate * 0.2:
            return "D"
        else:
            return "F"
    
    def save_report(self, file_path: str, include_raw_data: bool = False):
        """
        Save performance report to file
        
        Args:
            file_path: Path to save the report
            include_raw_data: Include raw metric data
        """
        report = self.generate_performance_report(include_raw_data)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"Performance report saved to: {file_path}")
    
    def reset_metrics(self):
        """Reset all performance metrics"""
        self.metrics_history.clear()
        self.operation_stats.clear()
        self.real_time_data = {
            'cpu_samples': deque(maxlen=100),
            'memory_samples': deque(maxlen=100),
            'timestamps': deque(maxlen=100)
        }
        print("Performance metrics reset")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensure monitoring is stopped"""
        self.stop_real_time_monitoring()

# Convenience decorator for automatic performance monitoring
def monitor_performance(monitor: PerformanceMonitor, operation_name: str, 
                       data_size_func: Optional[Callable] = None):
    """
    Decorator for automatic performance monitoring of functions
    
    Args:
        monitor: PerformanceMonitor instance
        operation_name: Name for the operation
        data_size_func: Function to calculate data size from arguments
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            
            # Calculate data size
            if data_size_func:
                data_size = data_size_func(*args, **kwargs)
            elif hasattr(args[0], 'path_data') and args[0].path_data is not None:
                data_size = len(args[0].path_data)
            else:
                data_size = 1
            
            monitor.record_operation(operation_name, duration, data_size)
            
            return result
        return wrapper
    return decorator