#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extreme Scale CIR Calculator Module
High-performance CIR calculation for million-scale path datasets

This module implements state-of-the-art optimization techniques:
- Stage 1: Core vectorization algorithms (10-50x speedup)
- Stage 2: Memory optimization and streaming (10x memory efficiency)
- Stage 3: Multi-layer parallel architecture (near-linear scaling)
- Stage 4: Native extensions (10-100x critical path acceleration)
- Stage 5: Intelligent caching and optimization (5-50x scenario-specific)

Target performance: 100,000+ paths/second processing capability

Author: AI Assistant
Date: 2025-01-06
"""

from .core_vectorized import VectorizedCIRCalculator
from .performance_monitor import PerformanceMonitor
from .memory_manager import (
    ChunkedDataProcessor, 
    MemoryMonitor, 
    DataTypeOptimizer,
    StreamingProcessor
)
from .streaming_calculator import StreamingVectorizedCIRCalculator
from .parallel_processor import MultiProcessCIRCalculator
from .simd_optimizer import SIMDOptimizedCalculator, get_simd_optimizer
from .async_pipeline import AsyncCIRProcessor, create_async_processor

__version__ = "3.0.0"  # Updated for Stage 3
__author__ = "AI Assistant"

__all__ = [
    "VectorizedCIRCalculator",
    "StreamingVectorizedCIRCalculator", 
    "MultiProcessCIRCalculator",
    "SIMDOptimizedCalculator",
    "AsyncCIRProcessor",
    "PerformanceMonitor",
    "ChunkedDataProcessor",
    "MemoryMonitor",
    "DataTypeOptimizer",
    "StreamingProcessor",
    "get_simd_optimizer",
    "create_async_processor",
]

# Performance targets for each stage
PERFORMANCE_TARGETS = {
    "stage1_vectorized": {
        "speedup_factor": 10,  # 10-50x
        "memory_increase_max": 0.2,  # <20%
        "accuracy_tolerance": 1e-10
    },
    "stage2_memory": {
        "max_memory_1m_paths": 16e9,  # <16GB for 1M paths
        "streaming_capability": True,
        "memory_stability": True
    },
    "stage3_parallel": {
        "parallel_efficiency_min": 0.90,  # >90%
        "cpu_utilization_target": 0.90,   # >90%
        "linear_scaling": True
    },
    "stage4_native": {
        "native_speedup_min": 10,  # 10-100x for critical paths
        "python_compatibility": True,
        "cross_platform": True
    },
    "stage5_intelligent": {
        "cache_hit_rate_target": 0.80,  # >80%
        "repeat_scenario_speedup": 5,    # 5-50x
        "auto_optimization": True
    }
}

# Overall system target
SYSTEM_TARGET = {
    "processing_rate_target": 100000,  # paths/second
    "total_speedup_target": 100,       # 100-1000x overall
    "memory_efficiency_gain": 10,      # 10x memory efficiency
    "accuracy_preservation": True      # Identical results to original
}

def get_performance_targets():
    """Get performance targets for optimization stages"""
    return PERFORMANCE_TARGETS.copy()

def get_system_target():
    """Get overall system performance target"""
    return SYSTEM_TARGET.copy()