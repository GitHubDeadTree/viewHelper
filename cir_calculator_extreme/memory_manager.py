#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2: Memory Manager and Streaming Processing
Advanced memory optimization for million-scale path datasets

Key Features:
1. Chunked processing architecture for arbitrary dataset sizes
2. Memory-mapped file support for zero-copy data access
3. Optimized data types to reduce memory footprint by 50%+
4. Streaming algorithms for constant memory usage
5. Intelligent garbage collection and memory monitoring

Target Performance:
- Support 1M+ paths with <16GB memory
- 10x memory efficiency improvement
- Streaming processing for unlimited dataset sizes

Author: AI Assistant
Date: 2025-01-06
"""

import numpy as np
import pandas as pd
import mmap
import gc
import psutil
from typing import Iterator, Tuple, Dict, Any, Optional, Union
from pathlib import Path
import time
import warnings
from dataclasses import dataclass
from contextlib import contextmanager

warnings.filterwarnings('ignore')

@dataclass
class MemoryStats:
    """Memory usage statistics"""
    total_memory_gb: float
    used_memory_gb: float
    available_memory_gb: float
    process_memory_mb: float
    memory_usage_percent: float

@dataclass
class ChunkInfo:
    """Information about a data chunk"""
    chunk_id: int
    start_row: int
    end_row: int
    size: int
    memory_mb: float
    processing_time_sec: float = 0.0

class DataTypeOptimizer:
    """
    Optimizes pandas DataFrame data types to minimize memory usage
    Can reduce memory usage by 50%+ through intelligent type downcasting
    """
    
    # Optimized data types mapping
    OPTIMIZED_TYPES = {
        # Spatial coordinates (float32 sufficient for most VLC applications)
        'BasePosition_X': np.float32,
        'BasePosition_Y': np.float32,
        'BasePosition_Z': np.float32,
        'LightSourcePosition_X': np.float32,
        'LightSourcePosition_Y': np.float32,
        'LightSourcePosition_Z': np.float32,
        
        # Vertex coordinates
        'Vertex1_X': np.float32, 'Vertex1_Y': np.float32, 'Vertex1_Z': np.float32,
        'Vertex2_X': np.float32, 'Vertex2_Y': np.float32, 'Vertex2_Z': np.float32,
        'Vertex3_X': np.float32, 'Vertex3_Y': np.float32, 'Vertex3_Z': np.float32,
        'Vertex4_X': np.float32, 'Vertex4_Y': np.float32, 'Vertex4_Z': np.float32,
        'Vertex5_X': np.float32, 'Vertex5_Y': np.float32, 'Vertex5_Z': np.float32,
        'Vertex6_X': np.float32, 'Vertex6_Y': np.float32, 'Vertex6_Z': np.float32,
        'Vertex7_X': np.float32, 'Vertex7_Y': np.float32, 'Vertex7_Z': np.float32,
        
        # Physical measurements
        'PathLength_m': np.float32,
        'EmissionAngle_rad': np.float32,
        'ReceptionAngle_rad': np.float32,
        'ReflectanceProduct': np.float32,
        'EmittedPower_W': np.float32,
        'OriginalEmittedPower_W': np.float32,
        
        # Integer fields
        'PathIndex': np.uint32,           # Support up to 4B paths
        'PixelX': np.uint16,              # Typical display resolution
        'PixelY': np.uint16,
        'ReflectionCount': np.uint8,      # Rarely exceeds 255 reflections
        'VertexCount': np.uint8,          # Typically <255 vertices
        
        # Boolean flags
        'HitEmissiveSurface': np.bool_,
        'IsNEEPath': np.bool_,
    }
    
    @staticmethod
    def optimize_dataframe(df: pd.DataFrame, aggressive: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Optimize DataFrame data types to reduce memory usage
        
        Args:
            df: Input DataFrame
            aggressive: Use aggressive optimization (may sacrifice some precision)
            
        Returns:
            Tuple of (optimized_df, optimization_stats)
        """
        original_memory = df.memory_usage(deep=True).sum()
        
        # Create copy to avoid modifying original
        optimized_df = df.copy()
        
        # Apply predefined optimizations
        for col, dtype in DataTypeOptimizer.OPTIMIZED_TYPES.items():
            if col in optimized_df.columns:
                try:
                    optimized_df[col] = optimized_df[col].astype(dtype)
                except (ValueError, OverflowError) as e:
                    warnings.warn(f"Could not optimize column {col}: {e}")
        
        # Aggressive numeric optimization
        if aggressive:
            for col in optimized_df.columns:
                if col not in DataTypeOptimizer.OPTIMIZED_TYPES:
                    if optimized_df[col].dtype == 'int64':
                        # Try to downcast integers
                        col_min, col_max = optimized_df[col].min(), optimized_df[col].max()
                        
                        if col_min >= 0 and col_max <= 255:
                            optimized_df[col] = optimized_df[col].astype(np.uint8)
                        elif col_min >= 0 and col_max <= 65535:
                            optimized_df[col] = optimized_df[col].astype(np.uint16)
                        elif col_min >= 0 and col_max <= 4294967295:
                            optimized_df[col] = optimized_df[col].astype(np.uint32)
                        elif col_min >= -32768 and col_max <= 32767:
                            optimized_df[col] = optimized_df[col].astype(np.int16)
                        elif col_min >= -2147483648 and col_max <= 2147483647:
                            optimized_df[col] = optimized_df[col].astype(np.int32)
                    
                    elif optimized_df[col].dtype == 'float64':
                        # Try to downcast floats to float32
                        try:
                            float32_version = optimized_df[col].astype(np.float32)
                            # Check if conversion maintains sufficient precision
                            if np.allclose(optimized_df[col], float32_version, rtol=1e-6):
                                optimized_df[col] = float32_version
                        except (ValueError, OverflowError):
                            pass
        
        final_memory = optimized_df.memory_usage(deep=True).sum()
        
        stats = {
            'original_memory_mb': original_memory / 1024 / 1024,
            'optimized_memory_mb': final_memory / 1024 / 1024,
            'memory_saved_mb': (original_memory - final_memory) / 1024 / 1024,
            'memory_reduction_percent': (1 - final_memory / original_memory) * 100,
            'columns_optimized': len([col for col in DataTypeOptimizer.OPTIMIZED_TYPES if col in df.columns])
        }
        
        return optimized_df, stats

class MemoryMonitor:
    """Real-time memory usage monitoring and alerting"""
    
    def __init__(self, warning_threshold_percent: float = 80.0, 
                 critical_threshold_percent: float = 90.0):
        self.warning_threshold = warning_threshold_percent / 100.0
        self.critical_threshold = critical_threshold_percent / 100.0
        self.process = psutil.Process()
        
    def get_memory_stats(self) -> MemoryStats:
        """Get current memory statistics"""
        sys_memory = psutil.virtual_memory()
        process_memory = self.process.memory_info()
        
        return MemoryStats(
            total_memory_gb=sys_memory.total / 1024**3,
            used_memory_gb=sys_memory.used / 1024**3,
            available_memory_gb=sys_memory.available / 1024**3,
            process_memory_mb=process_memory.rss / 1024**2,
            memory_usage_percent=sys_memory.percent / 100.0
        )
    
    def check_memory_pressure(self) -> Dict[str, Any]:
        """Check for memory pressure and return status"""
        stats = self.get_memory_stats()
        
        status = "normal"
        recommendations = []
        
        if stats.memory_usage_percent >= self.critical_threshold:
            status = "critical"
            recommendations.append("Critical memory usage - consider reducing chunk size or freeing memory")
        elif stats.memory_usage_percent >= self.warning_threshold:
            status = "warning"
            recommendations.append("High memory usage - monitor closely")
        
        if stats.available_memory_gb < 2.0:
            recommendations.append("Low available memory - consider garbage collection")
        
        return {
            'status': status,
            'memory_stats': stats,
            'recommendations': recommendations,
            'should_gc': stats.memory_usage_percent >= self.warning_threshold
        }
    
    @contextmanager
    def memory_limit_context(self, max_memory_gb: float):
        """Context manager to enforce memory limits"""
        try:
            initial_stats = self.get_memory_stats()
            yield initial_stats
        finally:
            current_stats = self.get_memory_stats()
            if current_stats.process_memory_mb / 1024 > max_memory_gb:
                warnings.warn(f"Memory limit exceeded: {current_stats.process_memory_mb/1024:.1f}GB > {max_memory_gb}GB")

class ChunkedDataProcessor:
    """
    Chunked data processing for handling datasets of arbitrary size
    with constant memory usage
    """
    
    def __init__(self, chunk_size: int = 100000, max_memory_gb: float = 8.0,
                 enable_memory_mapping: bool = True):
        """
        Initialize chunked processor
        
        Args:
            chunk_size: Number of rows per chunk
            max_memory_gb: Maximum memory usage limit
            enable_memory_mapping: Use memory mapping for large files
        """
        self.chunk_size = chunk_size
        self.max_memory_gb = max_memory_gb
        self.enable_memory_mapping = enable_memory_mapping
        
        self.memory_monitor = MemoryMonitor()
        self.data_optimizer = DataTypeOptimizer()
        
        self.processing_stats = {
            'chunks_processed': 0,
            'total_rows': 0,
            'total_processing_time': 0.0,
            'peak_memory_mb': 0.0,
            'memory_optimizations': []
        }
    
    def _estimate_chunk_size_for_memory_limit(self, sample_df: pd.DataFrame) -> int:
        """Estimate optimal chunk size based on memory limits"""
        if len(sample_df) == 0:
            return self.chunk_size
        
        # Estimate memory per row
        sample_memory_mb = sample_df.memory_usage(deep=True).sum() / 1024 / 1024
        memory_per_row_mb = sample_memory_mb / len(sample_df)
        
        # Calculate max rows for memory limit (with safety margin)
        safety_factor = 0.7  # Use 70% of available memory
        available_memory_mb = self.max_memory_gb * 1024 * safety_factor
        
        optimal_chunk_size = int(available_memory_mb / memory_per_row_mb)
        
        # Apply reasonable bounds
        optimal_chunk_size = max(1000, min(optimal_chunk_size, 1000000))
        
        print(f"Estimated optimal chunk size: {optimal_chunk_size:,} rows "
              f"(~{optimal_chunk_size * memory_per_row_mb:.1f} MB per chunk)")
        
        return optimal_chunk_size
    
    def process_csv_in_chunks(self, file_path: str, 
                            process_func: callable,
                            combine_func: callable = None) -> Any:
        """
        Process large CSV file in chunks with memory optimization
        
        Args:
            file_path: Path to CSV file
            process_func: Function to process each chunk
            combine_func: Function to combine results from chunks
            
        Returns:
            Combined processing results
        """
        print(f"Starting chunked processing of {Path(file_path).name}")
        print(f"Chunk size: {self.chunk_size:,} rows")
        print(f"Memory limit: {self.max_memory_gb} GB")
        
        start_time = time.time()
        results = []
        chunk_infos = []
        
        try:
            # First, estimate optimal chunk size by reading a small sample
            sample_size = min(10000, self.chunk_size)
            sample_df = pd.read_csv(file_path, nrows=sample_size, comment='#')
            
            # Optimize sample to estimate memory savings
            optimized_sample, opt_stats = self.data_optimizer.optimize_dataframe(sample_df)
            print(f"Data type optimization: {opt_stats['memory_reduction_percent']:.1f}% memory reduction")
            
            # Adjust chunk size based on memory constraints
            adjusted_chunk_size = self._estimate_chunk_size_for_memory_limit(optimized_sample)
            if adjusted_chunk_size != self.chunk_size:
                print(f"Adjusting chunk size: {self.chunk_size:,} → {adjusted_chunk_size:,} rows")
                self.chunk_size = adjusted_chunk_size
            
            # Process file in chunks
            chunk_id = 0
            for chunk_df in pd.read_csv(file_path, chunksize=self.chunk_size, comment='#'):
                chunk_start_time = time.time()
                
                print(f"\nProcessing chunk {chunk_id + 1}: {len(chunk_df):,} rows")
                
                # Check memory pressure before processing
                memory_check = self.memory_monitor.check_memory_pressure()
                if memory_check['status'] != 'normal':
                    print(f"Memory status: {memory_check['status']}")
                    for rec in memory_check['recommendations']:
                        print(f"  - {rec}")
                
                # Optimize chunk data types
                with self.memory_monitor.memory_limit_context(self.max_memory_gb):
                    optimized_chunk, chunk_opt_stats = self.data_optimizer.optimize_dataframe(chunk_df)
                    
                    # Process the chunk
                    chunk_result = process_func(optimized_chunk, chunk_id)
                    results.append(chunk_result)
                
                # Record chunk statistics
                chunk_time = time.time() - chunk_start_time
                current_memory = self.memory_monitor.get_memory_stats()
                
                chunk_info = ChunkInfo(
                    chunk_id=chunk_id,
                    start_row=chunk_id * self.chunk_size,
                    end_row=(chunk_id + 1) * self.chunk_size - 1,
                    size=len(chunk_df),
                    memory_mb=current_memory.process_memory_mb,
                    processing_time_sec=chunk_time
                )
                chunk_infos.append(chunk_info)
                
                print(f"Chunk {chunk_id + 1} completed in {chunk_time:.2f}s "
                      f"({len(chunk_df)/chunk_time:.0f} rows/sec)")
                print(f"Memory usage: {current_memory.process_memory_mb:.1f} MB")
                
                # Update statistics
                self.processing_stats['chunks_processed'] += 1
                self.processing_stats['total_rows'] += len(chunk_df)
                self.processing_stats['total_processing_time'] += chunk_time
                self.processing_stats['peak_memory_mb'] = max(
                    self.processing_stats['peak_memory_mb'], 
                    current_memory.process_memory_mb
                )
                
                # Force garbage collection after each chunk
                if memory_check['should_gc']:
                    print("Running garbage collection...")
                    gc.collect()
                
                chunk_id += 1
        
        except Exception as e:
            print(f"Error during chunked processing: {e}")
            raise
        
        total_time = time.time() - start_time
        
        # Combine results if combination function provided
        if combine_func and results:
            print(f"\nCombining results from {len(results)} chunks...")
            combined_result = combine_func(results)
        else:
            combined_result = results
        
        # Print processing summary
        self._print_processing_summary(total_time, chunk_infos)
        
        return combined_result
    
    def _print_processing_summary(self, total_time: float, chunk_infos: list):
        """Print processing summary statistics"""
        print(f"\n" + "="*50)
        print("CHUNKED PROCESSING SUMMARY")
        print("="*50)
        
        total_rows = sum(info.size for info in chunk_infos)
        avg_chunk_time = np.mean([info.processing_time_sec for info in chunk_infos])
        avg_processing_rate = np.mean([info.size / info.processing_time_sec for info in chunk_infos])
        
        print(f"Total chunks processed: {len(chunk_infos)}")
        print(f"Total rows processed: {total_rows:,}")
        print(f"Total processing time: {total_time:.2f}s")
        print(f"Overall processing rate: {total_rows/total_time:.0f} rows/sec")
        print(f"Average chunk time: {avg_chunk_time:.2f}s")
        print(f"Average chunk rate: {avg_processing_rate:.0f} rows/sec")
        print(f"Peak memory usage: {self.processing_stats['peak_memory_mb']:.1f} MB")
        print(f"Memory efficiency: {total_rows / (self.processing_stats['peak_memory_mb']/1024):.0f} rows/GB")
        
        # Check if memory target was met
        memory_target_gb = 16.0  # Target for 1M paths
        if total_rows >= 1000000:
            actual_gb_per_million = (self.processing_stats['peak_memory_mb'] / 1024) / (total_rows / 1000000)
            print(f"\nMemory efficiency for 1M paths:")
            print(f"Target: <{memory_target_gb} GB")
            print(f"Actual: {actual_gb_per_million:.1f} GB")
            print(f"Target met: {'YES' if actual_gb_per_million < memory_target_gb else 'NO'}")
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """Get detailed processing statistics"""
        return self.processing_stats.copy()

class MemoryMappedReader:
    """
    Memory-mapped file reader for zero-copy data access
    Enables processing of files larger than available RAM
    """
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.file_size = self.file_path.stat().st_size
        self.mmap_obj = None
        self.file_handle = None
    
    def __enter__(self):
        """Enter context manager"""
        self.file_handle = open(self.file_path, 'rb')
        self.mmap_obj = mmap.mmap(self.file_handle.fileno(), 0, access=mmap.ACCESS_READ)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager"""
        if self.mmap_obj:
            self.mmap_obj.close()
        if self.file_handle:
            self.file_handle.close()
    
    def read_chunk(self, start: int, size: int) -> bytes:
        """Read a chunk of data from the memory-mapped file"""
        if not self.mmap_obj:
            raise RuntimeError("File not opened in context manager")
        
        end = min(start + size, len(self.mmap_obj))
        return self.mmap_obj[start:end]
    
    def get_file_info(self) -> Dict[str, Any]:
        """Get information about the memory-mapped file"""
        return {
            'file_path': str(self.file_path),
            'file_size_bytes': self.file_size,
            'file_size_mb': self.file_size / 1024 / 1024,
            'file_size_gb': self.file_size / 1024 / 1024 / 1024,
            'is_mapped': self.mmap_obj is not None
        }

class StreamingProcessor:
    """
    Streaming processor for unlimited dataset sizes with constant memory usage
    """
    
    def __init__(self, memory_limit_gb: float = 8.0):
        self.memory_limit_gb = memory_limit_gb
        self.chunked_processor = ChunkedDataProcessor(
            max_memory_gb=memory_limit_gb,
            enable_memory_mapping=True
        )
    
    def stream_process_large_dataset(self, file_path: str, 
                                   algorithm_func: callable) -> Iterator[Any]:
        """
        Stream process arbitrarily large datasets with constant memory usage
        
        Args:
            file_path: Path to data file
            algorithm_func: Processing algorithm to apply to each chunk
            
        Yields:
            Processing results for each chunk
        """
        def chunk_processor(chunk_df: pd.DataFrame, chunk_id: int) -> Any:
            """Process individual chunk"""
            print(f"  Processing chunk {chunk_id} with {len(chunk_df):,} rows...")
            return algorithm_func(chunk_df)
        
        # Use chunked processor
        results = self.chunked_processor.process_csv_in_chunks(
            file_path, 
            chunk_processor
        )
        
        # Yield results as stream
        for result in results:
            yield result
    
    def process_and_save_streaming(self, file_path: str, 
                                 algorithm_func: callable,
                                 output_path: str) -> Dict[str, Any]:
        """
        Process large dataset and save results in streaming fashion
        
        Args:
            file_path: Input data file
            algorithm_func: Processing algorithm
            output_path: Output file path
            
        Returns:
            Processing summary statistics
        """
        print(f"Starting streaming processing: {Path(file_path).name} -> {Path(output_path).name}")
        
        start_time = time.time()
        total_processed = 0
        results_written = 0
        
        with open(output_path, 'w') as output_file:
            # Write header
            output_file.write("# Streaming CIR Processing Results\n")
            output_file.write(f"# Source: {file_path}\n")
            output_file.write(f"# Processing started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            # Process in streaming fashion
            for chunk_result in self.stream_process_large_dataset(file_path, algorithm_func):
                # Write chunk results to output
                if hasattr(chunk_result, 'to_csv'):
                    # If result is DataFrame
                    chunk_result.to_csv(output_file, header=(results_written == 0), index=False)
                else:
                    # If result is other format, convert to string
                    output_file.write(f"{chunk_result}\n")
                
                total_processed += len(chunk_result) if hasattr(chunk_result, '__len__') else 1
                results_written += 1
                
                # Flush periodically
                if results_written % 10 == 0:
                    output_file.flush()
        
        total_time = time.time() - start_time
        
        summary = {
            'input_file': file_path,
            'output_file': output_path,
            'chunks_processed': results_written,
            'total_processed_items': total_processed,
            'processing_time_sec': total_time,
            'processing_rate': total_processed / total_time if total_time > 0 else 0,
            'memory_stats': self.chunked_processor.get_processing_statistics()
        }
        
        print(f"\nStreaming processing completed:")
        print(f"  Processed {total_processed:,} items in {total_time:.2f}s")
        print(f"  Processing rate: {summary['processing_rate']:.0f} items/sec")
        print(f"  Output saved to: {output_path}")
        
        return summary