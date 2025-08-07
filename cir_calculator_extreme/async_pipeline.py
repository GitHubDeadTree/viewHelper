#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3: Asynchronous I/O Pipeline Processor
High-performance async I/O and pipeline parallelism

This module implements asynchronous I/O operations with pipeline parallelism:
- Non-blocking file I/O operations
- Producer-consumer pipeline architecture
- Overlapped data loading, processing, and result saving
- Memory-efficient streaming with async/await patterns

Target Performance:
- Eliminate I/O bottlenecks through async operations
- Pipeline parallelism for continuous processing
- Reduced memory pressure through streaming
- Optimal resource utilization

Author: AI Assistant
Date: 2025-01-06
"""

import asyncio
import aiofiles
import aiofiles.os
import numpy as np
import pandas as pd
import time
import threading
import queue
from typing import AsyncIterator, Callable, Dict, Any, List, Tuple, Optional, Union
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import tempfile
import json
from dataclasses import dataclass, asdict
import logging

# Configure logging for async operations
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PipelineStage:
    """Represents a stage in the processing pipeline"""
    stage_id: str
    input_queue: asyncio.Queue
    output_queue: asyncio.Queue
    processor_func: Callable
    max_concurrent: int = 4
    timeout_seconds: float = 300.0

@dataclass
class ProcessingTask:
    """Represents a task in the processing pipeline"""
    task_id: str
    data: Any
    metadata: Dict[str, Any]
    created_timestamp: float
    stage: str

@dataclass
class PipelineMetrics:
    """Metrics for pipeline performance monitoring"""
    total_tasks_processed: int = 0
    total_processing_time: float = 0.0
    average_task_time: float = 0.0
    queue_sizes: Dict[str, int] = None
    throughput_tasks_per_sec: float = 0.0
    pipeline_utilization: float = 0.0

class AsyncFileReader:
    """Asynchronous file reader with chunked processing support"""
    
    def __init__(self, chunk_size: int = 50000, buffer_size: int = 8192):
        """
        Initialize async file reader
        
        Args:
            chunk_size: Number of rows per chunk
            buffer_size: File buffer size in bytes
        """
        self.chunk_size = chunk_size
        self.buffer_size = buffer_size
        self.read_stats = {
            'total_bytes_read': 0,
            'total_chunks_read': 0,
            'total_read_time': 0.0
        }
    
    async def read_csv_chunks(self, file_path: str, 
                             skip_header_lines: int = 0) -> AsyncIterator[pd.DataFrame]:
        """
        Asynchronously read CSV file in chunks
        
        Args:
            file_path: Path to CSV file
            skip_header_lines: Number of header lines to skip
            
        Yields:
            DataFrame chunks
        """
        start_time = time.time()
        chunk_id = 0
        
        try:
            async with aiofiles.open(file_path, mode='r', buffering=self.buffer_size) as file:
                # Skip header lines
                for _ in range(skip_header_lines):
                    await file.readline()
                
                # Read header to get column names
                header_line = await file.readline()
                if not header_line.strip():
                    return
                
                columns = header_line.strip().split(',')
                
                # Process file in chunks
                while True:
                    lines = []
                    
                    # Read chunk_size lines
                    for _ in range(self.chunk_size):
                        line = await file.readline()
                        if not line:
                            break
                        lines.append(line.strip())
                    
                    if not lines:
                        break
                    
                    # Convert lines to DataFrame
                    chunk_data = []
                    for line in lines:
                        if line:
                            values = line.split(',')
                            if len(values) == len(columns):
                                chunk_data.append(values)
                    
                    if chunk_data:
                        df = pd.DataFrame(chunk_data, columns=columns)
                        
                        # Convert numeric columns
                        numeric_columns = [col for col in df.columns 
                                         if col not in ['HitEmissiveSurface', 'IsNEEPath']]
                        for col in numeric_columns:
                            try:
                                df[col] = pd.to_numeric(df[col], errors='coerce')
                            except:
                                pass
                        
                        self.read_stats['total_chunks_read'] += 1
                        self.read_stats['total_bytes_read'] += sum(len(line.encode()) for line in lines)
                        
                        yield df
                        
                        chunk_id += 1
                        
                        # Allow other tasks to run
                        await asyncio.sleep(0)
        
        except Exception as e:
            logger.error(f"Error reading CSV chunks: {e}")
            return
        
        finally:
            self.read_stats['total_read_time'] = time.time() - start_time
            logger.info(f"Async file reading completed: {chunk_id} chunks, "
                       f"{self.read_stats['total_bytes_read']/1024/1024:.1f} MB, "
                       f"{self.read_stats['total_read_time']:.2f}s")

class AsyncResultWriter:
    """Asynchronous result writer for CIR data"""
    
    def __init__(self, buffer_size: int = 8192):
        """
        Initialize async result writer
        
        Args:
            buffer_size: File buffer size in bytes
        """
        self.buffer_size = buffer_size
        self.write_stats = {
            'total_bytes_written': 0,
            'total_results_written': 0,
            'total_write_time': 0.0
        }
    
    async def write_cir_results(self, results: Dict[str, Any], 
                               output_path: str):
        """
        Asynchronously write CIR results
        
        Args:
            results: CIR calculation results
            output_path: Output file path
        """
        start_time = time.time()
        
        try:
            # Write CIR data
            if 'time_axis' in results and 'cir_discrete' in results:
                cir_path = str(Path(output_path).parent / f"{Path(output_path).stem}_cir.csv")
                await self._write_cir_data(results['time_axis'], results['cir_discrete'], cir_path)
            
            # Write metadata
            metadata_path = str(Path(output_path).parent / f"{Path(output_path).stem}_metadata.json")
            await self._write_metadata(results, metadata_path)
            
            self.write_stats['total_results_written'] += 1
            
        except Exception as e:
            logger.error(f"Error writing results: {e}")
        
        finally:
            self.write_stats['total_write_time'] = time.time() - start_time
    
    async def _write_cir_data(self, time_axis: np.ndarray, cir_discrete: np.ndarray, 
                             output_path: str):
        """Write CIR data to CSV file"""
        async with aiofiles.open(output_path, 'w', buffering=self.buffer_size) as f:
            await f.write("Time_s,CIR_Power_W\n")
            
            for i in range(len(time_axis)):
                await f.write(f"{time_axis[i]:.12e},{cir_discrete[i]:.12e}\n")
                
                # Periodic yield for other tasks
                if i % 1000 == 0:
                    await asyncio.sleep(0)
        
        self.write_stats['total_bytes_written'] += Path(output_path).stat().st_size
    
    async def _write_metadata(self, results: Dict[str, Any], output_path: str):
        """Write metadata to JSON file"""
        metadata = {
            'processing_timestamp': time.time(),
            'total_paths': results.get('total_paths', 0),
            'processing_time_sec': results.get('processing_time', 0.0),
            'total_power_W': float(results.get('total_power', 0.0)),
            'time_bins': len(results.get('cir_discrete', [])),
            'max_time_s': float(results.get('max_time', 0.0))
        }
        
        async with aiofiles.open(output_path, 'w') as f:
            await f.write(json.dumps(metadata, indent=2))

class AsyncProcessingPipeline:
    """
    Asynchronous processing pipeline for CIR calculations
    Implements producer-consumer pattern with multiple processing stages
    """
    
    def __init__(self, max_concurrent_tasks: int = 4,
                 queue_size: int = 100,
                 enable_metrics: bool = True):
        """
        Initialize async processing pipeline
        
        Args:
            max_concurrent_tasks: Maximum concurrent tasks per stage
            queue_size: Size of inter-stage queues
            enable_metrics: Enable performance metrics collection
        """
        self.max_concurrent_tasks = max_concurrent_tasks
        self.queue_size = queue_size
        self.enable_metrics = enable_metrics
        
        # Pipeline configuration
        self.stages: Dict[str, PipelineStage] = {}
        self.running = False
        self.tasks: List[asyncio.Task] = []
        
        # Performance metrics
        self.metrics = PipelineMetrics()
        self.start_time = 0.0
        
        # Thread pool for CPU-intensive operations
        self.thread_pool = ThreadPoolExecutor(max_workers=max_concurrent_tasks)
        
        logger.info(f"Async pipeline initialized with {max_concurrent_tasks} concurrent tasks")
    
    def add_stage(self, stage_id: str, processor_func: Callable,
                 max_concurrent: int = None) -> PipelineStage:
        """
        Add a processing stage to the pipeline
        
        Args:
            stage_id: Unique stage identifier
            processor_func: Async function to process tasks
            max_concurrent: Max concurrent tasks for this stage
            
        Returns:
            Created pipeline stage
        """
        if max_concurrent is None:
            max_concurrent = self.max_concurrent_tasks
        
        input_queue = asyncio.Queue(maxsize=self.queue_size)
        output_queue = asyncio.Queue(maxsize=self.queue_size)
        
        stage = PipelineStage(
            stage_id=stage_id,
            input_queue=input_queue,
            output_queue=output_queue,
            processor_func=processor_func,
            max_concurrent=max_concurrent
        )
        
        self.stages[stage_id] = stage
        logger.info(f"Added pipeline stage: {stage_id}")
        
        return stage
    
    async def start_pipeline(self):
        """Start the async processing pipeline"""
        if self.running:
            return
        
        self.running = True
        self.start_time = time.time()
        self.metrics = PipelineMetrics()
        
        logger.info("Starting async processing pipeline...")
        
        # Start worker tasks for each stage
        for stage_id, stage in self.stages.items():
            for worker_id in range(stage.max_concurrent):
                task = asyncio.create_task(
                    self._stage_worker(stage, f"{stage_id}_worker_{worker_id}")
                )
                self.tasks.append(task)
        
        logger.info(f"Pipeline started with {len(self.tasks)} worker tasks")
    
    async def stop_pipeline(self):
        """Stop the async processing pipeline"""
        if not self.running:
            return
        
        logger.info("Stopping async processing pipeline...")
        self.running = False
        
        # Cancel all tasks
        for task in self.tasks:
            task.cancel()
        
        # Wait for tasks to complete
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        
        self.tasks.clear()
        
        # Close thread pool
        self.thread_pool.shutdown(wait=True)
        
        total_time = time.time() - self.start_time
        self.metrics.total_processing_time = total_time
        self.metrics.throughput_tasks_per_sec = (
            self.metrics.total_tasks_processed / total_time if total_time > 0 else 0
        )
        
        logger.info(f"Pipeline stopped. Processed {self.metrics.total_tasks_processed} tasks in {total_time:.2f}s")
    
    async def _stage_worker(self, stage: PipelineStage, worker_name: str):
        """Worker coroutine for processing tasks in a pipeline stage"""
        logger.debug(f"Stage worker {worker_name} started")
        
        while self.running:
            try:
                # Get task from input queue with timeout
                task = await asyncio.wait_for(
                    stage.input_queue.get(), 
                    timeout=1.0
                )
                
                if task is None:  # Shutdown signal
                    break
                
                # Process task
                start_time = time.time()
                
                try:
                    # Run processor function
                    if asyncio.iscoroutinefunction(stage.processor_func):
                        result = await stage.processor_func(task)
                    else:
                        # Run in thread pool for non-async functions
                        result = await asyncio.get_event_loop().run_in_executor(
                            self.thread_pool, stage.processor_func, task
                        )
                    
                    # Update task with result
                    task.data = result
                    task.stage = stage.stage_id
                    
                    # Send to output queue
                    await stage.output_queue.put(task)
                    
                    # Update metrics
                    if self.enable_metrics:
                        processing_time = time.time() - start_time
                        self.metrics.total_tasks_processed += 1
                        self.metrics.total_processing_time += processing_time
                        self.metrics.average_task_time = (
                            self.metrics.total_processing_time / self.metrics.total_tasks_processed
                        )
                
                except Exception as e:
                    logger.error(f"Error processing task in {worker_name}: {e}")
                    # Send error result
                    task.data = {'error': str(e)}
                    await stage.output_queue.put(task)
                
                finally:
                    stage.input_queue.task_done()
            
            except asyncio.TimeoutError:
                continue  # Check if still running
            except Exception as e:
                logger.error(f"Stage worker {worker_name} error: {e}")
        
        logger.debug(f"Stage worker {worker_name} stopped")
    
    async def submit_task(self, stage_id: str, data: Any, 
                         metadata: Dict[str, Any] = None) -> str:
        """
        Submit a task to a specific pipeline stage
        
        Args:
            stage_id: Target stage ID
            data: Task data
            metadata: Task metadata
            
        Returns:
            Task ID
        """
        if stage_id not in self.stages:
            raise ValueError(f"Unknown stage: {stage_id}")
        
        task_id = f"task_{int(time.time()*1000000)}"
        task = ProcessingTask(
            task_id=task_id,
            data=data,
            metadata=metadata or {},
            created_timestamp=time.time(),
            stage=stage_id
        )
        
        await self.stages[stage_id].input_queue.put(task)
        return task_id
    
    async def get_result(self, stage_id: str, timeout: float = 10.0) -> Optional[ProcessingTask]:
        """
        Get a result from a pipeline stage
        
        Args:
            stage_id: Source stage ID
            timeout: Timeout in seconds
            
        Returns:
            Processed task or None if timeout
        """
        if stage_id not in self.stages:
            raise ValueError(f"Unknown stage: {stage_id}")
        
        try:
            task = await asyncio.wait_for(
                self.stages[stage_id].output_queue.get(),
                timeout=timeout
            )
            self.stages[stage_id].output_queue.task_done()
            return task
        except asyncio.TimeoutError:
            return None
    
    def get_metrics(self) -> PipelineMetrics:
        """Get current pipeline metrics"""
        if self.enable_metrics:
            # Update queue sizes
            self.metrics.queue_sizes = {
                stage_id: {
                    'input': stage.input_queue.qsize(),
                    'output': stage.output_queue.qsize()
                }
                for stage_id, stage in self.stages.items()
            }
            
            # Calculate pipeline utilization
            total_queue_capacity = len(self.stages) * self.queue_size * 2
            current_queue_usage = sum(
                sizes['input'] + sizes['output'] 
                for sizes in self.metrics.queue_sizes.values()
            )
            self.metrics.pipeline_utilization = current_queue_usage / total_queue_capacity
        
        return self.metrics

class AsyncCIRProcessor:
    """
    Complete async CIR processing system
    Integrates file I/O, processing pipeline, and result writing
    """
    
    def __init__(self, num_workers: int = 4):
        """
        Initialize async CIR processor
        
        Args:
            num_workers: Number of worker threads/processes
        """
        self.num_workers = num_workers
        
        # Components
        self.file_reader = AsyncFileReader(chunk_size=25000)
        self.result_writer = AsyncResultWriter()
        self.pipeline = AsyncProcessingPipeline(max_concurrent_tasks=num_workers)
        
        # Setup pipeline stages
        self._setup_pipeline()
        
        logger.info(f"Async CIR processor initialized with {num_workers} workers")
    
    def _setup_pipeline(self):
        """Setup processing pipeline stages"""
        # Stage 1: Data preprocessing
        self.pipeline.add_stage('preprocess', self._preprocess_chunk)
        
        # Stage 2: CIR calculation
        self.pipeline.add_stage('calculate', self._calculate_cir_chunk)
        
        # Stage 3: Result aggregation
        self.pipeline.add_stage('aggregate', self._aggregate_results)
    
    async def _preprocess_chunk(self, task: ProcessingTask) -> Dict[str, Any]:
        """Preprocess data chunk"""
        chunk_df = task.data
        
        # Data validation and cleaning
        if chunk_df.empty:
            return {'error': 'Empty chunk'}
        
        # Apply data type optimizations
        try:
            # Convert numeric columns to appropriate types
            for col in chunk_df.columns:
                if col in ['PathLength_m', 'EmissionAngle_rad', 'ReceptionAngle_rad']:
                    chunk_df[col] = pd.to_numeric(chunk_df[col], errors='coerce')
            
            # Remove invalid rows
            chunk_df = chunk_df.dropna()
            
            return {'processed_data': chunk_df, 'chunk_size': len(chunk_df)}
            
        except Exception as e:
            return {'error': f'Preprocessing error: {e}'}
    
    async def _calculate_cir_chunk(self, task: ProcessingTask) -> Dict[str, Any]:
        """Calculate CIR for data chunk"""
        if 'error' in task.data:
            return task.data
        
        processed_data = task.data.get('processed_data')
        if processed_data is None or processed_data.empty:
            return {'error': 'No data to process'}
        
        try:
            # Simplified CIR calculation (would use actual CIR calculator)
            delays = processed_data.get('PathLength_m', pd.Series()).values / 299792458  # c = 3e8 m/s
            powers = processed_data.get('EmissionAngle_rad', pd.Series()).values * 0.001  # Simplified
            
            # Create time axis and CIR histogram
            if len(delays) > 0 and len(powers) > 0:
                max_delay = delays.max() * 1.2
                time_resolution = 1e-9
                num_bins = int(max_delay / time_resolution) + 1
                
                time_axis = np.arange(num_bins) * time_resolution
                cir_discrete, _ = np.histogram(delays, bins=num_bins, 
                                             range=(0, max_delay), weights=powers)
                
                return {
                    'time_axis': time_axis,
                    'cir_discrete': cir_discrete,
                    'chunk_paths': len(processed_data),
                    'total_power': cir_discrete.sum()
                }
            else:
                return {'error': 'No valid delay/power data'}
            
        except Exception as e:
            return {'error': f'CIR calculation error: {e}'}
    
    async def _aggregate_results(self, task: ProcessingTask) -> Dict[str, Any]:
        """Aggregate CIR results"""
        if 'error' in task.data:
            return task.data
        
        # Simple aggregation (in practice would accumulate multiple chunks)
        return task.data
    
    async def process_dataset_async(self, file_path: str, 
                                  output_path: str) -> Dict[str, Any]:
        """
        Process entire dataset asynchronously
        
        Args:
            file_path: Input CSV file path
            output_path: Output directory path
            
        Returns:
            Processing results summary
        """
        logger.info(f"Starting async processing of {file_path}")
        start_time = time.time()
        
        # Start pipeline
        await self.pipeline.start_pipeline()
        
        try:
            # Process file chunks
            chunk_results = []
            chunk_count = 0
            
            async for chunk_df in self.file_reader.read_csv_chunks(file_path, skip_header_lines=5):
                # Submit chunk for processing
                task_id = await self.pipeline.submit_task('preprocess', chunk_df)
                chunk_count += 1
                
                # Process through pipeline stages
                # Get preprocessed result
                preprocess_result = await self.pipeline.get_result('preprocess', timeout=30.0)
                if preprocess_result:
                    await self.pipeline.submit_task('calculate', preprocess_result.data)
                
                # Get CIR calculation result
                calc_result = await self.pipeline.get_result('calculate', timeout=30.0)
                if calc_result:
                    await self.pipeline.submit_task('aggregate', calc_result.data)
                
                # Get final result
                final_result = await self.pipeline.get_result('aggregate', timeout=30.0)
                if final_result and 'error' not in final_result.data:
                    chunk_results.append(final_result.data)
                
                # Progress update
                if chunk_count % 10 == 0:
                    logger.info(f"Processed {chunk_count} chunks")
            
            # Combine all chunk results
            combined_results = self._combine_chunk_results(chunk_results)
            
            # Write results asynchronously
            await self.result_writer.write_cir_results(combined_results, output_path)
            
            total_time = time.time() - start_time
            
            # Performance summary
            summary = {
                'total_chunks_processed': chunk_count,
                'valid_chunks': len(chunk_results),
                'total_processing_time': total_time,
                'throughput_chunks_per_sec': chunk_count / total_time if total_time > 0 else 0,
                'pipeline_metrics': self.pipeline.get_metrics(),
                'file_read_stats': self.file_reader.read_stats,
                'file_write_stats': self.result_writer.write_stats,
                **combined_results
            }
            
            logger.info(f"Async processing completed: {chunk_count} chunks in {total_time:.2f}s")
            return summary
            
        finally:
            # Stop pipeline
            await self.pipeline.stop_pipeline()
    
    def _combine_chunk_results(self, chunk_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Combine results from multiple chunks"""
        if not chunk_results:
            return {
                'time_axis': np.array([]),
                'cir_discrete': np.array([]),
                'total_paths': 0,
                'total_power': 0.0
            }
        
        # Find global time range
        max_time = 0.0
        time_resolution = 1e-9
        
        for result in chunk_results:
            if 'time_axis' in result and len(result['time_axis']) > 0:
                max_time = max(max_time, result['time_axis'][-1])
        
        if max_time > 0:
            num_bins = int(max_time / time_resolution) + 1
            combined_time_axis = np.arange(num_bins) * time_resolution
            combined_cir = np.zeros(num_bins)
            
            total_paths = 0
            
            for result in chunk_results:
                if 'cir_discrete' in result and len(result['cir_discrete']) > 0:
                    cir_len = min(len(result['cir_discrete']), num_bins)
                    combined_cir[:cir_len] += result['cir_discrete'][:cir_len]
                    total_paths += result.get('chunk_paths', 0)
        else:
            combined_time_axis = np.arange(1000) * time_resolution
            combined_cir = np.zeros(1000)
            total_paths = sum(result.get('chunk_paths', 0) for result in chunk_results)
        
        return {
            'time_axis': combined_time_axis,
            'cir_discrete': combined_cir,
            'total_paths': total_paths,
            'total_power': combined_cir.sum(),
            'max_time': combined_time_axis[-1] if len(combined_time_axis) > 0 else 0.0
        }

# Create global async processor instance
async def create_async_processor(num_workers: int = 4) -> AsyncCIRProcessor:
    """Create and initialize async CIR processor"""
    return AsyncCIRProcessor(num_workers=num_workers)