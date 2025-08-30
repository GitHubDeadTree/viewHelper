#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Store Module for CIR Calculator
Provides persistent storage and retrieval of calculation results and intermediate data

This module implements a comprehensive data persistence system supporting multiple
storage backends, efficient serialization, data versioning, and metadata management
for complete data processing and visualization pipeline decoupling.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import json
import pickle
import h5py
import sqlite3
import uuid
import hashlib
import gzip
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Protocol
from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
from datetime import datetime
import logging
import threading
from contextlib import contextmanager

logger = logging.getLogger(__name__)

@dataclass
class DataMetadata:
    """Metadata for stored data"""
    id: str
    name: str
    data_type: str
    size_bytes: int
    created_at: str
    modified_at: str
    version: int = 1
    tags: List[str] = field(default_factory=list)
    custom_attributes: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(cls, name: str, data_type: str, size_bytes: int, 
               tags: Optional[List[str]] = None, **kwargs) -> 'DataMetadata':
        """Create new metadata instance"""
        now = datetime.now().isoformat()
        return cls(
            id=str(uuid.uuid4()),
            name=name,
            data_type=data_type,
            size_bytes=size_bytes,
            created_at=now,
            modified_at=now,
            tags=tags or [],
            custom_attributes=kwargs
        )

@dataclass
class StorageConfig:
    """Storage configuration"""
    base_path: Path
    compression_enabled: bool = True
    max_file_size_mb: float = 500.0
    backup_enabled: bool = True
    cleanup_old_versions: bool = True
    max_versions_per_item: int = 10

@dataclass
class CIRResultData:
    """Container for CIR calculation results"""
    received_powers: np.ndarray
    propagation_delays: np.ndarray
    path_gains: np.ndarray
    time_axis: np.ndarray
    cir_discrete: np.ndarray
    computation_time_ms: float
    parameters: Dict[str, Any]
    statistics: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'received_powers': self.received_powers.tolist() if self.received_powers is not None else None,
            'propagation_delays': self.propagation_delays.tolist() if self.propagation_delays is not None else None,
            'path_gains': self.path_gains.tolist() if self.path_gains is not None else None,
            'time_axis': self.time_axis.tolist() if self.time_axis is not None else None,
            'cir_discrete': self.cir_discrete.tolist() if self.cir_discrete is not None else None,
            'computation_time_ms': self.computation_time_ms,
            'parameters': self.parameters,
            'statistics': self.statistics
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CIRResultData':
        """Create from dictionary"""
        return cls(
            received_powers=np.array(data['received_powers']) if data['received_powers'] else None,
            propagation_delays=np.array(data['propagation_delays']) if data['propagation_delays'] else None,
            path_gains=np.array(data['path_gains']) if data['path_gains'] else None,
            time_axis=np.array(data['time_axis']) if data['time_axis'] else None,
            cir_discrete=np.array(data['cir_discrete']) if data['cir_discrete'] else None,
            computation_time_ms=data['computation_time_ms'],
            parameters=data['parameters'],
            statistics=data.get('statistics', {})
        )

class StorageBackend(Protocol):
    """Protocol for storage backends"""
    
    def save(self, key: str, data: Any, metadata: DataMetadata) -> bool:
        """Save data with metadata"""
        ...
    
    def load(self, key: str) -> Tuple[Any, DataMetadata]:
        """Load data with metadata"""
        ...
    
    def exists(self, key: str) -> bool:
        """Check if key exists"""
        ...
    
    def delete(self, key: str) -> bool:
        """Delete data by key"""
        ...
    
    def list_keys(self, pattern: Optional[str] = None) -> List[str]:
        """List all keys matching pattern"""
        ...

class FileSystemBackend:
    """File system storage backend"""
    
    def __init__(self, config: StorageConfig):
        """
        Initialize file system backend
        
        Args:
            config: Storage configuration
        """
        self.config = config
        self.base_path = config.base_path
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.base_path / "data").mkdir(exist_ok=True)
        (self.base_path / "metadata").mkdir(exist_ok=True)
        (self.base_path / "backup").mkdir(exist_ok=True)
        
        self._lock = threading.Lock()
    
    def _get_data_path(self, key: str) -> Path:
        """Get data file path for key"""
        safe_key = self._sanitize_key(key)
        extension = ".gz" if self.config.compression_enabled else ".pkl"
        return self.base_path / "data" / f"{safe_key}{extension}"
    
    def _get_metadata_path(self, key: str) -> Path:
        """Get metadata file path for key"""
        safe_key = self._sanitize_key(key)
        return self.base_path / "metadata" / f"{safe_key}.json"
    
    def _sanitize_key(self, key: str) -> str:
        """Sanitize key for file system use"""
        # Replace invalid characters and limit length
        safe_key = "".join(c for c in key if c.isalnum() or c in "._-")
        return safe_key[:200]  # Limit length
    
    def save(self, key: str, data: Any, metadata: DataMetadata) -> bool:
        """Save data and metadata to files"""
        with self._lock:
            try:
                data_path = self._get_data_path(key)
                metadata_path = self._get_metadata_path(key)
                
                # Backup existing file if enabled
                if self.config.backup_enabled and data_path.exists():
                    backup_path = self.base_path / "backup" / f"{data_path.stem}_{int(time.time())}{data_path.suffix}"
                    data_path.rename(backup_path)
                
                # Serialize and save data
                if self.config.compression_enabled:
                    with gzip.open(data_path, 'wb') as f:
                        pickle.dump(data, f)
                else:
                    with open(data_path, 'wb') as f:
                        pickle.dump(data, f)
                
                # Update metadata with actual file size
                metadata.size_bytes = data_path.stat().st_size
                metadata.modified_at = datetime.now().isoformat()
                
                # Save metadata
                with open(metadata_path, 'w') as f:
                    json.dump(asdict(metadata), f, indent=2)
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to save data for key '{key}': {e}")
                return False
    
    def load(self, key: str) -> Tuple[Any, DataMetadata]:
        """Load data and metadata from files"""
        with self._lock:
            try:
                data_path = self._get_data_path(key)
                metadata_path = self._get_metadata_path(key)
                
                if not data_path.exists() or not metadata_path.exists():
                    raise FileNotFoundError(f"Data or metadata not found for key '{key}'")
                
                # Load metadata
                with open(metadata_path, 'r') as f:
                    metadata_dict = json.load(f)
                metadata = DataMetadata(**metadata_dict)
                
                # Load data
                if self.config.compression_enabled and data_path.suffix == '.gz':
                    with gzip.open(data_path, 'rb') as f:
                        data = pickle.load(f)
                else:
                    with open(data_path, 'rb') as f:
                        data = pickle.load(f)
                
                return data, metadata
                
            except Exception as e:
                logger.error(f"Failed to load data for key '{key}': {e}")
                raise
    
    def exists(self, key: str) -> bool:
        """Check if key exists"""
        data_path = self._get_data_path(key)
        metadata_path = self._get_metadata_path(key)
        return data_path.exists() and metadata_path.exists()
    
    def delete(self, key: str) -> bool:
        """Delete data and metadata files"""
        with self._lock:
            try:
                data_path = self._get_data_path(key)
                metadata_path = self._get_metadata_path(key)
                
                success = True
                if data_path.exists():
                    data_path.unlink()
                if metadata_path.exists():
                    metadata_path.unlink()
                
                return success
                
            except Exception as e:
                logger.error(f"Failed to delete data for key '{key}': {e}")
                return False
    
    def list_keys(self, pattern: Optional[str] = None) -> List[str]:
        """List all keys matching pattern"""
        try:
            metadata_dir = self.base_path / "metadata"
            if not metadata_dir.exists():
                return []
            
            keys = []
            for metadata_file in metadata_dir.glob("*.json"):
                key = metadata_file.stem
                if pattern is None or pattern in key:
                    keys.append(key)
            
            return sorted(keys)
            
        except Exception as e:
            logger.error(f"Failed to list keys: {e}")
            return []

class HDF5Backend:
    """HDF5 storage backend for large numerical data"""
    
    def __init__(self, config: StorageConfig):
        """Initialize HDF5 backend"""
        self.config = config
        self.base_path = config.base_path
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        self.hdf5_path = self.base_path / "cir_data.h5"
        self.metadata_path = self.base_path / "metadata.json"
        
        self._lock = threading.Lock()
        self._metadata_cache: Dict[str, DataMetadata] = {}
        self._load_metadata_cache()
    
    def _load_metadata_cache(self):
        """Load metadata cache from file"""
        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, 'r') as f:
                    metadata_dict = json.load(f)
                for key, meta_dict in metadata_dict.items():
                    self._metadata_cache[key] = DataMetadata(**meta_dict)
            except Exception as e:
                logger.warning(f"Failed to load metadata cache: {e}")
    
    def _save_metadata_cache(self):
        """Save metadata cache to file"""
        try:
            metadata_dict = {}
            for key, metadata in self._metadata_cache.items():
                metadata_dict[key] = asdict(metadata)
            
            with open(self.metadata_path, 'w') as f:
                json.dump(metadata_dict, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save metadata cache: {e}")
    
    @contextmanager
    def _hdf5_file(self, mode='r'):
        """Context manager for HDF5 file access"""
        f = None
        try:
            f = h5py.File(self.hdf5_path, mode)
            yield f
        finally:
            if f:
                f.close()
    
    def save(self, key: str, data: Any, metadata: DataMetadata) -> bool:
        """Save data to HDF5 file"""
        with self._lock:
            try:
                with self._hdf5_file('a') as f:
                    # Delete existing dataset if it exists
                    if key in f:
                        del f[key]
                    
                    # Handle different data types
                    if isinstance(data, CIRResultData):
                        group = f.create_group(key)
                        
                        # Save arrays
                        if data.received_powers is not None:
                            group.create_dataset('received_powers', data=data.received_powers, compression='gzip')
                        if data.propagation_delays is not None:
                            group.create_dataset('propagation_delays', data=data.propagation_delays, compression='gzip')
                        if data.path_gains is not None:
                            group.create_dataset('path_gains', data=data.path_gains, compression='gzip')
                        if data.time_axis is not None:
                            group.create_dataset('time_axis', data=data.time_axis, compression='gzip')
                        if data.cir_discrete is not None:
                            group.create_dataset('cir_discrete', data=data.cir_discrete, compression='gzip')
                        
                        # Save scalar data as attributes
                        group.attrs['computation_time_ms'] = data.computation_time_ms
                        group.attrs['parameters'] = json.dumps(data.parameters)
                        group.attrs['statistics'] = json.dumps(data.statistics)
                        
                    elif isinstance(data, np.ndarray):
                        f.create_dataset(key, data=data, compression='gzip')
                    
                    elif isinstance(data, pd.DataFrame):
                        # Convert DataFrame to structured array for HDF5
                        group = f.create_group(key)
                        for column in data.columns:
                            group.create_dataset(column, data=data[column].values, compression='gzip')
                        group.attrs['index'] = data.index.values
                        group.attrs['columns'] = [str(c) for c in data.columns]
                    
                    else:
                        # Fallback to pickle for other types
                        serialized = pickle.dumps(data)
                        f.create_dataset(key, data=np.frombuffer(serialized, dtype=np.uint8))
                
                # Update metadata
                metadata.modified_at = datetime.now().isoformat()
                self._metadata_cache[key] = metadata
                self._save_metadata_cache()
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to save HDF5 data for key '{key}': {e}")
                return False
    
    def load(self, key: str) -> Tuple[Any, DataMetadata]:
        """Load data from HDF5 file"""
        with self._lock:
            try:
                if key not in self._metadata_cache:
                    raise KeyError(f"Key '{key}' not found")
                
                metadata = self._metadata_cache[key]
                
                with self._hdf5_file('r') as f:
                    if key not in f:
                        raise KeyError(f"Data for key '{key}' not found in HDF5 file")
                    
                    item = f[key]
                    
                    if isinstance(item, h5py.Group):
                        # Handle CIRResultData or DataFrame
                        if 'computation_time_ms' in item.attrs:
                            # CIRResultData
                            data = CIRResultData(
                                received_powers=item['received_powers'][:] if 'received_powers' in item else None,
                                propagation_delays=item['propagation_delays'][:] if 'propagation_delays' in item else None,
                                path_gains=item['path_gains'][:] if 'path_gains' in item else None,
                                time_axis=item['time_axis'][:] if 'time_axis' in item else None,
                                cir_discrete=item['cir_discrete'][:] if 'cir_discrete' in item else None,
                                computation_time_ms=float(item.attrs['computation_time_ms']),
                                parameters=json.loads(item.attrs['parameters']),
                                statistics=json.loads(item.attrs['statistics'])
                            )
                        else:
                            # DataFrame
                            columns = item.attrs['columns']
                            data_dict = {}
                            for column in columns:
                                data_dict[column] = item[column][:]
                            data = pd.DataFrame(data_dict, index=item.attrs['index'])
                    
                    elif isinstance(item, h5py.Dataset):
                        if metadata.data_type == 'numpy_array':
                            data = item[:]
                        else:
                            # Pickled data
                            serialized_bytes = item[:].tobytes()
                            data = pickle.loads(serialized_bytes)
                    
                    else:
                        raise ValueError(f"Unknown HDF5 item type for key '{key}'")
                
                return data, metadata
                
            except Exception as e:
                logger.error(f"Failed to load HDF5 data for key '{key}': {e}")
                raise
    
    def exists(self, key: str) -> bool:
        """Check if key exists"""
        return key in self._metadata_cache
    
    def delete(self, key: str) -> bool:
        """Delete data from HDF5 file"""
        with self._lock:
            try:
                with self._hdf5_file('a') as f:
                    if key in f:
                        del f[key]
                
                if key in self._metadata_cache:
                    del self._metadata_cache[key]
                    self._save_metadata_cache()
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to delete HDF5 data for key '{key}': {e}")
                return False
    
    def list_keys(self, pattern: Optional[str] = None) -> List[str]:
        """List all keys matching pattern"""
        keys = list(self._metadata_cache.keys())
        if pattern:
            keys = [k for k in keys if pattern in k]
        return sorted(keys)

class DataStore:
    """
    Unified data store interface supporting multiple backends
    
    Provides high-level API for storing and retrieving CIR calculation results,
    intermediate data, and visualization data with automatic format detection,
    compression, and metadata management.
    """
    
    def __init__(self, config: StorageConfig, backend_type: str = "filesystem"):
        """
        Initialize data store
        
        Args:
            config: Storage configuration
            backend_type: Storage backend type ('filesystem' or 'hdf5')
        """
        self.config = config
        self.backend_type = backend_type
        
        # Initialize storage backend
        if backend_type == "filesystem":
            self.backend = FileSystemBackend(config)
        elif backend_type == "hdf5":
            self.backend = HDF5Backend(config)
        else:
            raise ValueError(f"Unknown backend type: {backend_type}")
        
        # Statistics
        self.access_stats = {
            'reads': 0,
            'writes': 0,
            'deletes': 0,
            'cache_hits': 0,
            'cache_misses': 0
        }
    
    def save_cir_results(self, name: str, results: CIRResultData, 
                        tags: Optional[List[str]] = None, **kwargs) -> str:
        """
        Save CIR calculation results
        
        Args:
            name: Result name
            results: CIR result data
            tags: Optional tags
            **kwargs: Additional metadata attributes
            
        Returns:
            Unique identifier for saved results
        """
        # Generate unique key
        key = f"cir_results_{name}_{int(time.time())}"
        
        # Calculate size estimate
        size_estimate = 0
        if results.received_powers is not None:
            size_estimate += results.received_powers.nbytes
        if results.cir_discrete is not None:
            size_estimate += results.cir_discrete.nbytes
        
        # Create metadata
        metadata = DataMetadata.create(
            name=name,
            data_type="cir_results",
            size_bytes=size_estimate,
            tags=tags or [],
            **kwargs
        )
        
        # Save to backend
        success = self.backend.save(key, results, metadata)
        if success:
            self.access_stats['writes'] += 1
            return key
        else:
            raise RuntimeError(f"Failed to save CIR results: {name}")
    
    def load_cir_results(self, key: str) -> CIRResultData:
        """
        Load CIR calculation results
        
        Args:
            key: Result identifier
            
        Returns:
            CIR result data
        """
        try:
            data, metadata = self.backend.load(key)
            self.access_stats['reads'] += 1
            
            if not isinstance(data, CIRResultData):
                raise ValueError(f"Data for key '{key}' is not CIRResultData")
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to load CIR results for key '{key}': {e}")
            raise
    
    def save_dataframe(self, name: str, df: pd.DataFrame, 
                      tags: Optional[List[str]] = None, **kwargs) -> str:
        """Save pandas DataFrame"""
        key = f"dataframe_{name}_{int(time.time())}"
        
        size_estimate = df.memory_usage(deep=True).sum()
        metadata = DataMetadata.create(
            name=name,
            data_type="dataframe",
            size_bytes=size_estimate,
            tags=tags or [],
            **kwargs
        )
        
        success = self.backend.save(key, df, metadata)
        if success:
            self.access_stats['writes'] += 1
            return key
        else:
            raise RuntimeError(f"Failed to save DataFrame: {name}")
    
    def load_dataframe(self, key: str) -> pd.DataFrame:
        """Load pandas DataFrame"""
        data, metadata = self.backend.load(key)
        self.access_stats['reads'] += 1
        return data
    
    def save_array(self, name: str, array: np.ndarray, 
                  tags: Optional[List[str]] = None, **kwargs) -> str:
        """Save numpy array"""
        key = f"array_{name}_{int(time.time())}"
        
        metadata = DataMetadata.create(
            name=name,
            data_type="numpy_array",
            size_bytes=array.nbytes,
            tags=tags or [],
            **kwargs
        )
        
        success = self.backend.save(key, array, metadata)
        if success:
            self.access_stats['writes'] += 1
            return key
        else:
            raise RuntimeError(f"Failed to save array: {name}")
    
    def load_array(self, key: str) -> np.ndarray:
        """Load numpy array"""
        data, metadata = self.backend.load(key)
        self.access_stats['reads'] += 1
        return data
    
    def save_configuration(self, name: str, config: Dict[str, Any], 
                          tags: Optional[List[str]] = None, **kwargs) -> str:
        """Save configuration dictionary"""
        key = f"config_{name}_{int(time.time())}"
        
        config_str = json.dumps(config, indent=2)
        size_estimate = len(config_str.encode('utf-8'))
        
        metadata = DataMetadata.create(
            name=name,
            data_type="configuration",
            size_bytes=size_estimate,
            tags=tags or [],
            **kwargs
        )
        
        success = self.backend.save(key, config, metadata)
        if success:
            self.access_stats['writes'] += 1
            return key
        else:
            raise RuntimeError(f"Failed to save configuration: {name}")
    
    def load_configuration(self, key: str) -> Dict[str, Any]:
        """Load configuration dictionary"""
        data, metadata = self.backend.load(key)
        self.access_stats['reads'] += 1
        return data
    
    def exists(self, key: str) -> bool:
        """Check if data exists"""
        return self.backend.exists(key)
    
    def delete(self, key: str) -> bool:
        """Delete data by key"""
        success = self.backend.delete(key)
        if success:
            self.access_stats['deletes'] += 1
        return success
    
    def list_results(self, data_type: Optional[str] = None, 
                    tags: Optional[List[str]] = None) -> List[Tuple[str, DataMetadata]]:
        """
        List stored results with filtering
        
        Args:
            data_type: Filter by data type
            tags: Filter by tags
            
        Returns:
            List of (key, metadata) tuples
        """
        keys = self.backend.list_keys()
        results = []
        
        for key in keys:
            try:
                _, metadata = self.backend.load(key)
                
                # Apply filters
                if data_type and metadata.data_type != data_type:
                    continue
                
                if tags and not any(tag in metadata.tags for tag in tags):
                    continue
                
                results.append((key, metadata))
                
            except Exception as e:
                logger.warning(f"Failed to load metadata for key '{key}': {e}")
                continue
        
        return results
    
    def cleanup_old_data(self, days_old: int = 30) -> int:
        """
        Clean up data older than specified days
        
        Args:
            days_old: Delete data older than this many days
            
        Returns:
            Number of items deleted
        """
        cutoff_time = datetime.now().timestamp() - (days_old * 24 * 3600)
        deleted_count = 0
        
        keys = self.backend.list_keys()
        for key in keys:
            try:
                _, metadata = self.backend.load(key)
                created_time = datetime.fromisoformat(metadata.created_at).timestamp()
                
                if created_time < cutoff_time:
                    if self.backend.delete(key):
                        deleted_count += 1
                        
            except Exception as e:
                logger.warning(f"Error during cleanup of key '{key}': {e}")
                continue
        
        return deleted_count
    
    def get_storage_statistics(self) -> Dict[str, Any]:
        """Get storage statistics"""
        keys = self.backend.list_keys()
        total_size = 0
        type_counts = {}
        
        for key in keys:
            try:
                _, metadata = self.backend.load(key)
                total_size += metadata.size_bytes
                
                data_type = metadata.data_type
                type_counts[data_type] = type_counts.get(data_type, 0) + 1
                
            except Exception:
                continue
        
        return {
            'total_items': len(keys),
            'total_size_mb': total_size / 1024 / 1024,
            'type_counts': type_counts,
            'access_stats': self.access_stats.copy(),
            'backend_type': self.backend_type
        }