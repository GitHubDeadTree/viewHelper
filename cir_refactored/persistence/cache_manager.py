#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cache Manager Module for CIR Calculator
Implements multi-layer caching system with intelligent eviction and persistence

This module provides a comprehensive caching system with multiple cache layers
(L1 memory, L2 file, L3 database), intelligent cache replacement algorithms,
and automatic cache coherence management for optimal performance.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import json
import pickle
import sqlite3
import hashlib
import gzip
import time
import threading
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
import logging
from functools import wraps
from contextlib import contextmanager
from collections import OrderedDict
import weakref
import psutil

logger = logging.getLogger(__name__)

@dataclass
class CacheEntry:
    """Cache entry with metadata"""
    key: str
    value: Any
    size_bytes: int
    access_count: int
    last_accessed: float
    created_at: float
    ttl_seconds: Optional[float] = None
    priority: int = 1  # 1=low, 2=normal, 3=high
    
    @property
    def is_expired(self) -> bool:
        """Check if entry has expired"""
        if self.ttl_seconds is None:
            return False
        return time.time() - self.created_at > self.ttl_seconds
    
    @property
    def age_seconds(self) -> float:
        """Get age in seconds"""
        return time.time() - self.created_at
    
    def touch(self):
        """Update access time and count"""
        self.last_accessed = time.time()
        self.access_count += 1

@dataclass
class CacheStats:
    """Cache layer statistics"""
    name: str
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    size_bytes: int = 0
    entry_count: int = 0
    max_size_bytes: int = 0
    
    @property
    def hit_ratio(self) -> float:
        """Calculate hit ratio"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    @property
    def utilization(self) -> float:
        """Calculate cache utilization"""
        return self.size_bytes / self.max_size_bytes if self.max_size_bytes > 0 else 0.0

class CacheEvictionPolicy(ABC):
    """Abstract base class for cache eviction policies"""
    
    @abstractmethod
    def select_eviction_candidates(self, entries: Dict[str, CacheEntry], 
                                 bytes_needed: int) -> List[str]:
        """Select entries to evict to free up required bytes"""
        pass

class LRUEvictionPolicy(CacheEvictionPolicy):
    """Least Recently Used eviction policy"""
    
    def select_eviction_candidates(self, entries: Dict[str, CacheEntry], 
                                 bytes_needed: int) -> List[str]:
        """Select LRU entries for eviction"""
        if not entries:
            return []
        
        # Sort by last accessed time (oldest first)
        sorted_entries = sorted(entries.items(), 
                              key=lambda x: x[1].last_accessed)
        
        candidates = []
        bytes_freed = 0
        
        for key, entry in sorted_entries:
            candidates.append(key)
            bytes_freed += entry.size_bytes
            if bytes_freed >= bytes_needed:
                break
        
        return candidates

class LFUEvictionPolicy(CacheEvictionPolicy):
    """Least Frequently Used eviction policy"""
    
    def select_eviction_candidates(self, entries: Dict[str, CacheEntry], 
                                 bytes_needed: int) -> List[str]:
        """Select LFU entries for eviction"""
        if not entries:
            return []
        
        # Sort by access count (least accessed first), then by age
        sorted_entries = sorted(entries.items(), 
                              key=lambda x: (x[1].access_count, x[1].last_accessed))
        
        candidates = []
        bytes_freed = 0
        
        for key, entry in sorted_entries:
            candidates.append(key)
            bytes_freed += entry.size_bytes
            if bytes_freed >= bytes_needed:
                break
        
        return candidates

class PriorityEvictionPolicy(CacheEvictionPolicy):
    """Priority-based eviction policy (evict low priority first)"""
    
    def select_eviction_candidates(self, entries: Dict[str, CacheEntry], 
                                 bytes_needed: int) -> List[str]:
        """Select low priority entries for eviction"""
        if not entries:
            return []
        
        # Sort by priority (low first), then by last accessed
        sorted_entries = sorted(entries.items(), 
                              key=lambda x: (x[1].priority, x[1].last_accessed))
        
        candidates = []
        bytes_freed = 0
        
        for key, entry in sorted_entries:
            candidates.append(key)
            bytes_freed += entry.size_bytes
            if bytes_freed >= bytes_needed:
                break
        
        return candidates

class MemoryCache:
    """L1 in-memory cache layer"""
    
    def __init__(self, max_size_mb: float = 100.0, 
                 eviction_policy: Optional[CacheEvictionPolicy] = None):
        """
        Initialize memory cache
        
        Args:
            max_size_mb: Maximum cache size in MB
            eviction_policy: Cache eviction policy
        """
        self.max_size_bytes = int(max_size_mb * 1024 * 1024)
        self.eviction_policy = eviction_policy or LRUEvictionPolicy()
        
        self._entries: Dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        self._stats = CacheStats("MemoryCache", max_size_bytes=self.max_size_bytes)
    
    def _calculate_size(self, obj: Any) -> int:
        """Estimate object size in memory"""
        try:
            if isinstance(obj, np.ndarray):
                return obj.nbytes
            elif isinstance(obj, pd.DataFrame):
                return obj.memory_usage(deep=True).sum()
            elif isinstance(obj, (str, bytes)):
                return len(obj)
            else:
                # Use pickle size as approximation
                return len(pickle.dumps(obj))
        except Exception:
            return 1024  # Default fallback
    
    def _evict_if_needed(self, required_bytes: int):
        """Evict entries if needed to make space"""
        current_size = sum(entry.size_bytes for entry in self._entries.values())
        
        if current_size + required_bytes <= self.max_size_bytes:
            return  # No eviction needed
        
        bytes_needed = current_size + required_bytes - self.max_size_bytes
        
        # Remove expired entries first
        expired_keys = [key for key, entry in self._entries.items() if entry.is_expired]
        for key in expired_keys:
            entry = self._entries.pop(key)
            bytes_needed -= entry.size_bytes
            self._stats.evictions += 1
        
        if bytes_needed <= 0:
            return
        
        # Use eviction policy to select candidates
        candidates = self.eviction_policy.select_eviction_candidates(
            self._entries, bytes_needed)
        
        for key in candidates:
            if key in self._entries:
                entry = self._entries.pop(key)
                self._stats.evictions += 1
                logger.debug(f"Evicted cache entry: {key} ({entry.size_bytes} bytes)")
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        with self._lock:
            if key not in self._entries:
                self._stats.misses += 1
                return None
            
            entry = self._entries[key]
            
            # Check expiration
            if entry.is_expired:
                del self._entries[key]
                self._stats.misses += 1
                self._stats.evictions += 1
                return None
            
            # Update access info
            entry.touch()
            self._stats.hits += 1
            
            return entry.value
    
    def put(self, key: str, value: Any, ttl_seconds: Optional[float] = None, 
           priority: int = 1):
        """Put value into cache"""
        with self._lock:
            size_bytes = self._calculate_size(value)
            
            # Check if value is too large
            if size_bytes > self.max_size_bytes:
                logger.warning(f"Value too large for cache: {key} ({size_bytes} bytes)")
                return False
            
            # Remove existing entry if present
            if key in self._entries:
                old_entry = self._entries.pop(key)
                size_bytes -= old_entry.size_bytes  # Adjust for replacement
            
            # Evict if needed
            self._evict_if_needed(size_bytes)
            
            # Create and store entry
            entry = CacheEntry(
                key=key,
                value=value,
                size_bytes=size_bytes,
                access_count=0,
                last_accessed=time.time(),
                created_at=time.time(),
                ttl_seconds=ttl_seconds,
                priority=priority
            )
            
            self._entries[key] = entry
            return True
    
    def delete(self, key: str) -> bool:
        """Delete entry from cache"""
        with self._lock:
            if key in self._entries:
                del self._entries[key]
                return True
            return False
    
    def clear(self):
        """Clear all entries"""
        with self._lock:
            self._entries.clear()
    
    def get_stats(self) -> CacheStats:
        """Get cache statistics"""
        with self._lock:
            self._stats.size_bytes = sum(entry.size_bytes for entry in self._entries.values())
            self._stats.entry_count = len(self._entries)
            return self._stats

class FileCache:
    """L2 file-based cache layer"""
    
    def __init__(self, cache_dir: Path, max_size_mb: float = 500.0,
                 compression_enabled: bool = True):
        """
        Initialize file cache
        
        Args:
            cache_dir: Cache directory path
            max_size_mb: Maximum cache size in MB
            compression_enabled: Enable compression
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = int(max_size_mb * 1024 * 1024)
        self.compression_enabled = compression_enabled
        
        self._lock = threading.Lock()
        self._stats = CacheStats("FileCache", max_size_bytes=self.max_size_bytes)
        
        # Index file for metadata
        self.index_file = self.cache_dir / "cache_index.json"
        self._index: Dict[str, Dict[str, Any]] = {}
        self._load_index()
    
    def _load_index(self):
        """Load cache index from file"""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'r') as f:
                    self._index = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache index: {e}")
                self._index = {}
    
    def _save_index(self):
        """Save cache index to file"""
        try:
            with open(self.index_file, 'w') as f:
                json.dump(self._index, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save cache index: {e}")
    
    def _get_cache_path(self, key: str) -> Path:
        """Get file path for cache key"""
        # Use hash to avoid filesystem limitations
        key_hash = hashlib.md5(key.encode()).hexdigest()
        extension = ".gz" if self.compression_enabled else ".pkl"
        return self.cache_dir / f"{key_hash}{extension}"
    
    def _cleanup_expired(self):
        """Remove expired entries"""
        current_time = time.time()
        expired_keys = []
        
        for key, metadata in self._index.items():
            ttl = metadata.get('ttl_seconds')
            if ttl and (current_time - metadata['created_at']) > ttl:
                expired_keys.append(key)
        
        for key in expired_keys:
            self.delete(key)
    
    def _enforce_size_limit(self):
        """Enforce cache size limit"""
        total_size = sum(meta['size_bytes'] for meta in self._index.values())
        
        if total_size <= self.max_size_bytes:
            return
        
        # Sort by last accessed (LRU)
        sorted_items = sorted(self._index.items(), 
                            key=lambda x: x[1]['last_accessed'])
        
        bytes_to_remove = total_size - self.max_size_bytes
        
        for key, metadata in sorted_items:
            if bytes_to_remove <= 0:
                break
            
            self.delete(key)
            bytes_to_remove -= metadata['size_bytes']
            self._stats.evictions += 1
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from file cache"""
        with self._lock:
            if key not in self._index:
                self._stats.misses += 1
                return None
            
            metadata = self._index[key]
            cache_path = self._get_cache_path(key)
            
            if not cache_path.exists():
                # File missing, remove from index
                del self._index[key]
                self._save_index()
                self._stats.misses += 1
                return None
            
            # Check expiration
            ttl = metadata.get('ttl_seconds')
            if ttl and (time.time() - metadata['created_at']) > ttl:
                self.delete(key)
                self._stats.misses += 1
                return None
            
            try:
                # Load from file
                if self.compression_enabled and cache_path.suffix == '.gz':
                    with gzip.open(cache_path, 'rb') as f:
                        value = pickle.load(f)
                else:
                    with open(cache_path, 'rb') as f:
                        value = pickle.load(f)
                
                # Update access time
                metadata['last_accessed'] = time.time()
                metadata['access_count'] = metadata.get('access_count', 0) + 1
                self._save_index()
                
                self._stats.hits += 1
                return value
                
            except Exception as e:
                logger.error(f"Failed to load from file cache: {key} - {e}")
                self.delete(key)
                self._stats.misses += 1
                return None
    
    def put(self, key: str, value: Any, ttl_seconds: Optional[float] = None):
        """Put value into file cache"""
        with self._lock:
            try:
                cache_path = self._get_cache_path(key)
                
                # Serialize to file
                if self.compression_enabled:
                    with gzip.open(cache_path, 'wb') as f:
                        pickle.dump(value, f)
                else:
                    with open(cache_path, 'wb') as f:
                        pickle.dump(value, f)
                
                # Update index
                size_bytes = cache_path.stat().st_size
                current_time = time.time()
                
                self._index[key] = {
                    'size_bytes': size_bytes,
                    'created_at': current_time,
                    'last_accessed': current_time,
                    'access_count': 0,
                    'ttl_seconds': ttl_seconds
                }
                
                self._save_index()
                
                # Cleanup and enforce limits
                self._cleanup_expired()
                self._enforce_size_limit()
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to save to file cache: {key} - {e}")
                return False
    
    def delete(self, key: str) -> bool:
        """Delete entry from file cache"""
        with self._lock:
            try:
                if key in self._index:
                    cache_path = self._get_cache_path(key)
                    if cache_path.exists():
                        cache_path.unlink()
                    
                    del self._index[key]
                    self._save_index()
                    return True
                
            except Exception as e:
                logger.error(f"Failed to delete from file cache: {key} - {e}")
            
            return False
    
    def clear(self):
        """Clear all entries"""
        with self._lock:
            try:
                # Remove all cache files
                for cache_file in self.cache_dir.glob("*.pkl"):
                    cache_file.unlink()
                for cache_file in self.cache_dir.glob("*.gz"):
                    cache_file.unlink()
                
                # Clear index
                self._index.clear()
                self._save_index()
                
            except Exception as e:
                logger.error(f"Failed to clear file cache: {e}")
    
    def get_stats(self) -> CacheStats:
        """Get cache statistics"""
        with self._lock:
            self._stats.size_bytes = sum(meta['size_bytes'] for meta in self._index.values())
            self._stats.entry_count = len(self._index)
            return self._stats

class DatabaseCache:
    """L3 database-based cache layer for large datasets"""
    
    def __init__(self, db_path: Path, max_size_mb: float = 2000.0):
        """
        Initialize database cache
        
        Args:
            db_path: Database file path
            max_size_mb: Maximum cache size in MB
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = int(max_size_mb * 1024 * 1024)
        
        self._lock = threading.Lock()
        self._stats = CacheStats("DatabaseCache", max_size_bytes=self.max_size_bytes)
        
        self._init_database()
    
    def _init_database(self):
        """Initialize database schema"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    key TEXT PRIMARY KEY,
                    value BLOB NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    ttl_seconds REAL,
                    priority INTEGER DEFAULT 1
                )
            """)
            
            # Create index for performance
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_last_accessed 
                ON cache_entries(last_accessed)
            """)
            
            conn.commit()
    
    def _cleanup_expired(self, conn: sqlite3.Connection):
        """Remove expired entries"""
        current_time = time.time()
        conn.execute("""
            DELETE FROM cache_entries 
            WHERE ttl_seconds IS NOT NULL 
            AND (created_at + ttl_seconds) < ?
        """, (current_time,))
    
    def _enforce_size_limit(self, conn: sqlite3.Connection):
        """Enforce cache size limit"""
        # Get current total size
        result = conn.execute("SELECT SUM(size_bytes) FROM cache_entries").fetchone()
        total_size = result[0] if result[0] else 0
        
        if total_size <= self.max_size_bytes:
            return
        
        # Remove entries using LRU policy
        bytes_to_remove = total_size - self.max_size_bytes
        
        cursor = conn.execute("""
            SELECT key, size_bytes FROM cache_entries 
            ORDER BY last_accessed ASC
        """)
        
        keys_to_remove = []
        bytes_removed = 0
        
        for key, size_bytes in cursor:
            keys_to_remove.append(key)
            bytes_removed += size_bytes
            if bytes_removed >= bytes_to_remove:
                break
        
        if keys_to_remove:
            placeholders = ','.join('?' * len(keys_to_remove))
            conn.execute(f"DELETE FROM cache_entries WHERE key IN ({placeholders})", 
                        keys_to_remove)
            self._stats.evictions += len(keys_to_remove)
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from database cache"""
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.execute("""
                        SELECT value, ttl_seconds, created_at, access_count 
                        FROM cache_entries WHERE key = ?
                    """, (key,))
                    
                    result = cursor.fetchone()
                    if not result:
                        self._stats.misses += 1
                        return None
                    
                    value_blob, ttl_seconds, created_at, access_count = result
                    
                    # Check expiration
                    if ttl_seconds and (time.time() - created_at) > ttl_seconds:
                        conn.execute("DELETE FROM cache_entries WHERE key = ?", (key,))
                        conn.commit()
                        self._stats.misses += 1
                        return None
                    
                    # Update access info
                    conn.execute("""
                        UPDATE cache_entries 
                        SET last_accessed = ?, access_count = access_count + 1 
                        WHERE key = ?
                    """, (time.time(), key))
                    conn.commit()
                    
                    # Deserialize value
                    value = pickle.loads(value_blob)
                    self._stats.hits += 1
                    return value
                    
            except Exception as e:
                logger.error(f"Failed to get from database cache: {key} - {e}")
                self._stats.misses += 1
                return None
    
    def put(self, key: str, value: Any, ttl_seconds: Optional[float] = None, 
           priority: int = 1):
        """Put value into database cache"""
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    # Serialize value
                    value_blob = pickle.dumps(value)
                    size_bytes = len(value_blob)
                    current_time = time.time()
                    
                    # Insert or replace entry
                    conn.execute("""
                        INSERT OR REPLACE INTO cache_entries 
                        (key, value, size_bytes, created_at, last_accessed, 
                         access_count, ttl_seconds, priority)
                        VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    """, (key, value_blob, size_bytes, current_time, current_time, 
                         ttl_seconds, priority))
                    
                    # Cleanup and enforce limits
                    self._cleanup_expired(conn)
                    self._enforce_size_limit(conn)
                    
                    conn.commit()
                    return True
                    
            except Exception as e:
                logger.error(f"Failed to put to database cache: {key} - {e}")
                return False
    
    def delete(self, key: str) -> bool:
        """Delete entry from database cache"""
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.execute("DELETE FROM cache_entries WHERE key = ?", (key,))
                    conn.commit()
                    return cursor.rowcount > 0
                    
            except Exception as e:
                logger.error(f"Failed to delete from database cache: {key} - {e}")
                return False
    
    def clear(self):
        """Clear all entries"""
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute("DELETE FROM cache_entries")
                    conn.commit()
                    
            except Exception as e:
                logger.error(f"Failed to clear database cache: {e}")
    
    def get_stats(self) -> CacheStats:
        """Get cache statistics"""
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    # Get size and count
                    result = conn.execute("""
                        SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) 
                        FROM cache_entries
                    """).fetchone()
                    
                    self._stats.entry_count = result[0]
                    self._stats.size_bytes = result[1]
                    
            except Exception as e:
                logger.error(f"Failed to get database cache stats: {e}")
            
            return self._stats

class CacheManager:
    """
    Multi-layer cache manager with intelligent cache routing
    
    Implements a three-tier caching system:
    - L1: Fast in-memory cache for frequently accessed small data
    - L2: File-based cache for medium-sized data with persistence
    - L3: Database cache for large datasets with advanced querying
    """
    
    def __init__(self, cache_dir: Path, 
                 memory_cache_mb: float = 100.0,
                 file_cache_mb: float = 500.0,
                 database_cache_mb: float = 2000.0):
        """
        Initialize cache manager
        
        Args:
            cache_dir: Base cache directory
            memory_cache_mb: L1 memory cache size in MB
            file_cache_mb: L2 file cache size in MB  
            database_cache_mb: L3 database cache size in MB
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize cache layers
        self.memory_cache = MemoryCache(max_size_mb=memory_cache_mb)
        self.file_cache = FileCache(
            cache_dir=self.cache_dir / "file_cache",
            max_size_mb=file_cache_mb
        )
        self.database_cache = DatabaseCache(
            db_path=self.cache_dir / "cache.db",
            max_size_mb=database_cache_mb
        )
        
        # Cache routing thresholds (in bytes)
        self.small_data_threshold = 1024 * 1024  # 1MB
        self.medium_data_threshold = 50 * 1024 * 1024  # 50MB
        
        # Statistics
        self.access_stats = {
            'total_gets': 0,
            'total_puts': 0,
            'cache_hits': 0,
            'cache_misses': 0
        }
    
    def _estimate_size(self, value: Any) -> int:
        """Estimate value size for cache routing"""
        try:
            if isinstance(value, np.ndarray):
                return value.nbytes
            elif isinstance(value, pd.DataFrame):
                return value.memory_usage(deep=True).sum()
            elif isinstance(value, (str, bytes)):
                return len(value)
            else:
                # Quick estimation without full serialization
                return len(str(value)) * 4  # Rough estimate
        except Exception:
            return 1024
    
    def _select_cache_layer(self, size_bytes: int) -> str:
        """Select appropriate cache layer based on data size"""
        if size_bytes <= self.small_data_threshold:
            return "memory"
        elif size_bytes <= self.medium_data_threshold:
            return "file"
        else:
            return "database"
    
    def get(self, key: str, check_all_layers: bool = True) -> Optional[Any]:
        """
        Get value from cache hierarchy
        
        Args:
            key: Cache key
            check_all_layers: Check all layers if not found in preferred layer
            
        Returns:
            Cached value or None
        """
        self.access_stats['total_gets'] += 1
        
        # Try memory cache first (fastest)
        value = self.memory_cache.get(key)
        if value is not None:
            self.access_stats['cache_hits'] += 1
            return value
        
        if not check_all_layers:
            self.access_stats['cache_misses'] += 1
            return None
        
        # Try file cache
        value = self.file_cache.get(key)
        if value is not None:
            # Promote to memory cache if small enough
            size_bytes = self._estimate_size(value)
            if size_bytes <= self.small_data_threshold:
                self.memory_cache.put(key, value)
            
            self.access_stats['cache_hits'] += 1
            return value
        
        # Try database cache
        value = self.database_cache.get(key)
        if value is not None:
            # Promote to appropriate cache layer
            size_bytes = self._estimate_size(value)
            if size_bytes <= self.small_data_threshold:
                self.memory_cache.put(key, value)
            elif size_bytes <= self.medium_data_threshold:
                self.file_cache.put(key, value)
            
            self.access_stats['cache_hits'] += 1
            return value
        
        self.access_stats['cache_misses'] += 1
        return None
    
    def put(self, key: str, value: Any, ttl_seconds: Optional[float] = None,
           priority: int = 1, force_layer: Optional[str] = None) -> bool:
        """
        Put value into appropriate cache layer
        
        Args:
            key: Cache key
            value: Value to cache
            ttl_seconds: Time-to-live in seconds
            priority: Cache priority (1=low, 2=normal, 3=high)
            force_layer: Force specific cache layer
            
        Returns:
            Success status
        """
        self.access_stats['total_puts'] += 1
        
        size_bytes = self._estimate_size(value)
        layer = force_layer or self._select_cache_layer(size_bytes)
        
        success = False
        
        if layer == "memory":
            success = self.memory_cache.put(key, value, ttl_seconds, priority)
        elif layer == "file":
            success = self.file_cache.put(key, value, ttl_seconds)
        elif layer == "database":
            success = self.database_cache.put(key, value, ttl_seconds, priority)
        else:
            logger.error(f"Unknown cache layer: {layer}")
            return False
        
        # Also store in faster layers if possible and high priority
        if success and priority >= 2:
            if layer == "database" and size_bytes <= self.medium_data_threshold:
                self.file_cache.put(key, value, ttl_seconds)
            
            if size_bytes <= self.small_data_threshold:
                self.memory_cache.put(key, value, ttl_seconds, priority)
        
        return success
    
    def delete(self, key: str, all_layers: bool = True) -> bool:
        """
        Delete key from cache
        
        Args:
            key: Cache key
            all_layers: Delete from all layers
            
        Returns:
            Success status
        """
        success = False
        
        if all_layers:
            success |= self.memory_cache.delete(key)
            success |= self.file_cache.delete(key)
            success |= self.database_cache.delete(key)
        else:
            # Try each layer until found
            if self.memory_cache.delete(key):
                success = True
            elif self.file_cache.delete(key):
                success = True
            elif self.database_cache.delete(key):
                success = True
        
        return success
    
    def clear(self, layer: Optional[str] = None):
        """
        Clear cache entries
        
        Args:
            layer: Specific layer to clear (None = all layers)
        """
        if layer is None or layer == "memory":
            self.memory_cache.clear()
        
        if layer is None or layer == "file":
            self.file_cache.clear()
        
        if layer is None or layer == "database":
            self.database_cache.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics"""
        memory_stats = self.memory_cache.get_stats()
        file_stats = self.file_cache.get_stats()
        database_stats = self.database_cache.get_stats()
        
        total_hits = memory_stats.hits + file_stats.hits + database_stats.hits
        total_misses = memory_stats.misses + file_stats.misses + database_stats.misses
        total_requests = total_hits + total_misses
        
        return {
            'layers': {
                'memory': memory_stats,
                'file': file_stats,
                'database': database_stats
            },
            'overall': {
                'hit_ratio': total_hits / total_requests if total_requests > 0 else 0.0,
                'total_hits': total_hits,
                'total_misses': total_misses,
                'total_size_mb': (memory_stats.size_bytes + file_stats.size_bytes + 
                                database_stats.size_bytes) / 1024 / 1024,
                'total_entries': (memory_stats.entry_count + file_stats.entry_count + 
                                database_stats.entry_count)
            },
            'access_stats': self.access_stats.copy(),
            'thresholds': {
                'small_data_mb': self.small_data_threshold / 1024 / 1024,
                'medium_data_mb': self.medium_data_threshold / 1024 / 1024
            }
        }
    
    def optimize_caches(self):
        """Optimize cache performance"""
        # Force cleanup of expired entries
        current_time = time.time()
        
        # Memory cache cleanup is automatic
        # File cache cleanup happens on access
        
        # Get memory usage
        process = psutil.Process()
        memory_usage_mb = process.memory_info().rss / 1024 / 1024
        
        # If memory usage is high, be more aggressive with eviction
        if memory_usage_mb > 1024:  # 1GB threshold
            self.memory_cache.max_size_bytes = int(self.memory_cache.max_size_bytes * 0.8)
            logger.info("Reduced memory cache size due to high memory usage")
    
    @contextmanager
    def cached_computation(self, key: str, computation_func: Callable[[], Any],
                          ttl_seconds: Optional[float] = None, priority: int = 2):
        """
        Context manager for cached computations
        
        Args:
            key: Cache key
            computation_func: Function to compute value if not cached
            ttl_seconds: Time-to-live
            priority: Cache priority
            
        Yields:
            Computed or cached value
        """
        # Try to get from cache
        cached_value = self.get(key)
        if cached_value is not None:
            yield cached_value
            return
        
        # Compute value
        start_time = time.time()
        computed_value = computation_func()
        computation_time = time.time() - start_time
        
        # Cache the result
        self.put(key, computed_value, ttl_seconds, priority)
        
        logger.info(f"Computed and cached '{key}' in {computation_time:.3f}s")
        yield computed_value

def cached(key_func: Callable = None, ttl_seconds: Optional[float] = None,
           priority: int = 2, cache_manager: Optional[CacheManager] = None):
    """
    Decorator for automatic function result caching
    
    Args:
        key_func: Function to generate cache key from arguments
        ttl_seconds: Time-to-live for cached results
        priority: Cache priority
        cache_manager: Cache manager instance (uses global if None)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal cache_manager
            
            # Use default cache manager if not provided
            if cache_manager is None:
                cache_manager = getattr(wrapper, '_cache_manager', None)
                if cache_manager is None:
                    # Create default cache manager
                    import tempfile
                    temp_dir = Path(tempfile.gettempdir()) / "cir_cache"
                    cache_manager = CacheManager(temp_dir)
                    wrapper._cache_manager = cache_manager
            
            # Generate cache key
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                # Default key generation
                key_parts = [func.__name__]
                key_parts.extend(str(arg) for arg in args)
                key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
                cache_key = hashlib.md5("|".join(key_parts).encode()).hexdigest()
            
            # Try cache first
            cached_result = cache_manager.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Compute and cache result
            result = func(*args, **kwargs)
            cache_manager.put(cache_key, result, ttl_seconds, priority)
            
            return result
        
        return wrapper
    return decorator