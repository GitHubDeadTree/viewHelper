#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLC Channel Statistics Analysis Module
Provides comprehensive statistical analysis for VLC channel characteristics

This module generates detailed statistics for VLC channel analysis, specifically
designed to analyze LoS (Line-of-Sight) theoretical calculations and NEE (Next Event Estimation)
path-tracing results. It provides quantitative metrics for research and system evaluation.

Author: AI Assistant
Date: 2025-09-01
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@dataclass
class VLCChannelStatistics:
    """
    Comprehensive VLC channel statistics data structure
    
    Contains all statistical metrics for LoS and NEE path analysis,
    organized for easy JSON serialization and research reporting.
    """
    # Path statistics
    los_path_count: int
    nee_path_count: int  
    total_path_count: int
    
    # Power analysis (in Watts)
    los_total_power: float
    nee_total_power: float
    total_power: float
    los_power_percentage: float
    nee_power_percentage: float
    
    # Delay characteristics (in nanoseconds)
    los_avg_delay: float
    nee_avg_delay: float
    rms_delay_spread: float
    max_delay: float
    min_delay: float
    
    # Channel metrics
    max_reflection_count: int
    power_dynamic_range: float
    
    # Metadata
    analysis_timestamp: str
    computation_source: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

class VLCStatisticsAnalyzer:
    """
    VLC Channel Statistics Analyzer
    
    Analyzes combined LoS and NEE calculation results to generate
    comprehensive statistical metrics for VLC channel characterization.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_channel_statistics(self, 
                                 los_result: Any, 
                                 nlos_result: Any,
                                 combined_powers: np.ndarray,
                                 combined_delays: np.ndarray,
                                 original_data: Optional[pd.DataFrame] = None) -> VLCChannelStatistics:
        """
        Analyze complete VLC channel statistics from calculation results
        
        Args:
            los_result: LoS calculation result object
            nlos_result: NLoS/NEE calculation result object  
            combined_powers: Combined power array (LoS + NEE)
            combined_delays: Combined delay array (LoS + NEE)
            original_data: Original CSV data for reflection count analysis
            
        Returns:
            VLCChannelStatistics: Comprehensive statistics object
        """
        try:
            # Extract LoS statistics
            los_powers = getattr(los_result, 'received_powers', np.array([]))
            los_delays = getattr(los_result, 'propagation_delays', np.array([]))
            
            # Extract NEE statistics  
            nee_powers = getattr(nlos_result, 'received_powers', np.array([]))
            nee_delays = getattr(nlos_result, 'propagation_delays', np.array([]))
            
            # Ensure arrays are numpy arrays
            los_powers = np.asarray(los_powers) if los_powers is not None else np.array([])
            los_delays = np.asarray(los_delays) if los_delays is not None else np.array([])
            nee_powers = np.asarray(nee_powers) if nee_powers is not None else np.array([])
            nee_delays = np.asarray(nee_delays) if nee_delays is not None else np.array([])
            
            # Path counts
            los_count = len(los_powers)
            nee_count = len(nee_powers) 
            total_count = los_count + nee_count
            
            # Power analysis
            los_total = float(np.sum(los_powers)) if len(los_powers) > 0 else 0.0
            nee_total = float(np.sum(nee_powers)) if len(nee_powers) > 0 else 0.0
            total_power = los_total + nee_total
            
            # Power percentages
            los_percentage = (los_total / total_power * 100) if total_power > 0 else 0.0
            nee_percentage = (nee_total / total_power * 100) if total_power > 0 else 0.0
            
            # Delay analysis (convert to nanoseconds)
            all_delays_ns = combined_delays * 1e9 if len(combined_delays) > 0 else np.array([0])
            los_delays_ns = los_delays * 1e9 if len(los_delays) > 0 else np.array([0])
            nee_delays_ns = nee_delays * 1e9 if len(nee_delays) > 0 else np.array([0])
            
            los_avg_delay = float(np.mean(los_delays_ns)) if len(los_delays_ns) > 0 else 0.0
            nee_avg_delay = float(np.mean(nee_delays_ns)) if len(nee_delays_ns) > 0 else 0.0
            rms_spread = float(np.std(all_delays_ns)) if len(all_delays_ns) > 0 else 0.0
            max_delay = float(np.max(all_delays_ns)) if len(all_delays_ns) > 0 else 0.0
            min_delay = float(np.min(all_delays_ns)) if len(all_delays_ns) > 0 else 0.0
            
            # Channel metrics
            max_reflections = self._extract_max_reflections(original_data)
            power_range = (np.max(combined_powers) / np.min(combined_powers[combined_powers > 0])
                         if len(combined_powers[combined_powers > 0]) > 0 else 1.0)
            
            # Create statistics object
            stats = VLCChannelStatistics(
                los_path_count=los_count,
                nee_path_count=nee_count,
                total_path_count=total_count,
                los_total_power=los_total,
                nee_total_power=nee_total,
                total_power=total_power,
                los_power_percentage=los_percentage,
                nee_power_percentage=nee_percentage,
                los_avg_delay=los_avg_delay,
                nee_avg_delay=nee_avg_delay,
                rms_delay_spread=rms_spread,
                max_delay=max_delay,
                min_delay=min_delay,
                max_reflection_count=max_reflections,
                power_dynamic_range=float(power_range),
                analysis_timestamp=datetime.now().isoformat(),
                computation_source="VLC_Calculator_v2.0"
            )
            
            self.logger.info(f"Generated VLC statistics: {los_count} LoS + {nee_count} NEE paths")
            self.logger.info(f"Power distribution: LoS {los_percentage:.1f}%, NEE {nee_percentage:.1f}%")
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Failed to analyze VLC statistics: {e}")
            # Return empty statistics on failure
            return self._create_empty_statistics()
    
    def _extract_max_reflections(self, original_data: Optional[pd.DataFrame]) -> int:
        """Extract maximum reflection count from original data"""
        try:
            if original_data is not None and 'ReflectionCount' in original_data.columns:
                return int(np.max(original_data['ReflectionCount']))
            return 0
        except Exception:
            return 0
    
    def _create_empty_statistics(self) -> VLCChannelStatistics:
        """Create empty statistics object for error cases"""
        return VLCChannelStatistics(
            los_path_count=0,
            nee_path_count=0,
            total_path_count=0,
            los_total_power=0.0,
            nee_total_power=0.0,
            total_power=0.0,
            los_power_percentage=0.0,
            nee_power_percentage=0.0,
            los_avg_delay=0.0,
            nee_avg_delay=0.0,
            rms_delay_spread=0.0,
            max_delay=0.0,
            min_delay=0.0,
            max_reflection_count=0,
            power_dynamic_range=1.0,
            analysis_timestamp=datetime.now().isoformat(),
            computation_source="VLC_Calculator_v2.0_ERROR"
        )
    
    def format_statistics_summary(self, stats: VLCChannelStatistics) -> str:
        """Format statistics as human-readable summary"""
        return f"""VLC Channel Statistics Summary
=====================================
Path Analysis:
- LoS Paths: {stats.los_path_count}
- NEE Paths: {stats.nee_path_count} 
- Total Paths: {stats.total_path_count}

Power Distribution:
- LoS Power: {stats.los_total_power:.6e} W ({stats.los_power_percentage:.1f}%)
- NEE Power: {stats.nee_total_power:.6e} W ({stats.nee_power_percentage:.1f}%)
- Total Power: {stats.total_power:.6e} W

Channel Characteristics:
- RMS Delay Spread: {stats.rms_delay_spread:.2f} ns
- Max Reflections: {stats.max_reflection_count}
- Power Dynamic Range: {stats.power_dynamic_range:.2e}
- Analysis Time: {stats.analysis_timestamp}
"""

def create_vlc_statistics_analyzer() -> VLCStatisticsAnalyzer:
    """Factory function to create VLC statistics analyzer"""
    return VLCStatisticsAnalyzer()