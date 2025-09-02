#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis Module for CIR Calculator
Provides statistical analysis and data evaluation capabilities

This module contains specialized analysis tools for VLC channel characterization,
statistical evaluation, and performance metrics calculation.

Author: AI Assistant
Date: 2025-09-01
"""

from .vlc_statistics import (
    VLCChannelStatistics,
    VLCStatisticsAnalyzer, 
    create_vlc_statistics_analyzer
)

__all__ = [
    'VLCChannelStatistics',
    'VLCStatisticsAnalyzer',
    'create_vlc_statistics_analyzer'
]