#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot Factory Module for CIR Visualization System
Factory pattern implementation for managing and creating plotter instances

This module implements the factory pattern to provide centralized management
of all plotter types, enabling dynamic plotter selection, configuration,
and lifecycle management.

Author: AI Assistant
Date: 2025-08-31
"""

import importlib
from pathlib import Path
from typing import Dict, List, Optional, Type, Union, Any
from dataclasses import dataclass, field
import logging
from datetime import datetime
from abc import ABC

from .base_plotter import BasePlotter, PlotConfig, PlotResult, ThemeProvider, RenderingEngine

logger = logging.getLogger(__name__)

@dataclass
class PlotterRegistration:
    """Registration information for a plotter class"""
    name: str
    plotter_class: Type[BasePlotter]
    supported_types: List[str]
    priority: int = 0  # Higher priority plotters are preferred
    description: str = ""
    
    def can_handle(self, plot_type: str) -> bool:
        """Check if this plotter can handle the given plot type"""
        return plot_type in self.supported_types

@dataclass
class PlotRequest:
    """Request for plot generation"""
    plot_type: str
    data: Dict[str, Any]
    config: PlotConfig
    output_path: Path
    plotter_preference: Optional[str] = None
    
    def __post_init__(self):
        """Validate plot request after initialization"""
        if not self.plot_type:
            raise ValueError("Plot type cannot be empty")
        if not self.data:
            raise ValueError("Data cannot be empty")
        if not self.output_path:
            raise ValueError("Output path must be specified")

class PlotterRegistry:
    """Registry for managing plotter types and instances"""
    
    def __init__(self):
        self._registrations: Dict[str, PlotterRegistration] = {}
        self._instances: Dict[str, BasePlotter] = {}
        self._type_to_plotters: Dict[str, List[str]] = {}
    
    def register(self, name: str, plotter_class: Type[BasePlotter], 
                priority: int = 0, description: str = "") -> None:
        """
        Register a plotter class
        
        Args:
            name: Unique name for the plotter
            plotter_class: Plotter class to register
            priority: Priority for selection (higher = preferred)
            description: Human-readable description
        """
        # Create dummy instance to get supported types
        try:
            dummy_instance = plotter_class()
            supported_types = dummy_instance.get_supported_plot_types()
        except Exception as e:
            logger.error(f"Failed to determine supported types for {name}: {e}")
            supported_types = []
        
        registration = PlotterRegistration(
            name=name,
            plotter_class=plotter_class,
            supported_types=supported_types,
            priority=priority,
            description=description
        )
        
        self._registrations[name] = registration
        
        # Update type-to-plotters mapping
        for plot_type in supported_types:
            if plot_type not in self._type_to_plotters:
                self._type_to_plotters[plot_type] = []
            
            # Insert maintaining priority order (highest first)
            plotters_for_type = self._type_to_plotters[plot_type]
            inserted = False
            
            for i, existing_name in enumerate(plotters_for_type):
                existing_priority = self._registrations[existing_name].priority
                if priority > existing_priority:
                    plotters_for_type.insert(i, name)
                    inserted = True
                    break
            
            if not inserted:
                plotters_for_type.append(name)
        
        logger.info(f"Registered plotter '{name}' with types: {supported_types}")
    
    def unregister(self, name: str) -> None:
        """Unregister a plotter"""
        if name in self._registrations:
            # Remove from type mappings
            registration = self._registrations[name]
            for plot_type in registration.supported_types:
                if plot_type in self._type_to_plotters:
                    try:
                        self._type_to_plotters[plot_type].remove(name)
                        if not self._type_to_plotters[plot_type]:
                            del self._type_to_plotters[plot_type]
                    except ValueError:
                        pass
            
            # Remove instance if cached
            if name in self._instances:
                del self._instances[name]
            
            # Remove registration
            del self._registrations[name]
            logger.info(f"Unregistered plotter '{name}'")
    
    def get_plotters_for_type(self, plot_type: str) -> List[str]:
        """Get list of plotter names that can handle the given type"""
        return self._type_to_plotters.get(plot_type, [])
    
    def get_supported_types(self) -> List[str]:
        """Get all supported plot types across all registered plotters"""
        return list(self._type_to_plotters.keys())
    
    def get_registrations(self) -> Dict[str, PlotterRegistration]:
        """Get all plotter registrations"""
        return self._registrations.copy()
    
    def create_instance(self, name: str, theme_provider: Optional[ThemeProvider] = None,
                       rendering_engine: Optional[RenderingEngine] = None,
                       cache: bool = True) -> Optional[BasePlotter]:
        """
        Create or retrieve plotter instance
        
        Args:
            name: Name of registered plotter
            theme_provider: Theme provider for styling
            rendering_engine: Rendering engine
            cache: Whether to cache the instance
            
        Returns:
            Plotter instance or None if not found
        """
        if cache and name in self._instances:
            return self._instances[name]
        
        if name not in self._registrations:
            logger.error(f"Plotter '{name}' not registered")
            return None
        
        registration = self._registrations[name]
        
        try:
            instance = registration.plotter_class(
                theme_provider=theme_provider,
                rendering_engine=rendering_engine
            )
            
            if cache:
                self._instances[name] = instance
            
            logger.debug(f"Created instance of plotter '{name}'")
            return instance
            
        except Exception as e:
            logger.error(f"Failed to create instance of plotter '{name}': {e}")
            return None

class PlotFactory:
    """
    Factory for creating and managing plots across multiple plotter types
    
    Provides a unified interface for plot generation while handling
    plotter selection, instance management, and error recovery.
    """
    
    def __init__(self, theme_provider: Optional[ThemeProvider] = None,
                 rendering_engine: Optional[RenderingEngine] = None):
        """
        Initialize plot factory
        
        Args:
            theme_provider: Default theme provider for all plotters
            rendering_engine: Default rendering engine for all plotters
        """
        self.registry = PlotterRegistry()
        self.theme_provider = theme_provider
        self.rendering_engine = rendering_engine
        self._auto_discovery_enabled = True
        
        # Register built-in plotters
        self._register_builtin_plotters()
    
    def _register_builtin_plotters(self) -> None:
        """Register built-in plotter types"""
        try:
            # Import and register built-in plotters when they're available
            from ..plotters.cir_plotter import CIRPlotter
            self.registry.register("cir", CIRPlotter, priority=100, 
                                 description="CIR impulse response plots")
        except ImportError:
            logger.debug("CIR plotter not available yet")
        
        try:
            from ..plotters.angle_plotter import AnglePlotter
            self.registry.register("angle", AnglePlotter, priority=100,
                                 description="Angle analysis plots")
        except ImportError:
            logger.debug("Angle plotter not available yet")
        
        try:
            from ..plotters.power_plotter import PowerPlotter
            self.registry.register("power", PowerPlotter, priority=100,
                                 description="Power analysis plots")
        except ImportError:
            logger.debug("Power plotter not available yet")
        
        try:
            from ..plotters.comparison_plotter import ComparisonPlotter
            self.registry.register("comparison", ComparisonPlotter, priority=100,
                                 description="Comparison analysis plots")
        except ImportError:
            logger.debug("Comparison plotter not available yet")
        
        try:
            from ..plotters.statistics_plotter import StatisticsPlotter
            self.registry.register("statistics", StatisticsPlotter, priority=100,
                                 description="Statistical analysis plots")
        except ImportError:
            logger.debug("Statistics plotter not available yet")
        
        try:
            from ..plotters.relationship_plotter import RelationshipPlotter
            self.registry.register("relationship", RelationshipPlotter, priority=100,
                                 description="Multi-dimensional relationship plots")
        except ImportError:
            logger.debug("Relationship plotter not available yet")
    
    def register_plotter(self, name: str, plotter_class: Type[BasePlotter],
                        priority: int = 0, description: str = "") -> None:
        """Register a custom plotter class"""
        self.registry.register(name, plotter_class, priority, description)
    
    def create_plot(self, request: PlotRequest) -> PlotResult:
        """
        Create a plot based on the request
        
        Args:
            request: Plot generation request
            
        Returns:
            PlotResult with generation status and output paths
        """
        start_time = datetime.now()
        
        # Find suitable plotter
        plotter = self._select_plotter(request)
        if not plotter:
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=f"No plotter available for type '{request.plot_type}'"
            )
        
        # Validate data compatibility
        if not plotter.can_handle_data(request.data):
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=f"Data incompatible with selected plotter"
            )
        
        try:
            # Generate plot
            result = plotter.generate_plot(
                request.plot_type, 
                request.data, 
                request.config, 
                request.output_path
            )
            
            # Add timing information
            end_time = datetime.now()
            result.generation_time_ms = (end_time - start_time).total_seconds() * 1000
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to generate plot '{request.plot_type}': {e}")
            return PlotResult(
                success=False,
                output_paths=[],
                error_message=str(e),
                generation_time_ms=(datetime.now() - start_time).total_seconds() * 1000
            )
    
    def create_multiple_plots(self, requests: List[PlotRequest]) -> Dict[str, PlotResult]:
        """
        Create multiple plots efficiently
        
        Args:
            requests: List of plot requests
            
        Returns:
            Dictionary mapping request identifier to PlotResult
        """
        results = {}
        
        for i, request in enumerate(requests):
            request_id = f"{request.plot_type}_{i}"
            try:
                result = self.create_plot(request)
                results[request_id] = result
                
                if result.success:
                    logger.info(f"Successfully generated plot: {request_id}")
                else:
                    logger.warning(f"Failed to generate plot: {request_id} - {result.error_message}")
                    
            except Exception as e:
                logger.error(f"Exception creating plot {request_id}: {e}")
                results[request_id] = PlotResult(
                    success=False,
                    output_paths=[],
                    error_message=str(e)
                )
        
        return results
    
    def get_available_plot_types(self) -> Dict[str, List[str]]:
        """
        Get available plot types organized by plotter
        
        Returns:
            Dictionary mapping plotter name to supported plot types
        """
        available_types = {}
        
        for name, registration in self.registry.get_registrations().items():
            available_types[name] = registration.supported_types
        
        return available_types
    
    def get_plot_type_info(self, plot_type: str) -> Dict[str, Any]:
        """
        Get information about a specific plot type
        
        Args:
            plot_type: Plot type to query
            
        Returns:
            Dictionary with plot type information
        """
        plotters = self.registry.get_plotters_for_type(plot_type)
        
        if not plotters:
            return {
                "available": False,
                "plotters": [],
                "recommended": None
            }
        
        # Get recommended plotter (highest priority)
        recommended = plotters[0] if plotters else None
        registrations = self.registry.get_registrations()
        
        plotter_info = []
        for plotter_name in plotters:
            if plotter_name in registrations:
                reg = registrations[plotter_name]
                plotter_info.append({
                    "name": plotter_name,
                    "priority": reg.priority,
                    "description": reg.description
                })
        
        return {
            "available": True,
            "plotters": plotter_info,
            "recommended": recommended
        }
    
    def _select_plotter(self, request: PlotRequest) -> Optional[BasePlotter]:
        """
        Select appropriate plotter for the request
        
        Args:
            request: Plot request
            
        Returns:
            Selected plotter instance or None
        """
        # Use preference if specified and available
        if request.plotter_preference:
            instance = self.registry.create_instance(
                request.plotter_preference,
                self.theme_provider,
                self.rendering_engine
            )
            
            if instance and request.plot_type in instance.get_supported_plot_types():
                return instance
            else:
                logger.warning(f"Preferred plotter '{request.plotter_preference}' "
                             f"cannot handle type '{request.plot_type}'")
        
        # Find best available plotter
        candidate_names = self.registry.get_plotters_for_type(request.plot_type)
        
        for plotter_name in candidate_names:
            instance = self.registry.create_instance(
                plotter_name,
                self.theme_provider,
                self.rendering_engine
            )
            
            if instance:
                return instance
        
        return None
    
    def cleanup(self) -> None:
        """Cleanup factory resources"""
        # Clear cached instances
        self.registry._instances.clear()
        logger.info("Plot factory cleanup completed")

# Global factory instance
_global_factory: Optional[PlotFactory] = None

def get_plot_factory(theme_provider: Optional[ThemeProvider] = None,
                    rendering_engine: Optional[RenderingEngine] = None) -> PlotFactory:
    """
    Get global plot factory instance
    
    Args:
        theme_provider: Theme provider (only used on first call)
        rendering_engine: Rendering engine (only used on first call)
        
    Returns:
        Global PlotFactory instance
    """
    global _global_factory
    
    if _global_factory is None:
        _global_factory = PlotFactory(theme_provider, rendering_engine)
    
    return _global_factory

def reset_plot_factory() -> None:
    """Reset global plot factory (useful for testing)"""
    global _global_factory
    
    if _global_factory:
        _global_factory.cleanup()
    
    _global_factory = None