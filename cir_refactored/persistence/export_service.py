#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export Service Module for CIR Calculator
Provides comprehensive data export functionality for analysis results

This module implements flexible data export services supporting multiple formats,
automated report generation, statistical summaries, and data visualization exports
to enable seamless integration with external analysis tools and workflows.

Author: AI Assistant
Date: 2025-01-22
"""

import numpy as np
import pandas as pd
import json
import csv
import h5py
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Protocol
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import logging
from datetime import datetime
import zipfile
import tempfile
import base64

logger = logging.getLogger(__name__)

@dataclass 
class ExportMetadata:
    """Metadata for exported data"""
    export_id: str
    source_name: str
    export_format: str
    created_at: str
    file_size_bytes: int
    checksum: str
    description: str = ""
    tags: List[str] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []

@dataclass
class ExportConfiguration:
    """Configuration for export operations"""
    include_metadata: bool = True
    include_statistics: bool = True
    include_raw_data: bool = True
    compression_enabled: bool = True
    decimal_precision: int = 6
    date_format: str = "%Y-%m-%d %H:%M:%S"
    custom_headers: Dict[str, str] = None
    
    def __post_init__(self):
        if self.custom_headers is None:
            self.custom_headers = {}

class ExportFormat(Protocol):
    """Protocol for export format handlers"""
    
    def export(self, data: Any, file_path: Path, config: ExportConfiguration) -> ExportMetadata:
        """Export data to file"""
        ...
    
    def get_file_extension(self) -> str:
        """Get file extension for this format"""
        ...

class CSVExporter:
    """CSV format exporter"""
    
    def get_file_extension(self) -> str:
        return ".csv"
    
    def export(self, data: Any, file_path: Path, config: ExportConfiguration) -> ExportMetadata:
        """Export data to CSV format"""
        try:
            if isinstance(data, pd.DataFrame):
                # Export DataFrame directly
                data.to_csv(
                    file_path,
                    index=True,
                    float_format=f'%.{config.decimal_precision}f'
                )

            elif isinstance(data, dict) and 'cir_discrete' in data:
                # Export CIR results - handle different array lengths

                # Separate time-domain CIR and path data (different lengths)
                cir_data = {}
                if 'time_axis' in data and data['time_axis'] is not None:
                    cir_data['Time_ns'] = np.array(data['time_axis']) * 1e9
                if 'cir_discrete' in data and data['cir_discrete'] is not None:
                    cir_data['CIR_Power_W'] = data['cir_discrete']

                path_data = {}
                if 'received_powers' in data and data['received_powers'] is not None:
                    path_data['Received_Powers_W'] = data['received_powers']
                if 'propagation_delays' in data and data['propagation_delays'] is not None:
                    path_data['Propagation_Delays_s'] = data['propagation_delays']
                if 'path_gains' in data and data['path_gains'] is not None:
                    path_data['Path_Gains'] = data['path_gains']

                # Create separate files for different data types
                if cir_data:
                    cir_df = pd.DataFrame(cir_data)
                    # Construct CIR file path properly
                    base_name = file_path.stem
                    cir_path = file_path.parent / f"{base_name}_cir.csv"
                    cir_df.to_csv(cir_path, index=False, float_format=f'%.{config.decimal_precision}f')

                # Use path data for main export (more relevant for analysis)
                if path_data:
                    df_data = path_data
                else:
                    df_data = cir_data if cir_data else {'time': [0], 'power': [0]}

                df = pd.DataFrame(df_data)
                df.to_csv(
                    file_path,
                    index=False,
                    float_format=f'%.{config.decimal_precision}f'
                )

            elif isinstance(data, dict) and 'reflection_cir_data' in data:
                # NEW: Export reflection-count-based CIR data
                return self.export_cir_by_reflection_count(data, file_path, config)

            elif isinstance(data, np.ndarray):
                # Export numpy array
                if data.ndim == 1:
                    df = pd.DataFrame({'Values': data})
                elif data.ndim == 2:
                    df = pd.DataFrame(data)
                else:
                    # Flatten higher dimensional arrays
                    df = pd.DataFrame({'Values': data.flatten()})

                df.to_csv(
                    file_path,
                    index=False,
                    float_format=f'%.{config.decimal_precision}f'
                )

            else:
                raise ValueError(f"Unsupported data type for CSV export: {type(data)}")

            # Calculate checksum
            import hashlib
            with open(file_path, 'rb') as f:
                checksum = hashlib.md5(f.read()).hexdigest()

            return ExportMetadata(
                export_id=f"csv_{int(datetime.now().timestamp())}",
                source_name=file_path.stem,
                export_format="CSV",
                created_at=datetime.now().isoformat(),
                file_size_bytes=file_path.stat().st_size,
                checksum=checksum,
                description="CSV export of calculation results"
            )

        except Exception as e:
            logger.error(f"CSV export failed: {e}")
            raise

    def export_cir_by_reflection_count(self, data: Dict[str, Any], base_file_path: Path,
                                     config: ExportConfiguration) -> ExportMetadata:
        """
        Export CIR data separated by reflection count

        Creates multiple CSV files:
        - {base_name}_CIR_Results.csv: Combined CIR from all reflection counts
        - {base_name}_reflection_{count}_cir.csv: Individual reflection count CIR
        - {base_name}_reflection_stats.csv: Reflection count statistics

        Args:
            data: Dictionary containing reflection_cir_data and optionally reflection_stats
            base_file_path: Base file path for naming output files
            config: Export configuration

        Returns:
            ExportMetadata for the main combined CIR file
        """
        try:
            reflection_cir_data = data['reflection_cir_data']
            base_name = base_file_path.stem
            output_dir = base_file_path.parent

            logger.info(f"Exporting CIR data for {len(reflection_cir_data)} reflection counts")

            # Combine all reflection counts for main CIR file
            if reflection_cir_data:
                # Get the time axis (should be the same for all reflection counts)
                time_axis = None
                combined_cir = None

                for refl_count, (t_axis, cir_values) in reflection_cir_data.items():
                    if time_axis is None:
                        time_axis = t_axis
                        combined_cir = np.zeros_like(cir_values)

                    combined_cir += cir_values

                    # Export individual reflection count CIR
                    refl_data = pd.DataFrame({
                        'Time_ns': t_axis * 1e9,
                        'CIR_Power_W': cir_values
                    })

                    refl_file_path = output_dir / f"{base_name}_reflection_{refl_count}_cir.csv"
                    refl_data.to_csv(
                        refl_file_path,
                        index=False,
                        float_format='%.12e'  # Use scientific notation to preserve small values
                    )

                    logger.debug(f"Exported reflection count {refl_count} CIR: {refl_file_path}")

                # Export combined CIR file
                combined_data = pd.DataFrame({
                    'Time_ns': time_axis * 1e9,
                    'CIR_Power_W': combined_cir
                })

                main_file_path = output_dir / f"{base_name}_CIR_Results.csv"
                combined_data.to_csv(
                    main_file_path,
                    index=False,
                    float_format=f'%.{config.decimal_precision}f'
                )

                logger.info(f"Exported combined CIR: {main_file_path}")

            # Export reflection count statistics if available
            if 'reflection_stats' in data:
                stats = data['reflection_stats']

                if 'reflection_distribution' in stats:
                    # Create enhanced statistics CSV with power information
                    stats_data = []
                    total_power_all_reflections = 0.0

                    # Calculate total power from CIR data for percentage calculation
                    for refl_count, (t_axis, cir_values) in reflection_cir_data.items():
                        total_power_all_reflections += np.sum(cir_values)

                    for refl_count, info in stats['reflection_distribution'].items():
                        # Get power for this reflection count from CIR data
                        refl_power = 0.0
                        if refl_count in reflection_cir_data:
                            _, cir_values = reflection_cir_data[refl_count]
                            refl_power = np.sum(cir_values)

                        # Calculate power percentage
                        power_percentage = (refl_power / total_power_all_reflections * 100) if total_power_all_reflections > 0 else 0.0

                        stats_data.append({
                            'Reflection_Count': refl_count,
                            'Path_Count': info['path_count'],
                            'Path_Percentage': info['percentage'],
                            'Total_Power_W': refl_power,
                            'Power_Percentage': power_percentage,
                            'Average_Power_Per_Path_W': refl_power / info['path_count'] if info['path_count'] > 0 else 0.0
                        })

                    stats_df = pd.DataFrame(stats_data)
                    stats_file_path = output_dir / f"{base_name}_reflection_stats.csv"
                    stats_df.to_csv(
                        stats_file_path,
                        index=False,
                        float_format='%.12e'  # Use scientific notation to preserve small values
                    )

                    logger.info(f"Exported enhanced reflection statistics: {stats_file_path}")
                    logger.info(f"Statistics include power data for {len(stats_data)} reflection levels")

            # Calculate checksum for main file
            import hashlib
            with open(main_file_path, 'rb') as f:
                checksum = hashlib.md5(f.read()).hexdigest()

            return ExportMetadata(
                export_id=f"reflection_csv_{int(datetime.now().timestamp())}",
                source_name=base_name,
                export_format="CSV_Reflection_Count",
                created_at=datetime.now().isoformat(),
                file_size_bytes=main_file_path.stat().st_size,
                checksum=checksum,
                description=f"Reflection-count-based CIR export with {len(reflection_cir_data)} reflection levels"
            )

        except Exception as e:
            logger.error(f"Reflection-count CSV export failed: {e}")
            raise

class JSONExporter:
    """JSON format exporter"""
    
    def get_file_extension(self) -> str:
        return ".json"
    
    def _convert_numpy_types(self, obj):
        """Convert numpy types to Python native types"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    def export(self, data: Any, file_path: Path, config: ExportConfiguration) -> ExportMetadata:
        """Export data to JSON format"""
        try:
            # Convert data to JSON-serializable format
            if isinstance(data, pd.DataFrame):
                # Convert DataFrame to dict with proper orientation
                json_data = {
                    'data': data.to_dict(orient='records'),
                    'columns': list(data.columns),
                    'index': list(data.index),
                    'shape': list(data.shape)
                }
                
            elif hasattr(data, 'to_dict'):
                # For custom objects with to_dict method
                json_data = data.to_dict()
                
            else:
                # Generic data conversion
                json_data = self._convert_numpy_types(data)
            
            # Add metadata if requested
            if config.include_metadata:
                json_data = {
                    'metadata': {
                        'exported_at': datetime.now().strftime(config.date_format),
                        'precision': config.decimal_precision,
                        'format_version': '1.0'
                    },
                    'data': json_data
                }
            
            # Write to file
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            # Calculate checksum
            import hashlib
            with open(file_path, 'rb') as f:
                checksum = hashlib.md5(f.read()).hexdigest()
            
            return ExportMetadata(
                export_id=f"json_{int(datetime.now().timestamp())}",
                source_name=file_path.stem,
                export_format="JSON",
                created_at=datetime.now().isoformat(),
                file_size_bytes=file_path.stat().st_size,
                checksum=checksum,
                description="JSON export with metadata"
            )
            
        except Exception as e:
            logger.error(f"JSON export failed: {e}")
            raise

class HDF5Exporter:
    """HDF5 format exporter for large datasets"""
    
    def get_file_extension(self) -> str:
        return ".h5"
    
    def export(self, data: Any, file_path: Path, config: ExportConfiguration) -> ExportMetadata:
        """Export data to HDF5 format"""
        try:
            with h5py.File(file_path, 'w') as f:
                if isinstance(data, pd.DataFrame):
                    # Export DataFrame
                    group = f.create_group('dataframe')
                    for column in data.columns:
                        group.create_dataset(
                            column, 
                            data=data[column].values,
                            compression='gzip' if config.compression_enabled else None
                        )
                    group.attrs['columns'] = [str(c) for c in data.columns]
                    group.attrs['index'] = data.index.values
                    
                elif isinstance(data, dict):
                    # Export dictionary of arrays
                    for key, value in data.items():
                        if isinstance(value, (np.ndarray, list)):
                            f.create_dataset(
                                key,
                                data=np.array(value),
                                compression='gzip' if config.compression_enabled else None
                            )
                        elif isinstance(value, (int, float, str)):
                            f.attrs[key] = value
                        else:
                            # Convert to string for complex types
                            f.attrs[key] = str(value)
                            
                elif isinstance(data, np.ndarray):
                    # Export single array
                    f.create_dataset(
                        'data',
                        data=data,
                        compression='gzip' if config.compression_enabled else None
                    )
                
                else:
                    raise ValueError(f"Unsupported data type for HDF5 export: {type(data)}")
                
                # Add metadata
                if config.include_metadata:
                    f.attrs['exported_at'] = datetime.now().isoformat()
                    f.attrs['precision'] = config.decimal_precision
                    f.attrs['format_version'] = '1.0'
                    f.attrs['compression_enabled'] = config.compression_enabled
            
            # Calculate checksum
            import hashlib
            with open(file_path, 'rb') as f:
                checksum = hashlib.md5(f.read()).hexdigest()
            
            return ExportMetadata(
                export_id=f"hdf5_{int(datetime.now().timestamp())}",
                source_name=file_path.stem,
                export_format="HDF5",
                created_at=datetime.now().isoformat(),
                file_size_bytes=file_path.stat().st_size,
                checksum=checksum,
                description="HDF5 export with compression"
            )
            
        except Exception as e:
            logger.error(f"HDF5 export failed: {e}")
            raise

class ExcelExporter:
    """Excel format exporter"""
    
    def get_file_extension(self) -> str:
        return ".xlsx"
    
    def export(self, data: Any, file_path: Path, config: ExportConfiguration) -> ExportMetadata:
        """Export data to Excel format"""
        try:
            import openpyxl
            from openpyxl.utils.dataframe import dataframe_to_rows
            from openpyxl.styles import Font, PatternFill
            
            wb = openpyxl.Workbook()
            
            if isinstance(data, pd.DataFrame):
                # Single DataFrame export
                ws = wb.active
                ws.title = "Data"
                
                # Write DataFrame to worksheet
                for r in dataframe_to_rows(data, index=True, header=True):
                    ws.append(r)
                
                # Format headers
                header_font = Font(bold=True)
                header_fill = PatternFill(start_color="CCCCCC", end_color="CCCCCC", fill_type="solid")
                
                for cell in ws[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    
            elif isinstance(data, dict):
                # Multiple datasets export
                if all(isinstance(v, (pd.DataFrame, np.ndarray, list)) for v in data.values()):
                    # Create separate worksheets for each dataset
                    wb.remove(wb.active)  # Remove default sheet
                    
                    for name, dataset in data.items():
                        ws = wb.create_sheet(title=str(name)[:31])  # Excel sheet name limit
                        
                        if isinstance(dataset, pd.DataFrame):
                            for r in dataframe_to_rows(dataset, index=True, header=True):
                                ws.append(r)
                        elif isinstance(dataset, (np.ndarray, list)):
                            # Convert array to DataFrame
                            df = pd.DataFrame(np.array(dataset))
                            for r in dataframe_to_rows(df, index=True, header=True):
                                ws.append(r)
                
                else:
                    # Mixed data types - create summary sheet
                    ws = wb.active
                    ws.title = "Summary"
                    
                    row = 1
                    for key, value in data.items():
                        ws.cell(row=row, column=1, value=str(key))
                        ws.cell(row=row, column=2, value=str(value))
                        row += 1
            
            else:
                # Single array or other data
                ws = wb.active
                ws.title = "Data"
                
                if isinstance(data, (np.ndarray, list)):
                    arr = np.array(data)
                    if arr.ndim == 1:
                        for i, value in enumerate(arr):
                            ws.cell(row=i+1, column=1, value=float(value))
                    else:
                        for i, row in enumerate(arr):
                            for j, value in enumerate(row):
                                ws.cell(row=i+1, column=j+1, value=float(value))
                else:
                    ws.cell(row=1, column=1, value=str(data))
            
            # Add metadata sheet if requested
            if config.include_metadata:
                meta_ws = wb.create_sheet(title="Metadata")
                meta_ws.append(["Property", "Value"])
                meta_ws.append(["Exported At", datetime.now().strftime(config.date_format)])
                meta_ws.append(["Precision", config.decimal_precision])
                meta_ws.append(["Format Version", "1.0"])
                
                # Format metadata headers
                header_font = Font(bold=True)
                for cell in meta_ws[1]:
                    cell.font = header_font
            
            # Save workbook
            wb.save(file_path)
            
            # Calculate checksum
            import hashlib
            with open(file_path, 'rb') as f:
                checksum = hashlib.md5(f.read()).hexdigest()
            
            return ExportMetadata(
                export_id=f"excel_{int(datetime.now().timestamp())}",
                source_name=file_path.stem,
                export_format="Excel",
                created_at=datetime.now().isoformat(),
                file_size_bytes=file_path.stat().st_size,
                checksum=checksum,
                description="Excel export with multiple sheets"
            )
            
        except ImportError:
            logger.error("openpyxl not available for Excel export")
            raise ImportError("Excel export requires openpyxl: pip install openpyxl")
        except Exception as e:
            logger.error(f"Excel export failed: {e}")
            raise

class ReportGenerator:
    """Generates comprehensive analysis reports"""
    
    def __init__(self, template_dir: Optional[Path] = None):
        """
        Initialize report generator
        
        Args:
            template_dir: Directory containing report templates
        """
        self.template_dir = template_dir
    
    def generate_statistical_summary(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate statistical summary of CIR results"""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'data_overview': {},
            'statistical_metrics': {},
            'channel_characteristics': {}
        }
        
        # Data overview
        if 'cir_discrete' in data and data['cir_discrete'] is not None:
            cir = data['cir_discrete']
            summary['data_overview']['cir_samples'] = len(cir)
            summary['data_overview']['non_zero_samples'] = np.count_nonzero(cir)
            summary['data_overview']['total_power'] = float(np.sum(cir))
            summary['data_overview']['peak_power'] = float(np.max(cir))
            summary['data_overview']['mean_power'] = float(np.mean(cir))
        
        # Statistical metrics
        if 'received_powers' in data and data['received_powers'] is not None:
            powers = data['received_powers']
            summary['statistical_metrics']['path_count'] = len(powers)
            summary['statistical_metrics']['power_statistics'] = {
                'mean': float(np.mean(powers)),
                'std': float(np.std(powers)),
                'min': float(np.min(powers)),
                'max': float(np.max(powers)),
                'median': float(np.median(powers))
            }
        
        if 'propagation_delays' in data and data['propagation_delays'] is not None:
            delays = data['propagation_delays']
            summary['statistical_metrics']['delay_statistics'] = {
                'mean_delay_ns': float(np.mean(delays) * 1e9),
                'std_delay_ns': float(np.std(delays) * 1e9),
                'min_delay_ns': float(np.min(delays) * 1e9),
                'max_delay_ns': float(np.max(delays) * 1e9),
                'rms_delay_spread_ns': float(np.sqrt(np.mean(delays**2) - np.mean(delays)**2) * 1e9)
            }
        
        # Channel characteristics
        if 'time_axis' in data and 'cir_discrete' in data:
            time_axis = data['time_axis']
            cir = data['cir_discrete']
            
            if time_axis is not None and cir is not None:
                # Calculate channel parameters
                total_power = np.sum(cir)
                if total_power > 0:
                    # Mean delay
                    mean_delay = np.sum(time_axis * cir) / total_power
                    
                    # RMS delay spread
                    rms_delay_spread = np.sqrt(
                        np.sum((time_axis - mean_delay)**2 * cir) / total_power
                    )
                    
                    summary['channel_characteristics']['mean_delay_ns'] = float(mean_delay * 1e9)
                    summary['channel_characteristics']['rms_delay_spread_ns'] = float(rms_delay_spread * 1e9)
                    
                    # 3dB bandwidth (approximate)
                    max_power = np.max(cir)
                    half_power_indices = np.where(cir >= max_power / 2)[0]
                    if len(half_power_indices) > 1:
                        bandwidth_3db = 1 / (time_axis[half_power_indices[-1]] - time_axis[half_power_indices[0]])
                        summary['channel_characteristics']['bandwidth_3db_mhz'] = float(bandwidth_3db / 1e6)
        
        return summary
    
    def generate_html_report(self, data: Dict[str, Any], output_path: Path,
                           include_plots: bool = True) -> ExportMetadata:
        """Generate HTML report with embedded visualizations"""
        try:
            # Generate statistical summary
            stats = self.generate_statistical_summary(data)
            
            # HTML template
            html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CIR Analysis Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
        .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
        .metric {{ margin: 10px 0; }}
        .metric strong {{ color: #333; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        .plot {{ margin: 20px 0; text-align: center; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>CIR Analysis Report</h1>
        <p>Generated on: {stats['timestamp']}</p>
    </div>
    
    <div class="section">
        <h2>Data Overview</h2>
        {self._format_dict_as_html(stats['data_overview'])}
    </div>
    
    <div class="section">
        <h2>Statistical Metrics</h2>
        {self._format_dict_as_html(stats['statistical_metrics'])}
    </div>
    
    <div class="section">
        <h2>Channel Characteristics</h2>
        {self._format_dict_as_html(stats['channel_characteristics'])}
    </div>
    
    <div class="section">
        <h2>Raw Data Summary</h2>
        <p>Complete analysis results are available in the accompanying data files.</p>
    </div>
</body>
</html>
"""
            
            # Write HTML file
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            # Calculate checksum
            import hashlib
            with open(output_path, 'rb') as f:
                checksum = hashlib.md5(f.read()).hexdigest()
            
            return ExportMetadata(
                export_id=f"html_report_{int(datetime.now().timestamp())}",
                source_name=output_path.stem,
                export_format="HTML",
                created_at=datetime.now().isoformat(),
                file_size_bytes=output_path.stat().st_size,
                checksum=checksum,
                description="HTML analysis report with statistics"
            )
            
        except Exception as e:
            logger.error(f"HTML report generation failed: {e}")
            raise
    
    def _format_dict_as_html(self, data_dict: Dict[str, Any], level: int = 0) -> str:
        """Format dictionary as HTML table"""
        if not data_dict:
            return "<p>No data available</p>"
        
        html = "<table>\n"
        
        for key, value in data_dict.items():
            html += f"  <tr>\n"
            html += f"    <td><strong>{key.replace('_', ' ').title()}</strong></td>\n"
            
            if isinstance(value, dict):
                html += f"    <td>{self._format_dict_as_html(value, level + 1)}</td>\n"
            elif isinstance(value, (list, tuple)):
                html += f"    <td>{', '.join(str(v) for v in value)}</td>\n"
            elif isinstance(value, float):
                html += f"    <td>{value:.6f}</td>\n"
            else:
                html += f"    <td>{value}</td>\n"
            
            html += f"  </tr>\n"
        
        html += "</table>\n"
        return html

class ExportService:
    """
    Comprehensive export service for CIR calculation results
    
    Provides unified interface for exporting data in multiple formats,
    generating reports, and managing export operations.
    """
    
    def __init__(self, output_dir: Path):
        """
        Initialize export service
        
        Args:
            output_dir: Base output directory for exports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize exporters
        self.exporters = {
            'csv': CSVExporter(),
            'json': JSONExporter(),
            'hdf5': HDF5Exporter(),
            'excel': ExcelExporter()
        }
        
        # Report generator
        self.report_generator = ReportGenerator()
        
        # Export history
        self.export_history: List[ExportMetadata] = []
    
    def export_data(self, data: Any, filename: str, format_type: str,
                   config: Optional[ExportConfiguration] = None) -> ExportMetadata:
        """
        Export data in specified format
        
        Args:
            data: Data to export
            filename: Base filename (without extension)
            format_type: Export format ('csv', 'json', 'hdf5', 'excel')
            config: Export configuration
            
        Returns:
            Export metadata
        """
        if format_type not in self.exporters:
            raise ValueError(f"Unsupported export format: {format_type}")
        
        if config is None:
            config = ExportConfiguration()
        
        exporter = self.exporters[format_type]
        file_path = self.output_dir / f"{filename}{exporter.get_file_extension()}"
        
        # Perform export
        metadata = exporter.export(data, file_path, config)
        
        # Add to history
        self.export_history.append(metadata)
        
        logger.info(f"Exported {format_type} file: {file_path}")
        return metadata
    
    def export_cir_results(self, results_data: Dict[str, Any], base_name: str,
                          formats: List[str] = ['csv', 'json'],
                          config: Optional[ExportConfiguration] = None) -> Dict[str, ExportMetadata]:
        """
        Export CIR calculation results in multiple formats

        Args:
            results_data: CIR results dictionary
            base_name: Base name for output files
            formats: List of export formats
            config: Export configuration

        Returns:
            Dictionary of format -> metadata mappings
        """
        export_results = {}

        for format_type in formats:
            try:
                metadata = self.export_data(results_data, base_name, format_type, config)
                export_results[format_type] = metadata
            except Exception as e:
                logger.error(f"Failed to export {format_type} format: {e}")
                continue

        return export_results

    def export_reflection_count_cir(self, reflection_cir_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
                                   reflection_stats: Dict[str, Any], base_name: str,
                                   formats: List[str] = ['csv'],
                                   config: Optional[ExportConfiguration] = None) -> Dict[str, ExportMetadata]:
        """
        Export reflection-count-based CIR data in multiple formats

        Args:
            reflection_cir_data: Dictionary mapping reflection_count -> (time_axis, cir_discrete)
            reflection_stats: Reflection count statistics
            base_name: Base name for output files
            formats: List of export formats
            config: Export configuration

        Returns:
            Dictionary of format -> metadata mappings
        """
        if config is None:
            config = ExportConfiguration()

        # Prepare data for export
        export_data = {
            'reflection_cir_data': reflection_cir_data,
            'reflection_stats': reflection_stats
        }

        export_results = {}

        for format_type in formats:
            try:
                if format_type == 'csv':
                    # Use specialized CSV export for reflection data
                    file_path = self.output_dir / f"{base_name}_reflection_export.csv"
                    metadata = self.exporters['csv'].export_cir_by_reflection_count(
                        export_data, file_path, config
                    )
                else:
                    # Use standard export for other formats
                    metadata = self.export_data(export_data, f"{base_name}_reflection", format_type, config)

                export_results[format_type] = metadata
                self.export_history.append(metadata)

            except Exception as e:
                logger.error(f"Failed to export reflection-count data in {format_type} format: {e}")
                continue

        logger.info(f"Exported reflection-count CIR data in {len(export_results)} formats")
        return export_results
    
    def generate_analysis_report(self, results_data: Dict[str, Any], report_name: str,
                               include_raw_data: bool = True) -> Path:
        """
        Generate comprehensive analysis report
        
        Args:
            results_data: Analysis results
            report_name: Report name
            include_raw_data: Include raw data exports
            
        Returns:
            Path to generated report directory
        """
        report_dir = self.output_dir / f"{report_name}_report"
        report_dir.mkdir(exist_ok=True)
        
        # Generate HTML report
        html_path = report_dir / f"{report_name}_report.html"
        html_metadata = self.report_generator.generate_html_report(
            results_data, html_path
        )
        self.export_history.append(html_metadata)
        
        # Export raw data if requested
        if include_raw_data:
            data_exports = self.export_cir_results(
                results_data,
                f"{report_name}_data",
                formats=['csv', 'json', 'hdf5']
            )
            
            # Move exported files to report directory
            for format_type, metadata in data_exports.items():
                src_file = self.output_dir / f"{report_name}_data{self.exporters[format_type].get_file_extension()}"
                dst_file = report_dir / f"{report_name}_data{self.exporters[format_type].get_file_extension()}"
                
                if src_file.exists():
                    src_file.rename(dst_file)
        
        # Generate summary statistics JSON
        stats = self.report_generator.generate_statistical_summary(results_data)
        with open(report_dir / f"{report_name}_statistics.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Generated analysis report: {report_dir}")
        return report_dir
    
    def create_export_archive(self, export_metadatas: List[ExportMetadata],
                            archive_name: str) -> Path:
        """
        Create ZIP archive of exported files
        
        Args:
            export_metadatas: List of export metadata
            archive_name: Archive filename
            
        Returns:
            Path to created archive
        """
        archive_path = self.output_dir / f"{archive_name}.zip"
        
        with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Add exported files
            for metadata in export_metadatas:
                file_pattern = f"{metadata.source_name}*"
                for file_path in self.output_dir.glob(file_pattern):
                    zipf.write(file_path, file_path.name)
            
            # Add metadata summary
            metadata_summary = {
                'archive_created_at': datetime.now().isoformat(),
                'total_files': len(export_metadatas),
                'exports': [asdict(meta) for meta in export_metadatas]
            }
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp_file:
                json.dump(metadata_summary, tmp_file, indent=2)
                tmp_path = Path(tmp_file.name)
            
            zipf.write(tmp_path, 'export_metadata.json')
            tmp_path.unlink()  # Clean up temp file
        
        logger.info(f"Created export archive: {archive_path}")
        return archive_path
    
    def get_export_statistics(self) -> Dict[str, Any]:
        """Get export service statistics"""
        format_counts = {}
        total_size = 0
        
        for metadata in self.export_history:
            format_counts[metadata.export_format] = format_counts.get(metadata.export_format, 0) + 1
            total_size += metadata.file_size_bytes
        
        return {
            'total_exports': len(self.export_history),
            'format_distribution': format_counts,
            'total_size_mb': total_size / 1024 / 1024,
            'export_history': self.export_history[-10:]  # Last 10 exports
        }
    
    def cleanup_old_exports(self, days_old: int = 30) -> int:
        """
        Clean up old export files
        
        Args:
            days_old: Remove files older than this many days
            
        Returns:
            Number of files removed
        """
        cutoff_time = datetime.now().timestamp() - (days_old * 24 * 3600)
        removed_count = 0
        
        for file_path in self.output_dir.glob("*"):
            if file_path.is_file():
                try:
                    file_time = file_path.stat().st_mtime
                    if file_time < cutoff_time:
                        file_path.unlink()
                        removed_count += 1
                except Exception as e:
                    logger.warning(f"Failed to remove old file {file_path}: {e}")
        
        # Also clean up export history
        self.export_history = [
            meta for meta in self.export_history
            if datetime.fromisoformat(meta.created_at).timestamp() > cutoff_time
        ]
        
        logger.info(f"Cleaned up {removed_count} old export files")
        return removed_count