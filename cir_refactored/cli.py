#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command Line Interface for CIR Calculator
Provides comprehensive argument parsing and user interaction

This module implements a user-friendly command line interface with
comprehensive argument validation, help system, and clear error reporting
following the principle of strict error handling.

Author: AI Assistant
Date: 2025-01-22
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

# Configure basic logging for CLI
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

class UserInputError(Exception):
    """Raised when user input is invalid"""
    def __init__(self, message: str, suggestions: Optional[List[str]] = None):
        super().__init__(message)
        self.suggestions = suggestions or []

class CLIInterface:
    """Command line interface for CIR Calculator"""
    
    def __init__(self):
        """Initialize CLI interface"""
        self.parser = self._create_argument_parser()
    
    def _create_argument_parser(self) -> argparse.ArgumentParser:
        """Create comprehensive argument parser"""
        parser = argparse.ArgumentParser(
            prog="cir_calculator",
            description="CIR Calculator - Refactored High-Performance Version",
            epilog="""
Examples:
  Basic usage (auto-generate config):
    python main.py --input data.csv

  With custom configuration:
    python main.py --input data.csv --config my_config.json

  Specify output formats:
    python main.py --input data.csv --formats csv,json,png,hdf5

  High-resolution CIR analysis (0.1ns resolution):
    python main.py --input data.csv --time-resolution 1e-10

  Reflection count analysis with limits:
    python main.py --input data.csv --max-reflections 5

  Export only reflection count data:
    python main.py --input data.csv --reflection-export-only

  Debug mode with verbose output:
    python main.py --input data.csv --debug --verbose

  Performance benchmarking:
    python main.py --input data.csv --benchmark

  Validate configuration only:
    python main.py --config my_config.json --validate-only
            """,
            formatter_class=argparse.RawDescriptionHelpFormatter
        )
        
        # Required arguments
        required = parser.add_argument_group('required arguments')
        required.add_argument(
            '--input', '-i',
            type=str,
            required=True,
            help='Input CSV file path containing path tracing data'
        )
        
        # Configuration arguments
        config_group = parser.add_argument_group('configuration')
        config_group.add_argument(
            '--config', '-c',
            type=str,
            help='Configuration JSON file (auto-generated if not provided)'
        )
        config_group.add_argument(
            '--output', '-o',
            type=str,
            help='Output directory (default: CIRResult)'
        )
        config_group.add_argument(
            '--name', '-n',
            type=str,
            help='Analysis name (default: input filename)'
        )
        
        # Export and format arguments
        export_group = parser.add_argument_group('export options')
        export_group.add_argument(
            '--formats',
            type=str,
            default='csv,json,png',
            help='Comma-separated list of export formats (csv,json,hdf5,excel,png,pdf,svg)'
        )
        export_group.add_argument(
            '--no-compression',
            action='store_true',
            help='Disable data compression for exports'
        )
        export_group.add_argument(
            '--precision',
            type=int,
            default=6,
            help='Decimal precision for numeric exports (default: 6)'
        )
        
        # System resource arguments
        system_group = parser.add_argument_group('system resources')
        system_group.add_argument(
            '--memory-limit',
            type=int,
            help='Memory limit in MB (default: auto-detect)'
        )
        system_group.add_argument(
            '--workers',
            type=int,
            help='Number of parallel workers (default: auto-detect)'
        )
        system_group.add_argument(
            '--cache-size',
            type=int,
            help='Cache size in MB (default: 500)'
        )
        system_group.add_argument(
            '--quality-threshold',
            type=float,
            help='Data quality threshold percentage (default: 90.0)'
        )

        # NEW: Calculation parameters
        calc_group = parser.add_argument_group('calculation parameters')
        calc_group.add_argument(
            '--time-resolution',
            type=float,
            default=1e-10,
            help='Time resolution in seconds (default: 1e-10 = 0.1ns)'
        )
        calc_group.add_argument(
            '--max-reflections',
            type=int,
            help='Maximum reflection count to process (default: auto-detect from data)'
        )
        calc_group.add_argument(
            '--disable-reflection-analysis',
            action='store_true',
            help='Disable reflection count analysis and export'
        )
        calc_group.add_argument(
            '--reflection-export-only',
            action='store_true',
            help='Export only reflection count data (skip combined CIR)'
        )
        
        # Operation mode arguments
        mode_group = parser.add_argument_group('operation modes')
        mode_group.add_argument(
            '--debug',
            action='store_true',
            help='Enable debug logging and detailed output'
        )
        mode_group.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Enable verbose output'
        )
        mode_group.add_argument(
            '--quiet', '-q',
            action='store_true',
            help='Minimize output (only errors and final results)'
        )
        mode_group.add_argument(
            '--dry-run',
            action='store_true',
            help='Validate inputs and configuration without running calculation'
        )
        mode_group.add_argument(
            '--validate-only',
            action='store_true',
            help='Only validate configuration file and exit'
        )
        mode_group.add_argument(
            '--benchmark',
            action='store_true',
            help='Run performance benchmark and comparison'
        )
        mode_group.add_argument(
            '--no-los',
            action='store_true',
            help='Disable theoretical LoS component (compute NLoS only)'
        )
        
        # Legacy compatibility arguments
        legacy_group = parser.add_argument_group('legacy compatibility')
        legacy_group.add_argument(
            '--compare-legacy',
            action='store_true',
            help='Compare results with legacy system (if available)'
        )
        legacy_group.add_argument(
            '--legacy-config',
            type=str,
            help='Path to legacy configuration files directory'
        )
        
        return parser
    
    def parse_arguments(self, args: Optional[List[str]] = None) -> argparse.Namespace:
        """
        Parse and validate command line arguments
        
        Args:
            args: Arguments to parse (None = sys.argv)
            
        Returns:
            Validated arguments namespace
            
        Raises:
            UserInputError: If arguments are invalid
        """
        try:
            parsed_args = self.parser.parse_args(args)
            self._validate_arguments(parsed_args)
            return parsed_args
            
        except argparse.ArgumentError as e:
            raise UserInputError(f"Invalid argument: {e}")
        except SystemExit:
            # argparse calls sys.exit on error, catch and re-raise as UserInputError
            raise UserInputError("Invalid command line arguments")
    
    def _validate_arguments(self, args: argparse.Namespace):
        """Validate parsed arguments for consistency and correctness"""
        
        # Validate input file
        if not args.validate_only:  # Skip input validation if only validating config
            input_path = Path(args.input)
            if not input_path.exists():
                raise UserInputError(
                    f"Input file not found: {input_path}",
                    suggestions=[
                        "Check file path spelling",
                        "Verify file exists and is accessible",
                        "Ensure file has .csv extension"
                    ]
                )
            
            if not input_path.suffix.lower() == '.csv':
                raise UserInputError(
                    f"Input file must be CSV format, got: {input_path.suffix}",
                    suggestions=[
                        "Ensure input file has .csv extension",
                        "Convert data to CSV format if needed"
                    ]
                )
            
            if input_path.stat().st_size == 0:
                raise UserInputError(f"Input CSV file is empty: {input_path}")
        
        # Validate configuration file if provided
        if args.config:
            config_path = Path(args.config)
            if not config_path.exists():
                raise UserInputError(
                    f"Configuration file not found: {config_path}",
                    suggestions=[
                        "Check configuration file path",
                        "Run without --config to auto-generate default configuration"
                    ]
                )
            
            if not config_path.suffix.lower() == '.json':
                raise UserInputError(
                    f"Configuration file must be JSON format, got: {config_path.suffix}"
                )
        
        # Validate export formats
        supported_formats = {'csv', 'json', 'hdf5', 'excel', 'png', 'pdf', 'svg'}
        requested_formats = set(f.strip().lower() for f in args.formats.split(','))
        
        invalid_formats = requested_formats - supported_formats
        if invalid_formats:
            raise UserInputError(
                f"Unsupported export formats: {', '.join(invalid_formats)}",
                suggestions=[f"Supported formats: {', '.join(sorted(supported_formats))}"]
            )
        
        # Validate numeric parameters
        if hasattr(args, 'memory_limit') and args.memory_limit is not None:
            if args.memory_limit <= 0:
                raise UserInputError(f"Memory limit must be positive, got: {args.memory_limit}MB")
        
        if hasattr(args, 'workers') and args.workers is not None:
            if args.workers <= 0:
                raise UserInputError(f"Number of workers must be positive, got: {args.workers}")
        
        if hasattr(args, 'cache_size') and args.cache_size is not None:
            if args.cache_size <= 0:
                raise UserInputError(f"Cache size must be positive, got: {args.cache_size}MB")
        
        if hasattr(args, 'quality_threshold') and args.quality_threshold is not None:
            if not (50.0 <= args.quality_threshold <= 100.0):
                raise UserInputError(
                    f"Quality threshold must be 50-100%, got: {args.quality_threshold}%",
                    suggestions=["Recommended range: 85-95% for good balance"]
                )
        
        if hasattr(args, 'precision') and args.precision is not None:
            if not (1 <= args.precision <= 15):
                raise UserInputError(
                    f"Decimal precision must be 1-15, got: {args.precision}",
                    suggestions=["Recommended: 6 for balance of precision vs file size"]
                )
        
        # Validate mutually exclusive options
        if args.quiet and args.verbose:
            raise UserInputError("Cannot use --quiet and --verbose together")
        
        if args.validate_only and (args.dry_run or args.benchmark):
            raise UserInputError("--validate-only cannot be used with --dry-run or --benchmark")
        
        # Validate output directory (create if needed)
        if args.output:
            output_path = Path(args.output)
            try:
                output_path.mkdir(parents=True, exist_ok=True)
            except PermissionError:
                raise UserInputError(
                    f"Cannot create output directory: {output_path}",
                    suggestions=["Check directory permissions", "Choose different output path"]
                )
    
    def configure_logging(self, args: argparse.Namespace):
        """Configure logging based on user preferences"""
        if args.quiet:
            logging.getLogger().setLevel(logging.ERROR)
        elif args.debug:
            logging.getLogger().setLevel(logging.DEBUG)
            # Add detailed formatter for debug mode
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            for handler in logging.getLogger().handlers:
                handler.setFormatter(formatter)
        elif args.verbose:
            logging.getLogger().setLevel(logging.INFO)
        else:
            # Default: show INFO for dry-run and important operations, WARNING otherwise
            if hasattr(args, 'dry_run') and args.dry_run:
                logging.getLogger().setLevel(logging.INFO)
            else:
                logging.getLogger().setLevel(logging.WARNING)
    
    def print_usage_example(self):
        """Print usage examples for user guidance"""
        print("""
CIR Calculator - Quick Start Examples:

1. Basic analysis with auto-generated configuration:
   python main.py --input mydata.csv

2. Use custom configuration:
   python main.py --input mydata.csv --config my_config.json

3. Export in multiple formats:
   python main.py --input mydata.csv --formats csv,json,hdf5,png

4. High-performance mode with custom resources:
   python main.py --input mydata.csv --workers 16 --memory-limit 8000 --cache-size 1000

5. Debug mode for troubleshooting:
   python main.py --input mydata.csv --debug --verbose

6. Validate configuration without running calculation:
   python main.py --config my_config.json --validate-only

7. Performance benchmark:
   python main.py --input mydata.csv --benchmark

For more options, use: python main.py --help
        """)
    
    def handle_cli_error(self, error: Exception):
        """Handle CLI errors with user-friendly messages"""
        if isinstance(error, UserInputError):
            print(f"【INPUT ERROR】 {error}")
            if hasattr(error, 'suggestions') and error.suggestions:
                print("\nSuggestions:")
                for suggestion in error.suggestions:
                    print(f"  • {suggestion}")
            print(f"\nFor usage examples: python {sys.argv[0]} --help")
        else:
            print(f"【CLI ERROR】 {error}")
        
        sys.exit(1)

def create_cli_interface() -> CLIInterface:
    """Factory function to create CLI interface"""
    return CLIInterface()

if __name__ == "__main__":
    # Allow CLI module to be run directly for testing
    cli = create_cli_interface()
    try:
        args = cli.parse_arguments()
        cli.configure_logging(args)
        print("CLI validation successful!")
        print(f"Parsed arguments: {args}")
    except UserInputError as e:
        cli.handle_cli_error(e)