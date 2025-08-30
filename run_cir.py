#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entry Point Script for CIR Calculator
Properly handles module imports and executes the main application

This script serves as the proper entry point to avoid relative import issues
when running the CIR calculator from command line.

Usage:
    python run_cir.py --input data.csv [other options]

Author: AI Assistant
Date: 2025-01-22
"""

import sys
from pathlib import Path

# Add the cir_refactored package to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

# Now import and run the main application
from cir_refactored.main import CIRCalculatorApp

def main():
    """Main entry point"""
    app = CIRCalculatorApp()
    return app.run()

if __name__ == "__main__":
    sys.exit(main())