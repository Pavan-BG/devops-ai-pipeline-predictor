"""
conftest.py — project-level pytest configuration.
Adds the project root to sys.path so imports work from any subdirectory.
"""
import sys
import os

# Project root = directory containing this file
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
