"""
conftest.py — Pytest configuration for smart_ocr tests.

Adds the project root to sys.path so that `import smart_ocr` works without
needing to install the package first.
"""

import sys
from pathlib import Path

# Project root (parent of smart_ocr/)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
