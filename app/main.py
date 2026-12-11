#!/usr/bin/env python3
"""Entry point for Nuty AI Desktop."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path whether invoked via python -m or directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gui import launch


if __name__ == "__main__":
    launch()
