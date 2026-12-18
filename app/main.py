#!/usr/bin/env python3
"""Entry point for Nuty AI Desktop."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path


class _NullWriter(io.TextIOBase):
    """Safe no-op stream for pythonw.exe on Windows where sys.stdout/stderr are None."""

    encoding = "utf-8"

    def write(self, s: str) -> int:
        return len(s) if s else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


if sys.stdout is None:
    sys.stdout = _NullWriter()
if sys.stderr is None:
    sys.stderr = _NullWriter()

# Ensure project root is on sys.path whether invoked via python -m or directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gui import launch


if __name__ == "__main__":
    launch()
