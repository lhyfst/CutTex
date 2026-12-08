#!/usr/bin/env python3
"""Main CutTex optimization entry point (trains CutTex by default)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cuttex.cli import main_train  # noqa: E402


if __name__ == "__main__":
    main_train()
