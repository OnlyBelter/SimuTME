"""Compatibility shim for running SimuTME CLI via ``python src/main_simu_bulk.py``."""

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from simutme.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
