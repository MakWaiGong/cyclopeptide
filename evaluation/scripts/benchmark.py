"""Run the offline numerical evidence audit from this checkout."""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.src.reporting.benchmark import main

    raise SystemExit(main())
