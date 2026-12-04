"""Compatibility entry point for src.training.preflight_classification."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.preflight_classification import (
    build_transform,
    main,
    run,
    state_hash,
    validate_runtime_plan,
)


if __name__ == "__main__":
    main()
