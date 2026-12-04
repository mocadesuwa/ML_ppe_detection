"""Compatibility entry point for src.training.train_classification."""
from src.training.train_classification import (
    macro_f1,
    main,
    require_preflight,
    source_group_sampling_weights,
    start,
    training_plan,
    weighted_loss_totals,
)


if __name__ == "__main__":
    main()
