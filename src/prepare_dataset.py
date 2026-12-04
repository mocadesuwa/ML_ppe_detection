"""Compatibility entry point for src.data.prepare_dataset."""
from src.data.prepare_dataset import (
    convert_box,
    difference_hash,
    group_samples,
    main,
    read_samples,
    split_groups,
)


if __name__ == "__main__":
    main()
