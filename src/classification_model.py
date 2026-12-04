"""Compatibility entry point for src.model.classification_model."""
from src.model.classification_model import (
    MODEL,
    PREPROCESSING,
    classification_metrics,
    completed_training_record,
    configure_trainable_features,
    feature_blocks_to_train,
    feature_buffers_hash,
    load_classifier,
    prediction_row,
    validate_checkpoint_metadata,
)
