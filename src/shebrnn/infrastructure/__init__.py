"""Infrastructure layer: PyTorch models, inference adapters, MAT I/O, and shard datasets."""

from .data import (
    SHEBRNNPTDataset,
    build_sequence_from_small_subaperture,
    get_events,
    get_split_shards,
    load_frame_times,
    load_manifest,
    load_mat,
    load_recording,
    parse_subaperture_id,
    shebrnn_pt_collate_fn,
)
from .models import (
    RNN_MAX_EVENTS,
    RNN_WINDOW_US,
    SHEBRNN,
    load_compatible_model,
    model_config_from_checkpoint,
    model_from_checkpoint,
    predict_rnn,
)

__all__ = [
    "RNN_MAX_EVENTS",
    "RNN_WINDOW_US",
    "SHEBRNN",
    "SHEBRNNPTDataset",
    "build_sequence_from_small_subaperture",
    "get_events",
    "get_split_shards",
    "load_compatible_model",
    "load_frame_times",
    "load_manifest",
    "load_mat",
    "load_recording",
    "model_config_from_checkpoint",
    "model_from_checkpoint",
    "parse_subaperture_id",
    "predict_rnn",
    "shebrnn_pt_collate_fn",
]
