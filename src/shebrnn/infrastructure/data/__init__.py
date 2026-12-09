"""Data access layer: MAT recordings, shard datasets, and sequence builders."""

from .mat_io import (
    get_events,
    load_frame_times,
    load_mat,
    load_recording,
    parse_subaperture_id,
)
from .sequence_builder import build_sequence_from_small_subaperture
from .shard_dataset import (
    SHEBRNNPTDataset,
    get_split_shards,
    load_manifest,
    shebrnn_pt_collate_fn,
)

__all__ = [
    "SHEBRNNPTDataset",
    "build_sequence_from_small_subaperture",
    "get_events",
    "get_split_shards",
    "load_frame_times",
    "load_manifest",
    "load_mat",
    "load_recording",
    "parse_subaperture_id",
    "shebrnn_pt_collate_fn",
]
