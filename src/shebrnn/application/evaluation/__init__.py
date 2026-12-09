"""Evaluation and benchmark comparison use cases."""

from .compare_ar_balance import (
    balance_from_histograms,
    calibrate as calibrate_ar_balance,
    custom_prediction,
    positive_medians,
    positive_window_histograms,
    reduce_stream,
)
from .compare_ar_error import compare_errors, metrics
from .compare_ar_robust import thin, tune_ar
from .compare_ar_windows import (
    ar_per_window,
    calibrate as calibrate_ar_windows,
    evaluate_recording,
    median_positive,
    positive_balance,
    thin_windows,
    window_batches,
)
from .compare_subwindows import (
    accumulate_groups,
    ar_window_prediction,
    evaluation_groups,
    frame_times,
    load_model,
)
from .evaluate_shards import plot_timeseries, predict_from_shards

__all__ = [
    "accumulate_groups",
    "ar_per_window",
    "ar_window_prediction",
    "balance_from_histograms",
    "calibrate_ar_balance",
    "calibrate_ar_windows",
    "compare_errors",
    "custom_prediction",
    "evaluate_recording",
    "evaluation_groups",
    "frame_times",
    "load_model",
    "median_positive",
    "metrics",
    "plot_timeseries",
    "positive_balance",
    "positive_medians",
    "positive_window_histograms",
    "predict_from_shards",
    "reduce_stream",
    "thin",
    "thin_windows",
    "tune_ar",
    "window_batches",
]
