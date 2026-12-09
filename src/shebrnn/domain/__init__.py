"""Domain layer: pure coordinate, event-density, and AR estimation logic."""

from .ar_models import (
    AR1_DELAY_US,
    _event_ar1,
    ar_per_window,
    ar_window_prediction,
    compare_errors,
    fit_event_ar1,
    median_positive,
    metrics,
    positive_balance,
)
from .coordinates import ARCSEC_PER_EVENT_PIXEL, coordinate_scale, input_scale, reference_xy
from .density import (
    augment_event_count,
    augment_event_density,
    augment_event_density_mix,
    augment_event_density_subwindow_mix,
    encode_dt,
    seleccionar_eventos,
    thin_density_subwindows,
    thin_event_sequences,
    unpack_temporal_bins,
)

__all__ = [
    "AR1_DELAY_US",
    "ARCSEC_PER_EVENT_PIXEL",
    "_event_ar1",
    "ar_per_window",
    "ar_window_prediction",
    "augment_event_count",
    "augment_event_density",
    "augment_event_density_mix",
    "augment_event_density_subwindow_mix",
    "compare_errors",
    "coordinate_scale",
    "encode_dt",
    "fit_event_ar1",
    "input_scale",
    "median_positive",
    "metrics",
    "positive_balance",
    "reference_xy",
    "seleccionar_eventos",
    "thin_density_subwindows",
    "thin_event_sequences",
    "unpack_temporal_bins",
]
