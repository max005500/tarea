"""Presentation layer: matplotlib visualizations, Qt dashboards, and checkpoint inspection."""

from .dashboard_gru_ar import DEFAULT_REPORT, load_report, make_figure, seed_table, show_dashboard
from .inspect_pt import describe, load_pt
from .plot_100ms_gru_ar import reducir_ventanas
from .plot_mat import plot_mat
from .plot_multiple_labels import predict_windows, reduced_windows
from .plot_shards import denormalize_xy, load_sample, plot_sample, plot_temporal_sample, target_to_pixel

__all__ = [
    "DEFAULT_REPORT",
    "denormalize_xy",
    "describe",
    "load_pt",
    "load_report",
    "load_sample",
    "make_figure",
    "plot_mat",
    "plot_sample",
    "plot_temporal_sample",
    "predict_windows",
    "reducir_ventanas",
    "reduced_windows",
    "seed_table",
    "show_dashboard",
    "target_to_pixel",
]
