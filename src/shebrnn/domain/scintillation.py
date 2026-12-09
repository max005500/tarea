"""Temporal event summaries for scintillation estimation."""

import math

import torch


FEATURES = ("log_positive_count", "log_negative_count", "mean_x", "mean_y",
            "std_x", "std_y", "bin_duration_fraction")


def bin_events(events, duration_us, bin_us=10_000, xy_scale_px=25.0,
               coordinate_mode="local"):
    """Summarize every event in non-overlapping bins; times are relative to the window."""
    if not isinstance(events, torch.Tensor) or events.ndim != 2 or events.shape[1] != 4:
        raise ValueError("events debe ser un tensor [N, 4]: x, y, polaridad, tiempo_us.")
    if (not isinstance(duration_us, (int, float)) or not math.isfinite(duration_us)
            or duration_us <= 0 or not isinstance(bin_us, (int, float))
            or not math.isfinite(bin_us) or bin_us <= 0
            or not math.isfinite(xy_scale_px) or xy_scale_px <= 0):
        raise ValueError("Duración, ancho de bin y escala espacial deben ser positivos.")
    if not torch.isfinite(events).all():
        raise ValueError("Los eventos deben ser finitos.")
    if (events[:, 3] < 0).any() or (events[:, 3] >= duration_us).any():
        raise ValueError("Cada tiempo debe estar en [0, duration_us).")
    if not ((events[:, 2] == -1) | (events[:, 2] == 1)).all():
        raise ValueError("La polaridad debe ser -1 o +1.")
    if coordinate_mode not in ("local", "window_event_mean"):
        raise ValueError("Modo de coordenadas desconocido.")
    n_bins = math.ceil(duration_us / bin_us)
    index = torch.floor(events[:, 3].double() / bin_us).long()
    counts = torch.bincount(index, minlength=n_bins)
    pos = torch.bincount(index[events[:, 2] > 0], minlength=n_bins)
    neg = counts - pos
    columns = [torch.log1p(pos.float()), torch.log1p(neg.float())]
    means, stds = [], []
    denom = counts.clamp_min(1).double()
    for axis in (0, 1):
        values = events[:, axis].double()
        if coordinate_mode == "window_event_mean" and len(values):
            values = values - values.mean()
        values = values / xy_scale_px
        sums = torch.bincount(index, weights=values, minlength=n_bins)
        squares = torch.bincount(index, weights=values.square(), minlength=n_bins)
        mean = sums / denom
        variance = (squares / denom - mean.square()).clamp_min(0)
        means.append(mean.float())
        stds.append(variance.sqrt().float())
    columns.extend(means + stds)
    starts = torch.arange(n_bins, device=events.device, dtype=torch.float64) * bin_us
    columns.append(((duration_us - starts).clamp(min=0, max=bin_us) / bin_us).float())
    return torch.stack(columns, dim=1)
