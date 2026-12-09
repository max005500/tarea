"""Sequence builder helper for arbitrary small subapertures (e.g., 32x32)."""

import numpy as np
import torch


def build_sequence_from_small_subaperture(
    events,
    subap_size=32,
    max_events=512,
    window_us=10_000,
    trained_half_size=1.0,
):
    """
    events:
        [(x, y, t, on), ...]

    x, y:
        coordenadas dentro de la subapertura pequeña.
        Por ejemplo, si subap_size=32:
            x,y en [0,31]

    trained_half_size:
        1.0 para coordenadas sin normalizar.
        25.0 solo para checkpoints antiguos entrenados con x/25 e y/25.
    """
    if len(events) == 0:
        features = np.zeros((max_events, 4), dtype=np.float32)
        return torch.from_numpy(features), torch.tensor(1, dtype=torch.long)

    arr = np.asarray(events, dtype=np.float64)

    x_pix = arr[:, 0].astype(np.float32)
    y_pix = arr[:, 1].astype(np.float32)
    ts = arr[:, 2].astype(np.float64)
    on = arr[:, 3]

    half = subap_size / 2.0
    x_local = x_pix - half
    y_local = y_pix - half

    order = np.argsort(ts)
    x_local = x_local[order]
    y_local = y_local[order]
    ts = ts[order]
    on = on[order]

    mask = (
        (x_local >= -half)
        & (x_local < half)
        & (y_local >= -half)
        & (y_local < half)
    )

    x_local = x_local[mask]
    y_local = y_local[mask]
    ts = ts[mask]
    on = on[mask]

    if len(ts) > max_events:
        x_local = x_local[-max_events:]
        y_local = y_local[-max_events:]
        ts = ts[-max_events:]
        on = on[-max_events:]

    length = len(ts)
    if length == 0:
        features = np.zeros((max_events, 4), dtype=np.float32)
        return torch.from_numpy(features), torch.tensor(1, dtype=torch.long)

    p = np.where(on > 0, 1.0, -1.0).astype(np.float32)
    dt = np.diff(ts, prepend=ts[0]).astype(np.float32)
    dt = np.clip(dt, 0.0, window_us)
    dt = np.log1p(dt) / np.log1p(float(window_us))

    x_norm = x_local / trained_half_size
    y_norm = y_local / trained_half_size

    seq = np.stack([x_norm, y_norm, p, dt], axis=1).astype(np.float32)
    features = np.zeros((max_events, 4), dtype=np.float32)
    features[:length] = seq

    return torch.from_numpy(features), torch.tensor(length, dtype=torch.long)
