"""Autoregressive (AR1) baseline estimators and centroid error metrics."""

import numpy as np
from scipy.signal import lfilter
import torch


# compile_public_dataset.m suma 3500 µs a los eventos después de calcular xPos_AR1/yPos_AR1.
AR1_DELAY_US = 3500.0


def _event_ar1(event_time, event_pos, positive, query_time, alpha, offset):
    values = lfilter([alpha], [1.0, alpha - 1.0], event_pos[positive].astype(np.float64))
    idx = np.searchsorted(event_time[positive], query_time, side="right") - 1
    out = np.full(query_time.shape, np.nan)
    out[idx >= 0] = values[idx[idx >= 0]] + offset
    return out


def fit_event_ar1(event_time, event_pos, positive, frame_time, stored_ar1):
    """Ajusta el AR(1) por evento positivo que mejor reproduce el AR(1) guardado."""
    query = frame_time + AR1_DELAY_US
    valid = np.isfinite(stored_ar1)
    best = None
    for alpha in np.geomspace(1e-3, 5e-2, 120):
        estimate = _event_ar1(event_time, event_pos, positive, query, alpha, 0.0)
        ok = valid & np.isfinite(estimate)
        if not ok.any():
            continue
        offset = np.median(stored_ar1[ok] - estimate[ok])
        mae = np.mean(np.abs(estimate[ok] + offset - stored_ar1[ok]))
        if best is None or mae < best[0]:
            best = (mae, alpha, offset)
    if best is None:
        raise ValueError("No hay eventos positivos para ajustar el AR(1).")
    return best


def ar_per_window(batch, mask, alpha):
    counts = mask.sum(axis=1)
    ranks = mask.cumsum(axis=1)
    exponent = np.maximum(counts[:, None] - ranks, 0)
    decay = (1 - alpha) ** exponent
    weights = np.where(mask, decay * np.where(ranks == 1, 1, alpha), 0)
    result = np.column_stack([(weights * batch[c]).sum(axis=1) for c in "xy"])
    result[counts == 0] = np.nan
    return result


def median_positive(batch, positive):
    n = positive.sum(axis=1)
    output = np.full((len(n), 2), np.nan)
    valid = n > 0
    for axis, coord in enumerate("xy"):
        sorted_values = np.sort(np.where(positive, batch[coord], np.inf), axis=1)
        low = np.maximum((n - 1) // 2, 0)
        high = n // 2
        rows = np.arange(len(n))
        output[valid, axis] = (
            sorted_values[rows[valid], low[valid]] + sorted_values[rows[valid], high[valid]]
        ) / 2
    return output


def positive_balance(batch, positive, predictions):
    count = positive.sum(axis=1)
    result = np.full(predictions.shape, np.nan)
    for axis, coord in enumerate("xy"):
        values = batch[coord]
        for model in range(predictions.shape[1]):
            estimate = predictions[:, model, axis, None]
            below = (positive & (values < estimate)).sum(axis=1)
            ties = (positive & (values == estimate)).sum(axis=1)
            valid = (count > 0) & np.isfinite(estimate[:, 0])
            result[valid, model, axis] = np.abs(
                (below[valid] + 0.5 * ties[valid]) / count[valid] - 0.5
            )
    return result


def ar_window_prediction(x, lengths, params, custom=False):
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    positive = valid & (x[:, :, 2] > 0)
    eligible = valid & ((x[:, :, 2] != 0) if custom else positive)
    n = eligible.sum(dim=1)
    ranks = eligible.cumsum(dim=1)
    out = torch.empty((len(x), 2), dtype=x.dtype, device=x.device)
    for axis, param in enumerate(params):
        alpha = param[0]
        decay = torch.pow(1 - alpha, (n[:, None] - ranks).clamp_min(0))
        weights = torch.where(eligible, decay * torch.where(ranks == 1, 1, alpha), 0)
        estimate = (weights * x[:, :, axis]).sum(dim=1)
        if custom:
            count = positive.sum(dim=1)
            ordered = torch.sort(torch.where(positive, x[:, :, axis], torch.inf), dim=1).values
            lower = ((count - 1).clamp_min(0) // 2)[:, None]
            upper = (count // 2)[:, None]
            median = (
                ordered.gather(1, lower).squeeze(1) + ordered.gather(1, upper).squeeze(1)
            ) / 2
            estimate = estimate + param[1] * (median - estimate) + param[2]
        else:
            estimate = estimate + param[1]
        available = (n > 0) & (positive.any(dim=1) if custom else True)
        out[:, axis] = torch.where(available, estimate, torch.nan)
    return out


def compare_errors(labels, rnn, ar):
    valid = (
        np.isfinite(labels).all(axis=1)
        & np.isfinite(rnn).all(axis=1)
        & np.isfinite(ar).all(axis=1)
    )
    if not valid.any():
        raise ValueError("No hay tiempos comunes con etiquetas y predicciones finitas.")
    rnn_sq = ((rnn[valid] - labels[valid]) ** 2).sum(axis=0)
    ar_sq = ((ar[valid] - labels[valid]) ** 2).sum(axis=0)
    return int(valid.sum()), rnn_sq, ar_sq


def metrics(count, rnn_sq, ar_sq):
    rnn_rmse = np.sqrt(rnn_sq / count)
    ar_rmse = np.sqrt(ar_sq / count)
    improvement = np.full(2, np.nan)
    np.divide(100 * (ar_rmse - rnn_rmse), ar_rmse, out=improvement, where=ar_rmse > 0)
    return {
        f"{name}_{coord}": float(values[i])
        for name, values in (
            ("rmse_shebrnn_px", rnn_rmse),
            ("rmse_ar_px", ar_rmse),
            ("mejora_pct", improvement),
        )
        for i, coord in enumerate("xy")
    }
