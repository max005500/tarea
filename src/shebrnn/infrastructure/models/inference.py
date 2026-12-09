"""Checkpoint loading and batched inference on raw event streams."""

import numpy as np
import torch

from shebrnn.domain.coordinates import input_scale, reference_xy
from shebrnn.domain.density import encode_dt
from shebrnn.infrastructure.models.shebrnn import model_from_checkpoint


RNN_WINDOW_US = 10_000.0
RNN_MAX_EVENTS = 512


def load_compatible_model(path, manifest, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if (
        ckpt.get("window_us", 10000) != manifest["window_us"]
        or ckpt.get("max_events", 512) != manifest["max_events"]
        or ckpt.get("normalize_dt", True) != manifest["normalize_dt"]
        or ckpt.get("normalize_xy", True) != manifest.get("normalize_xy", True)
        or ckpt.get("input_xy_unit", "pixel") != manifest.get("input_xy_unit", "pixel")
        or not np.isclose(input_scale(ckpt), input_scale(manifest))
        or not np.array_equal(reference_xy(ckpt), reference_xy(manifest))
        or ckpt.get("target_unit", "pixel") != manifest.get("target_unit", "pixel")
        or not np.isclose(
            ckpt.get("target_scale_from_pixels", 1.0),
            manifest.get("target_scale_from_pixels", 1.0),
        )
    ):
        raise ValueError(f"El checkpoint no es compatible con el manifest: {path}")
    scale = ckpt.get("output_normalization_scale", 1.0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Escala de salida invalida en {path}.")
    model = model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def predict_rnn(checkpoint, event_time, event_x, event_y, event_p, query_time, batch_size=2048):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    target_scale = ckpt.get("target_scale_from_pixels", 1.0)
    if not np.isfinite(target_scale) or target_scale <= 0:
        raise ValueError("El checkpoint contiene una escala angular invalida.")
    spatial_scale = input_scale(ckpt)
    reference = reference_xy(ckpt)
    window_us = ckpt.get("window_us", RNN_WINDOW_US)
    max_events = ckpt.get("max_events", RNN_MAX_EVENTS)
    normalize_dt = ckpt.get("normalize_dt", True)
    if (
        not isinstance(window_us, (int, float))
        or not np.isfinite(window_us)
        or window_us <= 0
        or not isinstance(max_events, int)
        or max_events < 1
        or not isinstance(normalize_dt, bool)
    ):
        raise ValueError("El checkpoint contiene una ventana temporal o max_events invalidos.")
    model = model_from_checkpoint(ckpt).to(device).eval()
    model.load_state_dict(ckpt["model"])
    output_normalization_scale = ckpt.get("output_normalization_scale", 1.0)
    if not np.isfinite(output_normalization_scale) or output_normalization_scale <= 0:
        raise ValueError("El checkpoint contiene una escala de normalizacion de salida invalida.")

    features = np.column_stack(
        (
            (event_x - reference[0]) * spatial_scale,
            (event_y - reference[1]) * spatial_scale,
            np.where(event_p > 0, 1.0, -1.0),
        )
    ).astype(np.float32)
    right = np.searchsorted(event_time, query_time, side="right")
    left = np.searchsorted(event_time, query_time - window_us, side="left")
    start = np.maximum(left, right - max_events)
    offsets = np.arange(max_events)
    preds = []
    with torch.inference_mode():
        for i in range(0, len(query_time), batch_size):
            s, r = start[i : i + batch_size], right[i : i + batch_size]
            lengths = r - s
            mask = offsets < lengths[:, None]
            idx = np.where(mask, s[:, None] + offsets, 0)
            seq = np.where(mask[..., None], features[idx], 0.0)
            dt = np.zeros(idx.shape, dtype=np.float64)
            dt[:, 1:] = np.clip(np.diff(event_time[idx], axis=1), 0.0, window_us)
            if normalize_dt:
                dt = np.where(mask, np.log1p(dt) / np.log1p(window_us), 0.0)
            else:
                dt = np.where(mask, dt, 0.0)
            x = np.concatenate((seq, dt[..., None]), axis=2).astype(np.float32)
            x = encode_dt(
                torch.from_numpy(x).to(device),
                window_us,
                normalize_dt,
                ckpt.get("dt_encoding", "log"),
            )
            # Secuencia nula de largo 1 cuando no hay eventos.
            lengths = torch.from_numpy(np.maximum(lengths, 1))
            preds.append(
                model(x, lengths).cpu().numpy()
                * output_normalization_scale
                / target_scale
                + reference
            )
    return np.concatenate(preds) if preds else np.empty((0, 2))
