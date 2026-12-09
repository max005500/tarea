"""Event-stream temporal encoding, thinning, and subwindow density transforms."""

import math

import numpy as np
import torch


def unpack_temporal_bins(packed, shape):
    if packed.dtype != torch.uint8 or packed.shape != (shape[0], (shape[1] + 1) // 2):
        raise ValueError("Subventanas temporales incompatibles con el shard.")
    bins = torch.empty(shape, dtype=torch.uint8, device=packed.device)
    bins[:, 0::2] = packed & 15
    bins[:, 1::2] = (packed[:, :shape[1] // 2] >> 4) & 15
    return bins


def encode_dt(x, window_us, source_normalized, encoding):
    """Convert stored inter-event times to the representation expected by the model."""
    if encoding not in {"linear", "log"}:
        raise ValueError(f"Codificacion temporal no soportada: {encoding}")
    if source_normalized:
        dt_us = torch.expm1(x[:, :, 3].float() * math.log1p(window_us))
    else:
        dt_us = x[:, :, 3].float()
    dt_us = dt_us.clamp(0, window_us)
    if encoding == "linear":
        encoded = dt_us / window_us
    else:
        encoded = torch.log1p(dt_us) / math.log1p(window_us)
    result = x.clone()
    result[:, :, 3] = encoded.to(result.dtype)
    return result


def thin_event_sequences(x, lengths, keep, window_us, normalize_dt):
    """Remove selected events, preserving order and recomputing inter-event times."""
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    keep = keep & valid
    counts = keep.sum(dim=1)
    dest = keep.cumsum(dim=1) - 1
    rows = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(keep)

    dt = x[:, :, 3].float()
    if normalize_dt:
        dt = torch.expm1(dt * math.log1p(window_us))
    timestamps = torch.where(valid, dt, 0).cumsum(dim=1)
    out = torch.zeros_like(x)
    kept_times = torch.zeros_like(dt)
    out[rows[keep], dest[keep]] = x[keep]
    kept_times[rows[keep], dest[keep]] = timestamps[keep]
    new_dt = torch.zeros_like(dt)
    new_dt[:, 1:] = (kept_times[:, 1:] - kept_times[:, :-1]).clamp(0, window_us)
    new_valid = torch.arange(x.shape[1], device=x.device)[None, :] < counts[:, None]
    if normalize_dt:
        new_dt = torch.log1p(new_dt) / math.log1p(window_us)
    out[:, :, 3] = torch.where(new_valid, new_dt, 0)
    return out, counts.clamp_min(1).to(lengths.dtype)


def augment_event_density(
    x,
    lengths,
    probability,
    min_drop,
    max_drop,
    window_us,
    normalize_dt,
    generator=None,
):
    selected = torch.rand(x.shape[0], device=x.device, generator=generator) < probability
    if not selected.any():
        return x, lengths
    selected_x, selected_lengths = x[selected], lengths[selected]
    rates = min_drop + torch.rand(
        selected_x.shape[0], 1, device=x.device, generator=generator
    ) * (max_drop - min_drop)
    valid = (
        torch.arange(selected_x.shape[1], device=x.device)[None, :]
        < selected_lengths[:, None]
    )
    scores = torch.rand(
        selected_x.shape[:2], device=x.device, generator=generator
    ).masked_fill(~valid, float("inf"))
    order = scores.argsort(dim=1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.shape[1], device=x.device).expand_as(order))
    remove_count = (rates.squeeze(1) * selected_lengths).round().long()
    keep = valid & (ranks >= remove_count[:, None])
    augmented, new_lengths = thin_event_sequences(
        selected_x, selected_lengths, keep, window_us, normalize_dt,
    )
    x = x.clone()
    lengths = lengths.clone()
    x[selected], lengths[selected] = augmented, new_lengths
    return x, lengths


def augment_event_density_mix(x, lengths, window_us, normalize_dt, generator=None):
    groups = torch.rand(x.shape[0], device=x.device, generator=generator)
    x = x.clone()
    lengths = lengths.clone()
    for selected, min_drop, max_drop in (
        ((groups >= 0.3) & (groups < 0.8), 0.65, 0.70),
        (groups >= 0.8, 0.98, 0.99),
    ):
        if selected.any():
            augmented, new_lengths = augment_event_density(
                x[selected],
                lengths[selected],
                1.0,
                min_drop,
                max_drop,
                window_us,
                normalize_dt,
                generator=generator,
            )
            x[selected], lengths[selected] = augmented, new_lengths
    return x, lengths


def thin_density_subwindows(x, lengths, bins, rates, window_us, normalize_dt, generator=None):
    """Reduce each temporal bin and polarity independently, with stochastic rounding."""
    valid = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]) & (bins < 10)
    groups = torch.where(valid, bins.long() * 2 + (x[:, :, 2] > 0).long(), 20)
    counts = torch.zeros((x.shape[0], 21), device=x.device, dtype=torch.long)
    counts.scatter_add_(1, groups, torch.ones_like(groups))
    expected = counts.float() * (1 - rates[:, None])
    targets = expected.floor().long()
    targets += (
        torch.rand(expected.shape, device=x.device, generator=generator) < expected - targets
    ).long()
    targets[:, 20] = 0
    scores = groups.float() + torch.rand(groups.shape, device=x.device, generator=generator)
    order = scores.argsort(dim=1)
    sorted_groups = groups.gather(1, order)
    positions = torch.arange(x.shape[1], device=x.device)[None, :].expand_as(order)
    changed = torch.ones_like(valid)
    changed[:, 1:] = sorted_groups[:, 1:] != sorted_groups[:, :-1]
    starts = torch.where(changed, positions, 0).cummax(dim=1).values
    selected_sorted = (positions - starts) < targets.gather(1, sorted_groups)
    keep = torch.zeros_like(valid)
    keep.scatter_(1, order, selected_sorted)
    return thin_event_sequences(x, lengths, keep & valid, window_us, normalize_dt)


def augment_event_density_subwindow_mix(
    x, lengths, bins, window_us, normalize_dt, generator=None
):
    groups = torch.rand(x.shape[0], device=x.device, generator=generator)
    selected = groups >= 0.3
    if not selected.any():
        return x, lengths
    group = groups[selected]
    low = torch.where(group < 0.8, 0.65, 0.98)
    high = torch.where(group < 0.8, 0.70, 0.99)
    rates = low + torch.rand(group.shape, device=x.device, generator=generator) * (high - low)
    augmented, new_lengths = thin_density_subwindows(
        x[selected], lengths[selected], bins[selected], rates, window_us, normalize_dt, generator,
    )
    x = x.clone()
    lengths = lengths.clone()
    x[selected], lengths[selected] = augmented, new_lengths
    return x, lengths


def augment_event_count(
    x,
    lengths,
    probability,
    min_events,
    max_events,
    window_us,
    normalize_dt,
    generator=None,
):
    selected = torch.rand(x.shape[0], device=x.device, generator=generator) < probability
    if not selected.any():
        return x, lengths
    selected_x, selected_lengths = x[selected], lengths[selected]
    target = torch.randint(
        min_events,
        max_events + 1,
        (len(selected_lengths),),
        device=x.device,
        generator=generator,
    )
    needs_thinning = selected_lengths > target
    if not needs_thinning.any():
        return x, lengths
    indices = selected.nonzero(as_tuple=True)[0][needs_thinning]
    selected_x, selected_lengths, target = x[indices], lengths[indices], target[needs_thinning]
    valid = (
        torch.arange(selected_x.shape[1], device=x.device)[None, :]
        < selected_lengths[:, None]
    )
    scores = torch.rand(
        selected_x.shape[:2], device=x.device, generator=generator
    ).masked_fill(~valid, float("inf"))
    order = scores.argsort(dim=1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.shape[1], device=x.device).expand_as(order))
    keep = valid & (ranks < target[:, None])
    augmented, new_lengths = thin_event_sequences(
        selected_x, selected_lengths, keep, window_us, normalize_dt,
    )
    x = x.clone()
    lengths = lengths.clone()
    x[indices], lengths[indices] = augmented, new_lengths
    return x, lengths


def seleccionar_eventos(t, polaridad, inicio, fin, perdida, rng):
    """Selecciona por subventana y polaridad, manteniendo el orden original."""
    if not 0 <= perdida <= 1 or fin <= inicio:
        raise ValueError("La perdida debe estar en [0, 1] y la ventana debe ser positiva.")
    if len(t) != len(polaridad) or np.any((t < inicio) | (t > fin)):
        raise ValueError("Los eventos deben pertenecer a la ventana y tener polaridad.")
    if not np.all(np.isin(polaridad, (-1, 1))):
        raise ValueError("Las polaridades deben ser -1 o +1.")

    bordes = np.linspace(inicio, fin, 11)
    subventana = np.searchsorted(bordes[1:-1], t, side="right")
    conservar = np.zeros(len(t), dtype=bool)
    for i in range(10):
        for signo in (-1, 1):
            indices = np.flatnonzero((subventana == i) & (polaridad == signo))
            esperado = len(indices) * (1 - perdida)
            cantidad = int(esperado)
            cantidad += rng.random() < esperado - cantidad
            if cantidad:
                conservar[rng.choice(indices, cantidad, replace=False)] = True
    return bordes, subventana, conservar
