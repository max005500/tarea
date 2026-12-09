"""Causal GRU for individual asynchronous events."""

import math
import torch
from torch import nn

from shebrnn.domain.scintillation_spectral import (
    PHYSICS_SPECTRAL_SIZE, PHYSICS_SPECTRAL_SPEC, SPECTRAL_SIZE, SPECTRAL_SPEC,
)

EVENT_FEATURES = ("x_normalized", "y_normalized", "time_us_normalized", "polarity")
DELTA_EVENT_FEATURES = ("x_normalized", "y_normalized", "polarity", "log_delta_time")


def checkpoint_time_encoding(checkpoint):
    encoding = checkpoint.get("time_encoding", "absolute")
    expected = {"absolute": EVENT_FEATURES, "delta": DELTA_EVENT_FEATURES}
    if (checkpoint.get("schema") != "scintillation-event-gru-v1"
            or encoding not in expected or checkpoint.get("features") != list(expected[encoding])):
        raise ValueError("Checkpoint de eventos incompatible.")
    return encoding


def encode_events(events, sensor_size, time_scale_us, time_encoding="absolute",
                  previous_time_us=None):
    """Encode chronological [x, y, t_us, polarity] events without aggregation."""
    if events.ndim != 2 or events.shape[1] != 4 or len(events) == 0:
        raise ValueError("Se requiere una secuencia no vacía de eventos [N, 4].")
    if not torch.isfinite(events).all() or (events[:, 2] < 0).any():
        raise ValueError("Los eventos y tiempos deben ser finitos y no negativos.")
    if (events[1:, 2] < events[:-1, 2]).any():
        raise ValueError("Los tiempos de eventos deben ser no decrecientes.")
    if not ((events[:, 3] == -1) | (events[:, 3] == 1)).all():
        raise ValueError("La polaridad debe ser -1 o +1.")
    if (len(sensor_size) != 2 or any(v <= 0 for v in sensor_size)
            or time_scale_us <= 0):
        raise ValueError("Escalas de entrada inválidas.")
    if time_encoding not in ("absolute", "delta"):
        raise ValueError("Codificación temporal desconocida.")
    if previous_time_us is not None:
        if (time_encoding != "delta" or not math.isfinite(previous_time_us)
                or previous_time_us < 0 or previous_time_us > events[0, 2].item()):
            raise ValueError("Tiempo anterior incompatible.")
    if ((events[:, :2] < 0).any() or (events[:, 0] >= sensor_size[0]).any()
            or (events[:, 1] >= sensor_size[1]).any()):
        raise ValueError("Coordenadas fuera del sensor.")
    result = events.float().clone()
    result[:, 0] = result[:, 0] / sensor_size[0] - .5
    result[:, 1] = result[:, 1] / sensor_size[1] - .5
    if time_encoding == "absolute":
        result[:, 2] /= time_scale_us
        return result
    times = events[:, 2].to(torch.float64)
    dt = torch.empty_like(times)
    dt[0] = 0 if previous_time_us is None else times[0] - previous_time_us
    dt[1:] = times[1:] - times[:-1]
    dt = torch.log1p(dt.clamp(0, time_scale_us)) / math.log1p(time_scale_us)
    return torch.stack((result[:, 0], result[:, 1], result[:, 3], dt.float()), dim=1)


class EventScintillationGRU(nn.Module):
    def __init__(self, hidden_size=16, num_layers=1):
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("hidden_size debe ser un entero positivo.")
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers debe ser un entero positivo.")
        self.gru = nn.GRU(4, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, events, lengths):
        state = self.encode_state(events, lengths)
        return self.estimate(state)

    def encode_state(self, events, lengths):
        if events.ndim != 3 or events.shape[-1] != 4 or lengths.shape != (len(events),):
            raise ValueError("Eventos o longitudes incompatibles.")
        if ((lengths < 1) | (lengths > events.shape[1])).any():
            raise ValueError("Longitudes de eventos inválidas.")
        packed = nn.utils.rnn.pack_padded_sequence(
            events, lengths.cpu().long(), batch_first=True, enforce_sorted=False)
        _, state = self.gru(packed)
        return state

    def update(self, events, state=None):
        """Consume consecutive encoded events and return the new GRU state."""
        if events.ndim != 3 or events.shape[-1] != 4 or events.shape[1] == 0:
            raise ValueError("Se requiere al menos un evento por secuencia.")
        _, state = self.gru(events, state)
        return state

    def estimate(self, state):
        return torch.nn.functional.softplus(self.head(state[-1])).squeeze(-1)


class SpectralScintillationGRU(EventScintillationGRU):
    def __init__(self, hidden_size=32, num_layers=2, spectral_mean=None, spectral_scale=None,
                 spectral_size=SPECTRAL_SIZE):
        super().__init__(hidden_size, num_layers)
        self.head = nn.Linear(hidden_size + spectral_size, 1)
        mean = torch.zeros(spectral_size) if spectral_mean is None else torch.as_tensor(spectral_mean)
        scale = torch.ones(spectral_size) if spectral_scale is None else torch.as_tensor(spectral_scale)
        if (mean.shape != (spectral_size,) or scale.shape != (spectral_size,)
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or (scale <= 0).any()):
            raise ValueError("Normalización espectral inválida.")
        self.register_buffer("spectral_mean", mean.float())
        self.register_buffer("spectral_scale", scale.float())

    def forward(self, events, lengths, spectral):
        return self.estimate(self.encode_state(events, lengths), spectral)

    def estimate(self, state, spectral):
        if (spectral.shape != (state.shape[1], len(self.spectral_mean))
                or not torch.isfinite(spectral).all()):
            raise ValueError("Características espectrales incompatibles.")
        normalized = (spectral - self.spectral_mean) / self.spectral_scale
        combined = torch.cat((state[-1], normalized), dim=-1)
        return torch.nn.functional.softplus(self.head(combined)).squeeze(-1)


def model_from_event_checkpoint(checkpoint):
    checkpoint_time_encoding(checkpoint)
    architecture = checkpoint.get("architecture", "gru")
    if architecture == "gru":
        model = EventScintillationGRU(checkpoint["hidden_size"], checkpoint.get("num_layers", 1))
    elif architecture == "spectral-gru" and checkpoint.get("spectral_spec") == SPECTRAL_SPEC:
        model = SpectralScintillationGRU(checkpoint["hidden_size"], checkpoint.get("num_layers", 1))
    elif (architecture == "physics-spectral-gru"
          and checkpoint.get("spectral_spec") == PHYSICS_SPECTRAL_SPEC):
        model = SpectralScintillationGRU(checkpoint["hidden_size"], checkpoint.get("num_layers", 1),
                                         spectral_size=PHYSICS_SPECTRAL_SIZE)
    else:
        raise ValueError("Arquitectura o configuración espectral incompatible.")
    model.load_state_dict(checkpoint["model"])
    return model
