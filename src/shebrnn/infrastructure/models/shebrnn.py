"""SHEBRNN PyTorch model architecture and checkpoint factory."""

import math
import torch
import torch.nn as nn


class SHEBRNN(nn.Module):
    """
    Shack-Hartmann Event-Based Recurrent Neural Network.

    Input:
        x: [B, T, 4]
           canales = [x_pixel, y_pixel, polarity, delta_t]

    Output:
        y: [B, 2]
           centroide estimado [x, y]
    """

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 128,
        output_size: int = 2,
        num_layers: int = 1,
        bidirectional: bool = True,
        input_xy_divisor: float = 1.0,
        dt_multiplier: float = 1.0,
        initial_state_std: float = 0.0,
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.output_size = output_size
        if (not math.isfinite(input_xy_divisor) or input_xy_divisor <= 0
                or not math.isfinite(dt_multiplier) or dt_multiplier <= 0
                or not math.isfinite(initial_state_std) or initial_state_std < 0):
            raise ValueError("Preprocesamiento o estado inicial invalido.")
        self.input_xy_divisor = input_xy_divisor
        self.dt_multiplier = dt_multiplier
        self.initial_state_std = initial_state_std
        self.head = nn.Linear(hidden_size * (2 if bidirectional else 1), output_size)

    def forward(self, x, lengths=None):
        """
        x:
            Tensor [B, T, 4]

        lengths:
            Tensor [B] con largo real de cada secuencia.
            Útil cuando usas padding.
        """
        if self.input_xy_divisor != 1.0 or self.dt_multiplier != 1.0:
            x = x.clone()
            x[:, :, :2] /= self.input_xy_divisor
            x[:, :, 3] *= self.dt_multiplier
        h0 = None
        if self.initial_state_std:
            directions = 2 if self.bidirectional else 1
            h0 = torch.randn(
                self.num_layers * directions, x.shape[0], self.hidden_size,
                device=x.device, dtype=x.dtype,
            ) * self.initial_state_std
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, h = self.gru(packed, h0)
        else:
            _, h = self.gru(x, h0)

        # h: [num_layers * directions, B, hidden_size]
        if self.bidirectional:
            h_last = torch.cat((h[-2], h[-1]), dim=1)
        else:
            h_last = h[-1]

        return self.head(h_last)


def model_config_from_checkpoint(checkpoint):
    config = checkpoint.get("model_config")
    if config is None:
        # Checkpoints created before model metadata used a 32-node, unidirectional GRU.
        return {
            "input_size": 4,
            "hidden_size": 32,
            "output_size": 2,
            "num_layers": 1,
            "bidirectional": False,
        }
    return {
        "input_size": config.get("input_size", 4),
        "hidden_size": config.get("hidden_size", 128),
        "output_size": config.get("output_size", 2),
        "num_layers": config.get("num_layers", 1),
        "bidirectional": config.get("bidirectional", True),
    }


def model_from_checkpoint(checkpoint):
    config = model_config_from_checkpoint(checkpoint)
    if checkpoint.get("paper_mode", False):
        radius = checkpoint["output_normalization_scale"]
        window_us = checkpoint["window_us"]
        if (checkpoint.get("dt_encoding") != "linear" or config["bidirectional"]
                or checkpoint.get("normalize_xy") is not False
                or checkpoint.get("input_xy_unit") != "pixel"
                or checkpoint.get("target_unit") != "pixel"
                or checkpoint.get("target_scale_from_pixels") != 1.0
                or not math.isclose(radius, 18.5976 / 2)):
            raise ValueError("Checkpoint incompatible con el preprocesamiento del paper.")
        config.update(input_xy_divisor=radius, dt_multiplier=window_us / 1000.,
                      initial_state_std=0.1)
    return SHEBRNN(**config)
