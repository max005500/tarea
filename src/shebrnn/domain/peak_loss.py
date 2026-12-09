"""Position and temporal-difference losses for consecutive centroid estimates."""

import math

import torch
from torch import nn


class PeakAwareLoss(nn.Module):
    def __init__(self, d_ref, dt_ref, alpha=2.0, lambda_vel=0.5,
                 power=2.0, max_weight=10.0):
        super().__init__()
        values = (d_ref, dt_ref, alpha, lambda_vel, power, max_weight)
        if (not all(math.isfinite(v) for v in values) or d_ref <= 0 or dt_ref <= 0
                or alpha < 0 or lambda_vel < 0 or power <= 0 or max_weight < 1):
            raise ValueError("Parámetros de pérdida inválidos.")
        self.d_ref, self.dt_ref = float(d_ref), float(dt_ref)
        self.alpha, self.lambda_vel = alpha, lambda_vel
        self.power, self.max_weight = power, max_weight

    def forward(self, pred, target, timestamps):
        if (pred.shape != target.shape or pred.ndim != 3 or pred.shape[1] < 2
                or pred.shape[2] != 2 or timestamps.shape != pred.shape[:2]):
            raise ValueError("Se requieren predicciones y etiquetas [B,K,2] y tiempos [B,K].")
        dt = timestamps[:, 1:] - timestamps[:, :-1]
        if not torch.isfinite(dt).all() or (dt <= 0).any():
            raise ValueError("Los tiempos deben ser finitos y estrictamente crecientes.")
        pred, target = pred.float(), target.float()
        scale = (self.dt_ref / dt).to(pred).unsqueeze(-1)
        dy = (target[:, 1:] - target[:, :-1]) * scale
        dp = (pred[:, 1:] - pred[:, :-1]) * scale
        distance = torch.linalg.vector_norm(dy, dim=-1)
        weights = (1 + self.alpha * (distance / self.d_ref).pow(self.power)).clamp(
            max=self.max_weight
        ).detach()
        weights = torch.cat((torch.ones_like(weights[:, :1]), weights), dim=1)
        error = (pred - target).square().sum(dim=-1)
        position = (weights * error).sum() / weights.sum()
        dynamic = (dp - dy).square().sum(dim=-1).mean()
        return position + self.lambda_vel * dynamic, {
            "loss_pos": position.detach(), "loss_dyn": dynamic.detach(),
            "weight_mean": weights.mean().detach(),
            "weight_max": weights.max().detach(),
            "weight_saturated": (weights >= self.max_weight).float().mean().detach(),
        }


def predict_group(model, events, lengths):
    if events.ndim != 4 or events.shape[-1] != 4 or lengths.shape != events.shape[:2]:
        raise ValueError("Se requieren eventos [B,K,T,4] y longitudes [B,K].")
    b, k, t, d = events.shape
    if torch.any((lengths < 1) | (lengths > t)):
        raise ValueError("Longitudes de eventos inválidas.")
    pred = model(events.reshape(b * k, t, d), lengths.reshape(-1).cpu().long())
    return pred.reshape(b, k, 2)
