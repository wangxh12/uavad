"""One-dimensional conditional residual distributions for forecast scoring."""

import torch
from torch import nn
from torch.nn import functional as F


def _mlp(input_dim, width, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, width), nn.SiLU(),
        nn.Linear(width, width), nn.SiLU(),
        nn.Linear(width, output_dim),
    )


def heun(velocity, value, *, steps, reverse=False):
    start, dt = (1.0, -1.0 / steps) if reverse else (0.0, 1.0 / steps)
    for i in range(steps):
        t = start + i * dt
        k1 = velocity(value, t)
        k2 = velocity(value + dt * k1, start + (i + 1) * dt)
        value = value + (dt / 2) * (k1 + k2)
    return value


class GaussianResidual(nn.Module):
    def __init__(self, context_dim, width=64, min_scale=0.05):
        super().__init__()
        self.head = _mlp(context_dim, width, 2)
        self.min_scale = min_scale

    def location_scale(self, context):
        loc, raw_scale = self.head(context).split(1, dim=-1)
        return loc, F.softplus(raw_scale) + self.min_scale

    def to_base(self, context, residual):
        loc, scale = self.location_scale(context)
        return (residual - loc) / scale

    def from_base(self, context, z):
        loc, scale = self.location_scale(context)
        return loc + scale * z

    def loss(self, context, residual):
        loc, scale = self.location_scale(context)
        z = (residual - loc) / scale
        return (scale.log() + 0.5 * z.square()).mean()


class FlowResidual(nn.Module):
    def __init__(self, context_dim, width=64):
        super().__init__()
        self.head = _mlp(context_dim + 2, width, 1)

    def velocity(self, context, value, time):
        return self.head(torch.cat((context, value, time), dim=-1))

    def loss(self, context, residual):
        z = torch.randn_like(residual)
        t = torch.rand_like(residual)
        value = torch.lerp(z, residual, t)
        return F.mse_loss(self.velocity(context, value, t), residual - z)

    def _solve(self, context, value, steps, reverse):
        # value can contain one observation or several base quantiles per input.
        b, k = value.shape
        context = context[:, None, :].expand(-1, k, -1).reshape(b * k, -1)
        value = value.reshape(-1, 1)
        return heun(
            lambda u, t: self.velocity(context, u, torch.full_like(u, t)),
            value, steps=steps, reverse=reverse,
        ).reshape(b, k)

    def to_base(self, context, residual, steps=8):
        return self._solve(context, residual, steps, reverse=True)

    def from_base(self, context, z, steps=8):
        return self._solve(context, z, steps, reverse=False)
