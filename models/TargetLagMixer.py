"""Forecast an unobserved target with window-conditioned per-variable lag mixing.

The encoder keeps a token at every sensor and history position. The readout
changes how each sensor's history is summarized before mixing sensors to
predict the target. No target history or future sensor values are required.
"""

import torch
from torch import nn
from torch.nn import functional as F

from models.base.forecasting import ForecastingModel


class TemporalBlock(nn.Module):
    """Shared causal temporal encoder, applied independently to each sensor."""

    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.left_pad = 2 * dilation
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(
            width, width, kernel_size=3, dilation=dilation, groups=width
        )
        self.feature_mix = nn.Conv1d(width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch * sensors, width, history]
        z = self.norm(x.transpose(1, 2)).transpose(1, 2)
        z = self.temporal(F.pad(z, (self.left_pad, 0)))
        return x + self.dropout(self.feature_mix(F.gelu(z)))


class LagReadout(nn.Module):
    """Refine a learned lag distribution with a bounded, input-dependent update."""

    def __init__(self, seq_len, n_vars, width, n_heads, mode):
        super().__init__()
        if width % n_heads:
            raise ValueError("TargetLagMixer requires d_model to be divisible by n_heads")
        if mode not in ("shared", "fixed", "adaptive"):
            raise ValueError(f"Unknown TargetLagMixer readout: {mode}")

        self.n_heads = n_heads
        self.head_dim = width // n_heads
        self.mode = mode
        self.lag_prior = nn.Parameter(torch.zeros(1, 1, seq_len, n_heads))
        self.value = nn.Linear(width, width)
        if mode != "shared":
            self.sensor_lag_bias = nn.Parameter(torch.zeros(1, n_vars, seq_len, n_heads))
        if mode == "adaptive":
            context_dim = n_vars * n_heads
            self.context_summary = nn.Linear(width, n_heads, bias=False)
            self.context_query = nn.Sequential(
                nn.LayerNorm(context_dim), nn.Linear(context_dim, width)
            )
            self.token_key = nn.Linear(width, width, bias=False)
            nn.init.normal_(self.token_key.weight, std=0.02)

    def lag_weights(self, tokens, query_offset=None):
        # tokens: [batch, sensors, history, width]
        batch, sensors, history, _ = tokens.shape
        logits = self.lag_prior
        if self.mode != "shared":
            # Separate the common lag pattern from per-sensor deviations.
            bias = self.sensor_lag_bias
            logits = logits + (bias - bias.mean(dim=1, keepdim=True))
        if self.mode == "adaptive":
            # Pool over time for the query, with sensor identities still separate.
            context = self.context_summary(tokens.mean(dim=2)).flatten(1)
            query = self.context_query(context)
            if query_offset is not None:
                query = query + query_offset
            query = query.reshape(batch, 1, 1, self.n_heads, self.head_dim)
            keys = self.token_key(tokens).unflatten(-1, (self.n_heads, self.head_dim))
            delta = (query * keys).sum(dim=-1) * self.head_dim ** -0.5
            logits = logits + delta.tanh()

        # Mix across lags within each sensor, not across sensors. Keep all
        # sensor summaries separate until the same output head reads them.
        return logits.softmax(dim=2).expand(batch, sensors, history, self.n_heads)

    def forward(self, tokens, query_offset=None):
        values = self.value(tokens).unflatten(-1, (self.n_heads, self.head_dim))
        return (self.lag_weights(tokens, query_offset).unsqueeze(-1) * values).sum(dim=2).flatten(-2)


class Model(ForecastingModel, nn.Module):
    """TargetLagMixer: input [batch, history, sensors], output [batch, horizon, targets]."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out
        width = configs.d_model
        n_vars = configs.enc_in

        self.input_projection = nn.Linear(1, width)
        self.sensor_embedding = nn.Parameter(torch.empty(1, n_vars, 1, width))
        nn.init.normal_(self.sensor_embedding, std=0.02)
        self.encoder = nn.Sequential(*(
            TemporalBlock(width, 2 ** i, configs.dropout)
            for i in range(configs.e_layers)
        ))
        self.head = nn.Sequential(
            nn.Linear(n_vars * width, configs.d_ff),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.pred_len * self.c_out),
        )
        self.readout = LagReadout(
            configs.seq_len, n_vars, width, configs.n_heads,
            getattr(configs, "tlm_readout", "adaptive"),
        )
        self.anchor_len = getattr(configs, "tlm_anchor_len", 0)
        if not 0 <= self.anchor_len <= configs.seq_len:
            raise ValueError("tlm_anchor_len must be between 0 and seq_len")
        if self.anchor_len:
            # Preserve ordered joint sensor readings instead of aggregating
            # every channel over time before any cross-sensor interaction.
            self.anchor = nn.Sequential(
                nn.Linear(self.anchor_len * n_vars, configs.d_ff), nn.GELU(),
                nn.Dropout(configs.dropout),
            )
            self.anchor_forecast = nn.Linear(configs.d_ff, self.pred_len * self.c_out)
            self.update_gate = nn.Linear(configs.d_ff, self.pred_len * self.c_out)
            nn.init.zeros_(self.update_gate.weight)
            nn.init.zeros_(self.update_gate.bias)
        self.recent_query = None
        if getattr(configs, "tlm_recent_query", False):
            if not self.anchor_len or self.readout.mode != "adaptive":
                raise ValueError("tlm_recent_query requires a nonzero anchor and adaptive readout")
            self.recent_query = nn.Linear(configs.d_ff, width, bias=False)
            nn.init.zeros_(self.recent_query.weight)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        batch, history, sensors = x_enc.shape
        tokens = self.input_projection(x_enc.transpose(1, 2).unsqueeze(-1))
        tokens = tokens + self.sensor_embedding
        encoded = self.encoder(tokens.flatten(0, 1).transpose(1, 2))
        encoded = encoded.transpose(1, 2).reshape(batch, sensors, history, -1)
        # The recent joint context can change *which* past positions contribute,
        # not just rescale the lag correction after temporal pooling.
        recent = query_offset = None
        if self.recent_query is not None:
            recent = self.anchor(x_enc[:, -self.anchor_len:].flatten(1))
            query_offset = self.recent_query(recent)
        lag_update = self.head(self.readout(encoded, query_offset).flatten(1))
        if self.anchor_len:
            if recent is None:
                recent = self.anchor(x_enc[:, -self.anchor_len:].flatten(1))
            gate = 2 * self.update_gate(recent).sigmoid()
            forecast = self.anchor_forecast(recent) + gate * lag_update
        else:
            forecast = lag_update
        return forecast.reshape(batch, self.pred_len, self.c_out)
