"""State-conditioned sparse dynamics for one-step flight-signal forecasting."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base.forecasting import ForecastingModel


class Model(ForecastingModel, nn.Module):
    """Forecast the target and sensor channels from a multivariate history.

    The input channels are treated as the observed sensor nodes. A latent
    operating state selects a mixture of sparse, lagged linear dynamics for
    those nodes and for the forecast target. The target is not assumed to be
    present in the input window, which supports the project's MS setup.

    ``forward`` keeps the tensor output expected by forecasting callers.
    The model overrides the shared loss and anomaly-score interface for its
    sensor-dynamics objectives.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.d_model = getattr(configs, "d_model", 64)
        self.num_states = getattr(configs, "fd_num_states", 4)
        self.num_lags = min(getattr(configs, "fd_num_lags", 3), self.seq_len)
        self.aux_weight = getattr(configs, "fd_aux_weight", 0.25)
        self.sparse_weight = getattr(configs, "fd_sparse_weight", 1e-4)
        self.sensor_score_weight = getattr(configs, "fd_sensor_score_weight", 0.25)
        dropout = getattr(configs, "dropout", 0.1)

        self.temporal_projection = nn.Linear(self.seq_len, self.d_model)
        self.channel_embedding = nn.Parameter(torch.empty(1, self.enc_in, self.d_model))
        nn.init.normal_(self.channel_embedding, std=0.02)

        self.state_encoder = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.num_states),
        )

        # One sensor-to-sensor dynamics matrix per latent state and lag.
        self.sensor_dynamics = nn.Parameter(
            torch.empty(self.num_states, self.num_lags, self.enc_in, self.enc_in)
        )
        self.sensor_bias = nn.Parameter(torch.zeros(self.num_states, self.enc_in))

        # The target is predicted from observed sensor history without requiring
        # target values to be included in x_enc.
        self.target_dynamics = nn.Parameter(
            torch.empty(self.num_states, self.pred_len, self.num_lags,
                        self.enc_in, self.c_out)
        )
        self.target_bias = nn.Parameter(torch.zeros(self.num_states, self.pred_len, self.c_out))

        nn.init.xavier_uniform_(self.sensor_dynamics)
        nn.init.xavier_uniform_(self.target_dynamics)

    def _encode_state(self, x):
        # x: [batch, time, channels]
        channel_tokens = self.temporal_projection(x.transpose(1, 2))
        channel_tokens = channel_tokens + self.channel_embedding
        state_logits = self.state_encoder(channel_tokens.mean(dim=1))
        return F.softmax(state_logits, dim=-1)

    def _mix_by_state(self, state_probabilities, parameters):
        return torch.einsum("bm,m...->b...", state_probabilities, parameters)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                return_aux=False):
        if x_enc.ndim != 3 or x_enc.shape[1:] != (self.seq_len, self.enc_in):
            raise ValueError(
                f"Expected x_enc with shape [batch, {self.seq_len}, {self.enc_in}], "
                f"got {tuple(x_enc.shape)}."
            )

        state_probabilities = self._encode_state(x_enc)
        sensor_coefficients = self._mix_by_state(
            state_probabilities, self.sensor_dynamics
        )
        sensor_bias = self._mix_by_state(state_probabilities, self.sensor_bias)
        target_coefficients = self._mix_by_state(
            state_probabilities, self.target_dynamics
        )
        target_bias = self._mix_by_state(state_probabilities, self.target_bias)

        lagged_inputs = torch.stack(
            [x_enc[:, -(lag + 1), :] for lag in range(self.num_lags)], dim=1
        )
        sensor_forecast = sensor_bias + torch.einsum(
            "bkc,bkco->bo", lagged_inputs, sensor_coefficients
        )
        sensor_forecast = sensor_forecast.unsqueeze(1)

        target_forecast = target_bias + torch.einsum(
            "bkc,bpkco->bpo", lagged_inputs, target_coefficients
        )

        if not return_aux:
            return target_forecast

        return {
            "forecast": target_forecast,
            "sensor_forecast": sensor_forecast,
            "state_probabilities": state_probabilities,
            "sensor_dynamics": sensor_coefficients,
            "target_dynamics": target_coefficients,
        }

    def compute_loss(self, x_enc, target, aux_target=None):
        """Combine target prediction, sensor prediction, and sparse dynamics losses."""
        outputs = self.forward(x_enc, return_aux=True)
        target = target[:, -self.pred_len:, :]

        target_loss = F.mse_loss(outputs["forecast"], target)
        sparsity_loss = (
            outputs["sensor_dynamics"].abs().mean()
            + outputs["target_dynamics"].abs().mean()
        )
        total_loss = target_loss + self.sparse_weight * sparsity_loss
        if aux_target is not None:
            sensor_target = aux_target[:, :1, :]
            sensor_loss = F.mse_loss(outputs["sensor_forecast"], sensor_target)
            total_loss = total_loss + self.aux_weight * sensor_loss
        return total_loss

    @torch.no_grad()
    def cal_anomaly_score(self, x_enc, target, aux_target=None):
        """Score target forecast residuals together with sensor-dynamics residuals."""
        outputs = self.forward(x_enc, return_aux=True)
        target = target[:, -self.pred_len:, :]
        target_error = (outputs["forecast"] - target).abs().mean(dim=-1)

        if aux_target is None:
            return target_error

        sensor_error = (
            outputs["sensor_forecast"] - aux_target[:, :1, :]
        ).abs().mean(dim=-1)
        return target_error + self.sensor_score_weight * sensor_error
