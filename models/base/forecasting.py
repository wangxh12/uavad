"""Shared loss and anomaly-score interface for forecasting models."""

import torch
import torch.nn.functional as F


class ForecastingModel:
    """Default forecasting objectives, overridable by individual models."""

    def compute_loss(self, x_enc, target, aux_target=None):
        forecast = self(x_enc, None, None, None)
        target = target[:, -forecast.size(1):, :]
        return F.mse_loss(forecast.float(), target)

    @staticmethod
    def _forecast_error(forecast, target):
        target = target[:, -forecast.size(1):, :]
        return (forecast.float() - target).abs().mean(dim=-1)

    @torch.no_grad()
    def cal_anomaly_score(self, x_enc, target, aux_target=None):
        forecast = self(x_enc, None, None, None)
        return self._forecast_error(forecast, target)
