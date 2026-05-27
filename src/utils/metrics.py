"""Evaluation metrics used by the ozone field estimation experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _to_numpy(values: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def calculate_mse(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> float:
    """Return mean squared error over all samples and grid cells."""
    pred_np = _to_numpy(pred)
    target_np = _to_numpy(target)
    return float(mean_squared_error(target_np.ravel(), pred_np.ravel()))


def calculate_mae(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> float:
    """Return mean absolute error over all samples and grid cells."""
    pred_np = _to_numpy(pred)
    target_np = _to_numpy(target)
    return float(mean_absolute_error(target_np.ravel(), pred_np.ravel()))


def calculate_rmse(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> float:
    """Return root mean squared error."""
    return float(np.sqrt(calculate_mse(pred, target)))


def calculate_r2(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> float:
    """Return the coefficient of determination."""
    pred_np = _to_numpy(pred)
    target_np = _to_numpy(target)
    return float(r2_score(target_np.ravel(), pred_np.ravel()))


def calculate_mape(
    pred: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    epsilon: float = 1e-8,
) -> float:
    """Return mean absolute percentage error."""
    pred_np = _to_numpy(pred)
    target_np = _to_numpy(target)
    safe_target = np.where(np.abs(target_np) < epsilon, epsilon, target_np)
    return float(np.mean(np.abs((safe_target - pred_np) / safe_target)) * 100.0)


def calculate_correlation(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> float:
    """Return Pearson correlation over flattened predictions and targets."""
    pred_flat = _to_numpy(pred).ravel()
    target_flat = _to_numpy(target).ravel()
    if np.std(pred_flat) == 0 or np.std(target_flat) == 0:
        return 0.0
    return float(np.corrcoef(pred_flat, target_flat)[0, 1])


def calculate_metrics(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> Dict[str, float]:
    """Return all reported regression metrics."""
    return {
        "mse": calculate_mse(pred, target),
        "mae": calculate_mae(pred, target),
        "rmse": calculate_rmse(pred, target),
        "r2": calculate_r2(pred, target),
        "mape": calculate_mape(pred, target),
        "correlation": calculate_correlation(pred, target),
    }
