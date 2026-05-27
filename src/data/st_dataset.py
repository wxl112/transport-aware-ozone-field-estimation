"""PyTorch dataset for spatiotemporal ozone graph samples."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.graph_transformer_graph_utils import (
    build_h3_edge_index,
    compute_edge_attr,
    edge_positional_encoding,
    laplacian_positional_encoding,
    temporal_positional_encoding,
)


class STGraphTransformerDataset(Dataset):
    """Create sliding-window samples for same-day ozone field estimation.

    The input window is X[t-input_len+1:t], including the target-day exogenous
    drivers. The target is y[t]. Target ozone is never included in the input
    feature tensor.
    """

    def __init__(
        self,
        data_path: str | Path,
        meta_path: str | Path,
        scalers_path: str | Path,
        input_len: int = 2,
        output_len: int = 1,
        node_pe_dim: int = 8,
        time_pe_dim: int = 16,
        edge_pe_dim: int = 4,
        k_ring: int = 2,
        sanitize: bool = True,
    ) -> None:
        super().__init__()
        self.data_path = Path(data_path)
        self.meta_path = Path(meta_path)
        self.scalers_path = Path(scalers_path)

        arrays = np.load(self.data_path)
        self.X = torch.from_numpy(arrays["X"]).float()
        self.y = torch.from_numpy(arrays["y"]).float()
        self.X_geo = torch.from_numpy(arrays["X_geo"]).float()

        with self.meta_path.open("rb") as file:
            self.meta = pickle.load(file)
        with self.scalers_path.open("rb") as file:
            scalers = pickle.load(file)

        self.scaler_y = scalers.get("scaler_y")
        self.T, self.N, self.F = self.X.shape
        self.input_len = input_len
        self.output_len = output_len
        self.node_pe_dim = node_pe_dim
        self.time_pe_dim = time_pe_dim
        self.edge_pe_dim = edge_pe_dim
        self.sanitize = sanitize
        self.wind_indices = self.meta.get("wind_indices", [0, 1, 2])

        self.edge_index = self._build_static_graph(k_ring)
        self.node_pe = self._compute_laplacian_pe()
        self.time_pe = self._compute_temporal_pe()
        self.edge_pe = self._compute_edge_pe()
        self.max_idx = self.T - self.input_len + 1

        if self.max_idx <= 0:
            raise ValueError("The time series is shorter than input_len.")

        print(
            "Dataset ready: "
            f"X={tuple(self.X.shape)}, y={tuple(self.y.shape)}, "
            f"edges={self.edge_index.shape[1]}, samples={len(self)}"
        )

    def _build_static_graph(self, k_ring: int) -> torch.LongTensor:
        edge_index = build_h3_edge_index(
            self.meta["region_ids"],
            k_ring=k_ring,
            coordinates=self.X_geo.numpy(),
        )
        return torch.from_numpy(edge_index).long()

    def _compute_laplacian_pe(self) -> torch.Tensor:
        enc = laplacian_positional_encoding(
            self.edge_index.numpy(),
            self.N,
            k=self.node_pe_dim,
        )
        return torch.from_numpy(enc).float()

    def _compute_temporal_pe(self) -> torch.Tensor:
        enc = temporal_positional_encoding(self.T, self.time_pe_dim)
        return torch.from_numpy(enc).float()

    def _compute_edge_pe(self) -> torch.Tensor:
        enc = edge_positional_encoding(
            self.edge_index.numpy(),
            self.X_geo.numpy(),
            edge_pe_dim=self.edge_pe_dim,
        )
        return torch.from_numpy(enc).float()

    def __len__(self) -> int:
        return self.max_idx

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t_target = idx + self.input_len - 1
        t_start = t_target - self.input_len + 1
        t_end = t_target + 1

        x = self.X[t_start:t_end]
        y = self.y[t_target : t_target + self.output_len]
        edge_attr = self._compute_dynamic_edge_attr(t_start, t_end)
        time_pe = self.time_pe[t_start:t_end]

        return {
            "x": x,
            "y": y,
            "edge_index": self.edge_index,
            "edge_attr": edge_attr,
            "node_pe": self.node_pe,
            "time_pe": time_pe,
            "edge_pe": self.edge_pe,
            "time_idx": torch.arange(t_start, t_end),
            "sample_idx": torch.tensor(idx),
        }

    def _compute_dynamic_edge_attr(self, t_start: int, t_end: int) -> torch.Tensor:
        edge_attrs = []
        idx_spd, idx_sin, idx_cos = self.wind_indices

        for t_idx in range(t_start, t_end):
            edge_attr = compute_edge_attr(
                self.X_geo.numpy(),
                self.edge_index.numpy(),
                self.X[t_idx, :, idx_spd].numpy(),
                self.X[t_idx, :, idx_sin].numpy(),
                self.X[t_idx, :, idx_cos].numpy(),
            )
            if self.sanitize:
                edge_attr = np.nan_to_num(edge_attr, nan=0.0, posinf=0.0, neginf=0.0)
            edge_attrs.append(edge_attr)

        return torch.from_numpy(np.stack(edge_attrs, axis=0)).float()

    def inverse_transform_y(self, y_norm: torch.Tensor) -> torch.Tensor:
        """Inverse transform two-channel pollutant targets."""
        if self.scaler_y is None:
            return y_norm

        shape = tuple(y_norm.shape)
        y_flat = y_norm.detach().cpu().numpy().reshape(-1, 2)
        y_real = self.scaler_y.inverse_transform(y_flat)
        return torch.from_numpy(y_real.reshape(shape)).float()
