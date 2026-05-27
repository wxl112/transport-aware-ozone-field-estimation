"""Transport-aware spatiotemporal graph transformer for ozone estimation."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv


class SpatialGraphTransformer(nn.Module):
    """TransformerConv block with edge attributes and residual normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int | None = 3,
        heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
    ) -> None:
        super().__init__()
        self.conv = TransformerConv(
            in_channels=in_channels,
            out_channels=out_channels // heads if concat else out_channels,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
            concat=concat,
        )
        self.out_proj = nn.Linear(out_channels, out_channels) if concat else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
        return_attn: bool = False,
    ):
        if return_attn:
            out, (attn_edge_index, alpha) = self.conv(
                x,
                edge_index,
                edge_attr,
                return_attention_weights=True,
            )
        else:
            out = self.conv(x, edge_index, edge_attr)
            attn_edge_index, alpha = None, None

        out = self.dropout(out)
        out = self.out_proj(out)
        out = self.norm(out)
        if return_attn:
            return out, (attn_edge_index, alpha)
        return out


class TemporalTransformer(nn.Module):
    """Temporal self-attention block applied independently for each grid cell."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        dropout: float = 0.1,
        dim_feedforward: int = 256,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, time_steps, num_nodes, d_model = src.shape
        src_reshaped = src.transpose(1, 2).reshape(batch_size * num_nodes, time_steps, d_model)

        attn_out, _ = self.self_attn(
            src_reshaped,
            src_reshaped,
            src_reshaped,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
        )
        out = self.norm1(src_reshaped + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(out))))
        out = self.norm2(out + self.dropout2(ff_out))

        return out.reshape(batch_size, num_nodes, time_steps, d_model).transpose(1, 2)


class SingleTaskO3STGraphTransformer(nn.Module):
    """Single-task graph transformer that estimates one ozone field per sample."""

    def __init__(
        self,
        input_dim: int = 38,
        hidden_dim: int = 64,
        num_layers: int = 2,
        spatial_heads: int = 4,
        temporal_heads: int = 4,
        edge_dim: int = 3,
        node_pe_dim: int = 8,
        time_pe_dim: int = 16,
        edge_pe_dim: int = 4,
        dropout: float = 0.1,
        input_len: int = 2,
        output_len: int = 1,
        use_skip_connection: bool = True,
        use_edge_attr: bool = True,
        use_temporal_attn: bool = True,
        use_pe: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.input_len = input_len
        self.output_len = output_len
        self.use_skip_connection = use_skip_connection
        self.use_edge_attr = use_edge_attr
        self.use_temporal_attn = use_temporal_attn
        self.use_pe = use_pe

        in_proj_dim = input_dim + node_pe_dim if use_pe else input_dim
        self.input_proj = nn.Linear(in_proj_dim, hidden_dim)
        actual_edge_dim = edge_dim if use_edge_attr else None

        if use_pe:
            self.time_pe_proj = nn.Linear(time_pe_dim, hidden_dim)
            self.edge_pe_proj = nn.Linear(edge_pe_dim, actual_edge_dim) if actual_edge_dim else None
        else:
            self.time_pe_proj = None
            self.edge_pe_proj = None

        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "spatial": SpatialGraphTransformer(
                            hidden_dim,
                            hidden_dim,
                            actual_edge_dim,
                            spatial_heads,
                            dropout,
                        ),
                        "temporal": TemporalTransformer(
                            hidden_dim,
                            temporal_heads,
                            dropout,
                        )
                        if use_temporal_attn
                        else nn.Identity(),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.spatial_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.temporal_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.decoder_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)

        head_in_dim = hidden_dim + input_dim if use_skip_connection else hidden_dim
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for param in self.parameters():
            if isinstance(param, torch.nn.parameter.UninitializedParameter):
                continue
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_pe: torch.Tensor,
        time_pe: torch.Tensor,
        edge_pe: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, time_steps, num_nodes, _ = x.shape
        if edge_index.dim() == 2:
            edge_index = edge_index.unsqueeze(0).expand(batch_size, -1, -1)

        if self.use_pe:
            if node_pe.dim() == 2:
                node_pe = node_pe.unsqueeze(0).expand(batch_size, -1, -1)
            x_input = torch.cat(
                [x, node_pe.unsqueeze(1).expand(-1, time_steps, -1, -1)],
                dim=-1,
            )
            time_pe_proj = self.time_pe_proj(time_pe)
            edge_pe_proj = None
            if self.use_edge_attr and self.edge_pe_proj is not None:
                if edge_pe.dim() == 2:
                    edge_pe = edge_pe.unsqueeze(0).expand(batch_size, -1, -1)
                edge_pe_proj = self.edge_pe_proj(edge_pe)
        else:
            x_input = x
            time_pe_proj = None
            edge_pe_proj = None

        h = self.input_proj(x_input)
        for layer_idx, layer in enumerate(self.layers):
            h_norm = self.spatial_norms[layer_idx](h)
            h_reshaped = h_norm.reshape(batch_size * time_steps, num_nodes, -1)
            spatial_outputs = []

            for batch_time_idx in range(batch_size * time_steps):
                batch_idx = batch_time_idx // time_steps
                time_idx = batch_time_idx % time_steps
                if self.use_edge_attr:
                    current_edge_attr = edge_attr[batch_idx, time_idx]
                    if edge_pe_proj is not None:
                        current_edge_attr = current_edge_attr + edge_pe_proj[batch_idx]
                else:
                    current_edge_attr = None

                out = layer["spatial"](
                    h_reshaped[batch_time_idx],
                    edge_index[batch_idx],
                    current_edge_attr,
                )
                spatial_outputs.append(out)

            h_spatial = torch.stack(spatial_outputs, dim=0).reshape(batch_size, time_steps, num_nodes, -1)
            h = h + h_spatial

            if self.use_pe and time_pe_proj is not None:
                h = h + time_pe_proj.unsqueeze(2)

            if self.use_temporal_attn:
                h_temporal = layer["temporal"](self.temporal_norms[layer_idx](h))
                h = h + self.dropout(h_temporal)

        h_seq = h.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, time_steps, -1)
        _, h_last = self.decoder_gru(h_seq)
        h_last = h_last.squeeze(0).reshape(batch_size, num_nodes, -1)

        if self.use_skip_connection:
            h_last = torch.cat([h_last, x[:, -1, :, :]], dim=-1)

        return self.head(h_last).squeeze(-1)

    def get_attention_weights(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_pe: torch.Tensor,
        time_pe: torch.Tensor,
        edge_pe: torch.Tensor,
        layer_idx: int = 0,
        time_step: int = -1,
    ):
        """Return spatial attention weights for one layer and time step."""
        batch_size, time_steps, num_nodes, _ = x.shape
        if edge_index.dim() == 2:
            edge_index = edge_index.unsqueeze(0).expand(batch_size, -1, -1)

        if self.use_pe:
            if node_pe.dim() == 2:
                node_pe = node_pe.unsqueeze(0).expand(batch_size, -1, -1)
            x_input = torch.cat(
                [x, node_pe.unsqueeze(1).expand(-1, time_steps, -1, -1)],
                dim=-1,
            )
            edge_pe_proj = self.edge_pe_proj(edge_pe.unsqueeze(0).expand(batch_size, -1, -1))
        else:
            x_input = x
            edge_pe_proj = None

        h = self.input_proj(x_input)
        target_time = time_steps + time_step if time_step < 0 else time_step

        for idx, layer in enumerate(self.layers):
            h_norm = self.spatial_norms[idx](h)
            h_reshaped = h_norm.reshape(batch_size * time_steps, num_nodes, -1)
            spatial_outputs = []

            for batch_time_idx in range(batch_size * time_steps):
                batch_idx = batch_time_idx // time_steps
                current_time = batch_time_idx % time_steps
                current_edge_attr = edge_attr[batch_idx, current_time] if self.use_edge_attr else None
                if current_edge_attr is not None and edge_pe_proj is not None:
                    current_edge_attr = current_edge_attr + edge_pe_proj[batch_idx]

                is_target = idx == layer_idx and batch_idx == 0 and current_time == target_time
                if is_target:
                    _, attention = layer["spatial"](
                        h_reshaped[batch_time_idx],
                        edge_index[batch_idx],
                        current_edge_attr,
                        return_attn=True,
                    )
                    return attention

                out = layer["spatial"](
                    h_reshaped[batch_time_idx],
                    edge_index[batch_idx],
                    current_edge_attr,
                )
                spatial_outputs.append(out)

            h_spatial = torch.stack(spatial_outputs, dim=0).reshape(batch_size, time_steps, num_nodes, -1)
            h = h + h_spatial
            if self.use_temporal_attn:
                h = h + self.dropout(layer["temporal"](self.temporal_norms[idx](h)))

        return None


def create_single_task_o3_model(**kwargs) -> SingleTaskO3STGraphTransformer:
    """Create the model with manuscript defaults, overridden by kwargs."""
    config = {
        "input_dim": 38,
        "hidden_dim": 64,
        "num_layers": 2,
        "spatial_heads": 4,
        "temporal_heads": 4,
        "edge_dim": 3,
        "node_pe_dim": 8,
        "time_pe_dim": 16,
        "edge_pe_dim": 4,
        "dropout": 0.1,
        "input_len": 2,
        "output_len": 1,
        "use_skip_connection": True,
        "use_edge_attr": True,
        "use_temporal_attn": True,
        "use_pe": False,
    }
    config.update(kwargs)
    return SingleTaskO3STGraphTransformer(**config)
