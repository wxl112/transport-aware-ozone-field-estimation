"""Graph construction and encoding utilities for H3-based ozone grids."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

try:
    import h3
except ImportError:  # pragma: no cover - exercised only when h3 is unavailable.
    h3 = None


def _as_region_list(region_ids: Iterable[str]) -> list[str]:
    return [str(region_id) for region_id in region_ids]


def build_h3_edge_index(
    region_ids: Iterable[str],
    k_ring: int = 2,
    coordinates: np.ndarray | None = None,
    fallback_k: int = 4,
) -> np.ndarray:
    """Build a directed edge index from H3 k-ring neighborhoods.

    If H3 is unavailable or the provided identifiers are synthetic placeholders,
    the function falls back to a coordinate k-nearest graph. This keeps the
    public synthetic example runnable while preserving the H3 pathway for the
    real study data.
    """
    region_list = _as_region_list(region_ids)
    region_set = set(region_list)
    region_to_idx = {region_id: idx for idx, region_id in enumerate(region_list)}
    edges: list[tuple[int, int]] = []

    if h3 is not None:
        try:
            for region_id in region_list:
                src = region_to_idx[region_id]
                for neighbor in h3.grid_disk(region_id, k_ring):
                    if neighbor != region_id and neighbor in region_set:
                        edges.append((src, region_to_idx[neighbor]))
        except Exception:
            edges = []

    if not edges:
        if coordinates is None:
            raise ValueError(
                "Could not construct H3 edges. Provide valid H3 IDs or coordinates "
                "for the k-nearest-neighbor fallback."
            )
        edges = _build_knn_edges(np.asarray(coordinates, dtype=np.float64), fallback_k)

    return np.asarray(edges, dtype=np.int64).T


def _build_knn_edges(coordinates: np.ndarray, k: int) -> list[tuple[int, int]]:
    if coordinates.ndim != 2 or coordinates.shape[1] < 2:
        raise ValueError("coordinates must have shape (num_nodes, 2) or larger.")

    num_nodes = coordinates.shape[0]
    if num_nodes < 2:
        raise ValueError("At least two nodes are required to build graph edges.")

    k = max(1, min(k, num_nodes - 1))
    diff = coordinates[:, None, :2] - coordinates[None, :, :2]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)

    edges: set[tuple[int, int]] = set()
    nearest = np.argsort(dist, axis=1)[:, :k]
    for src in range(num_nodes):
        for dst in nearest[src]:
            edges.add((src, int(dst)))
            edges.add((int(dst), src))
    return sorted(edges)


def compute_edge_attr(
    x_geo: np.ndarray,
    edge_index: np.ndarray,
    wind_speed: np.ndarray,
    wind_sin: np.ndarray,
    wind_cos: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Compute dynamic edge attributes from wind and geometric displacement.

    The returned attributes are wind projection along the source-to-target
    direction, source-node wind speed, and an exponential distance-decay term.
    """
    src, dst = edge_index
    source_to_target = x_geo[dst, :2] - x_geo[src, :2]
    distance = np.linalg.norm(source_to_target, axis=1) + 1e-6
    direction = source_to_target / distance[:, None]

    wind_vector = np.stack([wind_cos, wind_sin], axis=1)
    wind_projection = np.sum(direction * wind_vector[src], axis=1)
    distance_decay = np.exp(-alpha * distance)

    return np.stack(
        [wind_projection, wind_speed[src], distance_decay],
        axis=1,
    ).astype(np.float32)


def laplacian_positional_encoding(edge_index: np.ndarray, num_nodes: int, k: int = 8) -> np.ndarray:
    """Compute node-level Laplacian positional encodings."""
    if k <= 0:
        return np.zeros((num_nodes, 0), dtype=np.float32)

    data = np.ones(edge_index.shape[1], dtype=np.float32)
    adjacency = sparse.csr_matrix(
        (data, (edge_index[0], edge_index[1])),
        shape=(num_nodes, num_nodes),
    )
    adjacency = adjacency.maximum(adjacency.transpose())
    laplacian = sparse.csgraph.laplacian(adjacency, normed=True)

    usable_k = min(k, max(1, num_nodes - 2))
    if num_nodes <= 3:
        eigvals, eigvecs = np.linalg.eigh(laplacian.toarray())
    else:
        eigvals, eigvecs = eigsh(laplacian, k=usable_k + 1, which="SM", tol=1e-2)

    order = np.argsort(eigvals)
    enc = eigvecs[:, order][:, 1 : usable_k + 1].astype(np.float32)
    if enc.shape[1] < k:
        enc = np.pad(enc, ((0, 0), (0, k - enc.shape[1])), mode="constant")
    return enc


def temporal_positional_encoding(num_steps: int, dim: int) -> np.ndarray:
    """Compute sinusoidal temporal positional encodings."""
    if dim <= 0:
        return np.zeros((num_steps, 0), dtype=np.float32)

    encoding = np.zeros((num_steps, dim), dtype=np.float32)
    positions = np.arange(num_steps, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, dim, 2, dtype=np.float32) * (-np.log(10000.0) / dim))
    encoding[:, 0::2] = np.sin(positions * div)
    if dim > 1:
        encoding[:, 1::2] = np.cos(positions * div[: encoding[:, 1::2].shape[1]])
    return encoding


def edge_positional_encoding(edge_index: np.ndarray, x_geo: np.ndarray, edge_pe_dim: int = 4) -> np.ndarray:
    """Compute geometric edge positional encodings."""
    if edge_pe_dim <= 0:
        return np.zeros((edge_index.shape[1], 0), dtype=np.float32)

    src, dst = edge_index
    src_coords = x_geo[src, :2]
    dst_coords = x_geo[dst, :2]
    delta = dst_coords - src_coords
    distances = np.linalg.norm(delta, axis=1)
    max_dist = float(distances.max()) if len(distances) else 0.0
    distances = distances / max_dist if max_dist > 0 else np.zeros_like(distances)

    angles = np.arctan2(delta[:, 1], delta[:, 0])
    edge_idx_norm = np.arange(len(distances), dtype=np.float32) / max(1, len(distances))
    features = np.stack(
        [distances, np.sin(angles), np.cos(angles), edge_idx_norm],
        axis=1,
    )

    if edge_pe_dim > features.shape[1]:
        features = np.pad(features, ((0, 0), (0, edge_pe_dim - features.shape[1])), mode="constant")
    else:
        features = features[:, :edge_pe_dim]
    return features.astype(np.float32)
