"""DataLoader factory for the ozone graph transformer experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Subset

from src.data.st_dataset import STGraphTransformerDataset


def create_stg_transformer_dataloaders(
    data_dir: str | Path,
    batch_size: int = 8,
    input_len: int = 2,
    output_len: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    edge_pe_dim: int = 4,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create chronological train, validation, and test DataLoaders."""
    data_dir = Path(data_dir)
    dataset = STGraphTransformerDataset(
        data_path=data_dir / "stgnn_dataset.npz",
        meta_path=data_dir / "meta.pkl",
        scalers_path=data_dir / "scalers.pkl",
        input_len=input_len,
        output_len=output_len,
        edge_pe_dim=edge_pe_dim,
    )

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        train_ratio /= total_ratio
        val_ratio /= total_ratio
        test_ratio /= total_ratio

    num_samples = len(dataset)
    train_end = int(num_samples * train_ratio)
    val_end = int(num_samples * (train_ratio + val_ratio))

    indices = list(range(num_samples))
    train_dataset = Subset(dataset, indices[:train_end])
    val_dataset = Subset(dataset, indices[train_end:val_end])
    test_dataset = Subset(dataset, indices[val_end:])

    print("Chronological split:")
    print(f"  train: 0 to {train_end} ({len(train_dataset)} samples)")
    print(f"  val  : {train_end} to {val_end} ({len(val_dataset)} samples)")
    print(f"  test : {val_end} to {num_samples} ({len(test_dataset)} samples)")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader, test_loader


def verify_data_format(train_loader: DataLoader) -> None:
    """Print tensor shapes from the first training batch."""
    batch = next(iter(train_loader))
    print("Input batch format:")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key:12s}: {tuple(value.shape)}")
