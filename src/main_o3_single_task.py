"""Main training entry point for the ozone field estimation model."""

from __future__ import annotations

import argparse
import json
import os
import random
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.data_module import create_stg_transformer_dataloaders, verify_data_format
from src.models.single_task_o3_graph_transformer import create_single_task_o3_model
from src.training.single_task_o3_trainer import SingleTaskO3Trainer


def seed_everything(seed: int = 42) -> None:
    """Set major random seeds for reproducible training runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def serialize_metrics(obj: Any) -> Any:
    """Convert numpy and torch objects into JSON-serializable objects."""
    if isinstance(obj, dict):
        return {key: serialize_metrics(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [serialize_metrics(item) for item in obj]
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def get_original_dataset(loader_dataset):
    """Unwrap torch Subset objects to recover dataset metadata."""
    if hasattr(loader_dataset, "dataset"):
        return get_original_dataset(loader_dataset.dataset)
    return loader_dataset


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the transport-aware ozone field estimation model.")
    parser.add_argument("--data-dir", default="data/synthetic", help="Directory containing stgnn_dataset.npz, meta.pkl, and scalers.pkl.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for checkpoints, logs, and predictions.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--input-len", type=int, default=2, help="Number of days in the exogenous input window.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument("--patience", type=int, default=8, help="Early-stopping patience.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Training device.")
    parser.add_argument("--use-pe", action="store_true", help="Enable node/time/edge positional encodings.")
    parser.add_argument("--no-skip", action="store_true", help="Disable the target-day exogenous skip connection.")
    parser.add_argument("--no-edge-attr", action="store_true", help="Disable dynamic wind-aware edge attributes.")
    parser.add_argument("--no-temporal-attn", action="store_true", help="Disable the temporal self-attention block.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> float:
    args = args or parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "logs"
    result_dir = output_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Transport-aware ozone field estimation")
    print(f"time       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"seed       : {args.seed}")
    print(f"device     : {device}")
    print(f"data       : {args.data_dir}")
    print("=" * 72)

    try:
        train_loader, val_loader, test_loader = create_stg_transformer_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            input_len=args.input_len,
            edge_pe_dim=4,
            num_workers=args.num_workers,
        )
        verify_data_format(train_loader)
        dataset = get_original_dataset(train_loader.dataset)
    except Exception as exc:
        print(f"Data loading failed: {exc}")
        traceback.print_exc()
        return 0.0

    try:
        model = create_single_task_o3_model(
            input_dim=dataset.F,
            input_len=args.input_len,
            use_pe=args.use_pe,
            use_skip_connection=not args.no_skip,
            use_edge_attr=not args.no_edge_attr,
            use_temporal_attn=not args.no_temporal_attn,
        )
        param_count = sum(
            param.numel()
            for param in model.parameters()
            if not isinstance(param, torch.nn.parameter.UninitializedParameter)
        )
        print(f"Model parameters: {param_count:,}")
    except Exception as exc:
        print(f"Model creation failed: {exc}")
        traceback.print_exc()
        return 0.0

    trainer = SingleTaskO3Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scaler=dataset.scaler_y,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        save_dir=checkpoint_dir,
        log_dir=log_dir,
    )

    try:
        batch = next(iter(train_loader))
        batch_gpu = {key: value.to(device) for key, value in batch.items() if hasattr(value, "to")}
        with torch.no_grad():
            pred = trainer.model(
                batch_gpu["x"],
                batch_gpu["edge_index"],
                batch_gpu["edge_attr"],
                batch_gpu["node_pe"],
                batch_gpu["time_pe"],
                batch_gpu["edge_pe"],
            )
        print(f"Sanity-check output shape: {tuple(pred.shape)}")
    except Exception as exc:
        print(f"Forward-pass sanity check failed: {exc}")
        traceback.print_exc()
        return 0.0

    try:
        history = trainer.train(num_epochs=args.epochs, save_freq=5, eval_freq=1)
        trainer.load_best_checkpoint()
        test_results = trainer.test_model()
    except Exception as exc:
        print(f"Training or evaluation failed: {exc}")
        traceback.print_exc()
        return 0.0

    final_r2 = float(test_results["metrics"].get("r2", 0.0))
    report = {
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "config": vars(args),
        "test_metrics": serialize_metrics(test_results["metrics"]),
        "training_history": serialize_metrics(history),
    }
    report_path = result_dir / f"o3_eval_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"Saved evaluation report to {report_path}.")
    return final_r2


if __name__ == "__main__":
    main()
