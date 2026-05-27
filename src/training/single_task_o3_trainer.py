"""Training loop for single-task ozone field estimation."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.metrics import calculate_metrics


class SingleTaskO3Trainer:
    """Train, validate, and test a single-task O3 graph transformer."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        scaler: Any = None,
        device: str = "cuda",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        patience: int = 8,
        save_dir: str | Path = "outputs/checkpoints",
        log_dir: str | Path = "outputs/logs",
        y_channel: int = 1,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.device = device
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.y_channel = y_channel

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.criterion = nn.SmoothL1Loss()
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )

        self.patience = patience
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []

        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        print(f"Trainer initialized on {device}.")

    def _process_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            "x": batch["x"].to(self.device),
            "y": batch["y"].to(self.device),
            "edge_index": batch["edge_index"].to(self.device),
            "edge_attr": batch["edge_attr"].to(self.device),
            "node_pe": batch["node_pe"].to(self.device),
            "time_pe": batch["time_pe"].to(self.device),
            "edge_pe": batch["edge_pe"].to(self.device),
        }

    def _target_o3(self, batch_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        y_o3 = batch_data["y"][..., self.y_channel]
        if y_o3.dim() == 3:
            y_o3 = y_o3.squeeze(1)
        return y_o3

    def _predict(self, batch_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        pred = self.model(
            batch_data["x"],
            batch_data["edge_index"],
            batch_data["edge_attr"],
            batch_data["node_pe"],
            batch_data["time_pe"],
            batch_data["edge_pe"],
        )
        if pred.dim() == 3:
            pred = pred.squeeze(-1)
        return pred

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_loader, start=1):
            batch_data = self._process_batch(batch)
            target = self._target_o3(batch_data)
            pred = self._predict(batch_data)
            if pred.shape != target.shape:
                raise RuntimeError(f"Shape mismatch: pred={pred.shape}, target={target.shape}")

            loss = self.criterion(pred, target)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += float(loss.item())
            num_batches += 1
            if batch_idx % 10 == 0:
                print(f"  batch {batch_idx}/{len(self.train_loader)} | loss={loss.item():.4f}")

        avg_loss = total_loss / max(1, num_batches)
        print(f"  train loss={avg_loss:.6f} | time={time.time() - start_time:.1f}s")
        return avg_loss

    def validate_epoch(self) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                batch_data = self._process_batch(batch)
                target = self._target_o3(batch_data)
                pred = self._predict(batch_data)
                total_loss += float(self.criterion(pred, target).item())
                num_batches += 1

        return total_loss / max(1, num_batches)

    def train(self, num_epochs: int = 20, save_freq: int = 5, eval_freq: int = 1) -> Dict[str, Any]:
        print(f"Start training for {num_epochs} epochs.")

        for epoch in range(num_epochs):
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"\nEpoch {epoch + 1}/{num_epochs} | lr={current_lr:.6g}")
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            val_loss = self.best_val_loss
            if (epoch + 1) % eval_freq == 0:
                val_loss = self.validate_epoch()
                self.val_losses.append(val_loss)
                self.scheduler.step(val_loss)
                print(f"  validation loss={val_loss:.6f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self.save_checkpoint(epoch + 1, val_loss, self.save_dir / "best_o3_model.pth")
                    print("  saved new best checkpoint.")
                else:
                    self.patience_counter += 1
                    print(f"  no improvement ({self.patience_counter}/{self.patience})")

                if self.patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}.")
                    break

            if (epoch + 1) % save_freq == 0:
                self.save_checkpoint(epoch + 1, val_loss, self.save_dir / f"o3_epoch_{epoch + 1}.pth")

        self.save_checkpoint(epoch + 1, self.best_val_loss, self.save_dir / "final_o3_model.pth")
        history = {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
        }
        history_path = self.log_dir / f"history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with history_path.open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)
        print(f"Training completed. History saved to {history_path}.")
        return history

    def test_model(self) -> Dict[str, Any]:
        self.model.eval()
        preds_list = []
        targets_list = []

        print("\nRunning test evaluation.")
        with torch.no_grad():
            for batch in self.test_loader:
                batch_data = self._process_batch(batch)
                targets_list.append(self._target_o3(batch_data).cpu().numpy())
                preds_list.append(self._predict(batch_data).cpu().numpy())

        preds = np.concatenate(preds_list, axis=0)
        targets = np.concatenate(targets_list, axis=0)
        preds_real, targets_real = self._inverse_transform_o3(preds, targets)
        preds_real = np.maximum(preds_real, 0.0)

        metrics = calculate_metrics(preds_real, targets_real)
        print("Test metrics:")
        for key, value in metrics.items():
            print(f"  {key:12s}: {value:.6f}")

        result_dir = self.log_dir.parent / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        np.save(result_dir / "y_true_test.npy", targets_real)
        np.save(result_dir / "y_pred_test.npy", preds_real)
        return {"metrics": metrics, "predictions": preds_real, "targets": targets_real}

    def _inverse_transform_o3(self, preds: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.scaler is None:
            return preds, targets

        pred_flat = preds.reshape(-1, 1)
        target_flat = targets.reshape(-1, 1)
        dummy_pred = np.zeros((pred_flat.shape[0], 2), dtype=np.float32)
        dummy_target = np.zeros((target_flat.shape[0], 2), dtype=np.float32)
        dummy_pred[:, self.y_channel] = pred_flat[:, 0]
        dummy_target[:, self.y_channel] = target_flat[:, 0]

        pred_real = self.scaler.inverse_transform(dummy_pred)[:, self.y_channel].reshape(preds.shape)
        target_real = self.scaler.inverse_transform(dummy_target)[:, self.y_channel].reshape(targets.shape)
        return pred_real, target_real

    def save_checkpoint(self, epoch: int, val_loss: float, path: str | Path) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "train_loss_history": self.train_losses,
            "val_loss_history": self.val_losses,
        }
        torch.save(checkpoint, path)

    def load_best_checkpoint(self) -> bool:
        best_path = self.save_dir / "best_o3_model.pth"
        if not best_path.exists():
            return False
        checkpoint = torch.load(best_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best checkpoint from epoch {checkpoint['epoch']}.")
        return True
