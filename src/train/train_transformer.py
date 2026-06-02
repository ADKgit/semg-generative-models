"""Minimal training script for TransformerGenerator on the full DB1 subject split.

Expects `data/processed/db1_windows_subject_split_normalized.npz` with:
- X_train: (N, 10, 256) float32
- y_train: (N,) int64 (ignored; unsupervised)
- X_val:   (M, 10, 256) float32
- y_val:   (M,) int64 (ignored; unsupervised)

Trains a Transformer autoencoder using MSE reconstruction loss only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.transformer_generator import TransformerGenerator


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    out_path = project_root / "results" / "transformer_model_full_db1.pt"

    if not data_path.exists():
        print(f"Missing input file: {data_path}")
        print("Run: python src/data/split_db1_by_subject.py")
        print("Then: python src/data/renormalize_subject_split.py")
        return

    batch_size = 32
    epochs = 20
    lr = 1e-3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== TransformerGenerator training run (full DB1 subject split) ===")
    print(f"Device: {device}")

    data = np.load(data_path)
    X_train = data["X_train"].astype(np.float32, copy=False)
    X_val = data["X_val"].astype(np.float32, copy=False)

    # Labels are ignored (unsupervised)

    train_ds = TensorDataset(torch.from_numpy(X_train))
    val_ds = TensorDataset(torch.from_numpy(X_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = TransformerGenerator(
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            x_hat = model(x_batch)
            loss = torch.nn.functional.mse_loss(x_hat, x_batch, reduction="mean")
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.detach().cpu().item())
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for (x_batch,) in val_loader:
                x_batch = x_batch.to(device)
                x_hat = model(x_batch)
                loss = torch.nn.functional.mse_loss(x_hat, x_batch, reduction="mean")
                val_loss_sum += float(loss.detach().cpu().item())
                val_batches += 1

        val_loss = val_loss_sum / max(val_batches, 1)

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "d_model": 64,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 128,
            "seq_len": 256,
            "dropout": 0.1,
        },
        out_path,
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
