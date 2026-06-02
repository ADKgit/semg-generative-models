"""Minimal training script for Conv1dVAE on the full DB1 subject split.

Expects `data/processed/db1_windows_subject_split_normalized.npz` with:
- X_train: (N, 10, 256) float32
- y_train: (N,) int64 (ignored; unsupervised)
- X_val:   (M, 10, 256) float32
- y_val:   (M,) int64 (ignored; unsupervised)

Trains a VAE using MSE reconstruction loss + KL divergence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.vae import Conv1dVAE


def vae_loss(x: torch.Tensor, x_hat: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total, recon, kl) losses.

    Uses mean losses per batch.
    """
    recon = nn.functional.mse_loss(x_hat, x, reduction="mean")
    # KL divergence for N(mu, sigma^2) vs N(0,1)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total = recon + kl
    return total, recon, kl


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    out_path = project_root / "results" / "vae_model_full_db1.pt"

    if not data_path.exists():
        print(f"Missing input file: {data_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    batch_size = 32
    epochs = 20
    latent_dim = 64
    lr = 1e-3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Conv1dVAE training run (full DB1 subject split) ===")
    print(f"Device: {device}")

    data = np.load(data_path)
    X_train = data["X_train"].astype(np.float32, copy=False)
    X_val = data["X_val"].astype(np.float32, copy=False)

    # Labels are ignored (unsupervised)

    train_ds = TensorDataset(torch.from_numpy(X_train))
    val_ds = TensorDataset(torch.from_numpy(X_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = Conv1dVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            x_hat, mu, logvar = model(x_batch)
            loss, _, _ = vae_loss(x_batch, x_hat, mu, logvar)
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
                x_hat, mu, logvar = model(x_batch)
                loss, _, _ = vae_loss(x_batch, x_hat, mu, logvar)
                val_loss_sum += float(loss.detach().cpu().item())
                val_batches += 1

        val_loss = val_loss_sum / max(val_batches, 1)

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "latent_dim": latent_dim,
        },
        out_path,
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
