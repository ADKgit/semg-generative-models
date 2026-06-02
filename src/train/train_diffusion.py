"""DDPM-style training script (noise prediction) for normalized EMG windows.

Improved experiment settings:
- Uses the improved 1D residual U-Net denoiser in `src/models/diffusion_model.py`
- Trains on the full DB1 subject-wise split (already normalized by train stats)
- Uses a simple linear beta schedule and predicts epsilon with MSE loss

Expects `data/processed/db1_windows_subject_split_normalized.npz` with:
- X_train: (N, 10, 256) float32
- X_val:   (M, 10, 256) float32
"""

from __future__ import annotations

from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.diffusion_model import DenoiseConv1D


def _make_linear_beta_schedule(num_steps: int, beta_start: float, beta_end: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (betas, alpha_bars) as 1D tensors of length num_steps."""
    betas = torch.linspace(float(beta_start), float(beta_end), int(num_steps), device=device, dtype=torch.float32)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alpha_bars


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    out_path = project_root / "results" / "diffusion_model_full_db1_improved.pt"
    out_ema_path = project_root / "results" / "diffusion_model_full_db1_improved_ema.pt"

    if not data_path.exists():
        print(f"Missing input file: {data_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    batch_size = 16
    epochs = 50
    lr = 1e-3

    num_diffusion_steps = 200
    beta_start = 1e-4
    beta_end = 2e-2

    # Optional EMA of weights (kept simple).
    use_ema = True
    ema_decay = 0.999

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DDPM-style denoiser training run (noise prediction)")
    print(f"Device: {device}")
    print(f"Schedule: T={num_diffusion_steps}, beta_start={beta_start}, beta_end={beta_end}")

    data = np.load(data_path)
    X_train = np.asarray(data["X_train"], dtype=np.float32)
    X_val = np.asarray(data["X_val"], dtype=np.float32)

    # Labels are ignored (unsupervised)

    train_ds = TensorDataset(torch.from_numpy(X_train))
    val_ds = TensorDataset(torch.from_numpy(X_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = DenoiseConv1D(
        in_channels=10,
        base_channels=64,
        num_blocks=4,
        time_emb_dim=64,
        dropout=0.0,
    ).to(device)

    ema_model = None
    if use_ema:
        ema_model = deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    _, alpha_bars = _make_linear_beta_schedule(
        num_steps=num_diffusion_steps,
        beta_start=beta_start,
        beta_end=beta_end,
        device=device,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for (x0_batch,) in train_loader:
            x0_batch = x0_batch.to(device)
            b = x0_batch.shape[0]

            t = torch.randint(0, num_diffusion_steps, (b,), device=device, dtype=torch.long)
            eps = torch.randn_like(x0_batch)

            a_bar = alpha_bars[t].view(b, 1, 1)
            x_t = torch.sqrt(a_bar) * x0_batch + torch.sqrt(1.0 - a_bar) * eps

            optimizer.zero_grad(set_to_none=True)
            eps_hat = model(x_t, t.to(torch.float32))
            loss = torch.nn.functional.mse_loss(eps_hat, eps, reduction="mean")
            loss.backward()
            optimizer.step()

            if ema_model is not None:
                # ema = decay * ema + (1 - decay) * model
                with torch.no_grad():
                    msd = model.state_dict()
                    esd = ema_model.state_dict()
                    for k, v in esd.items():
                        src = msd[k]
                        if not torch.is_floating_point(v):
                            v.copy_(src)
                        else:
                            v.mul_(ema_decay).add_(src, alpha=(1.0 - ema_decay))

            train_loss_sum += float(loss.detach().cpu().item())
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for (x0_batch,) in val_loader:
                x0_batch = x0_batch.to(device)
                b = x0_batch.shape[0]

                t = torch.randint(0, num_diffusion_steps, (b,), device=device, dtype=torch.long)
                eps = torch.randn_like(x0_batch)

                a_bar = alpha_bars[t].view(b, 1, 1)
                x_t = torch.sqrt(a_bar) * x0_batch + torch.sqrt(1.0 - a_bar) * eps

                eps_hat = model(x_t, t.to(torch.float32))
                loss = torch.nn.functional.mse_loss(eps_hat, eps, reduction="mean")

                val_loss_sum += float(loss.detach().cpu().item())
                val_batches += 1

        val_loss = val_loss_sum / max(val_batches, 1)

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_diffusion_steps": num_diffusion_steps,
            "beta_start": beta_start,
            "beta_end": beta_end,
            "in_channels": 10,
            "base_channels": 64,
            "num_blocks": 4,
            "time_emb_dim": 64,
            "dropout": 0.0,
            "use_ema": bool(use_ema),
            "ema_decay": float(ema_decay),
        },
        out_path,
    )
    print(f"Saved: {out_path}")

    if ema_model is not None:
        torch.save(
            {
                "model_state_dict": ema_model.state_dict(),
                "num_diffusion_steps": num_diffusion_steps,
                "beta_start": beta_start,
                "beta_end": beta_end,
                "in_channels": 10,
                "base_channels": 64,
                "num_blocks": 4,
                "time_emb_dim": 64,
                "dropout": 0.0,
                "use_ema": bool(use_ema),
                "ema_decay": float(ema_decay),
                "is_ema": True,
            },
            out_ema_path,
        )
        print(f"Saved EMA: {out_ema_path}")


if __name__ == "__main__":
    main()
