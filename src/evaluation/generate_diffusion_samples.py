"""Generate EMG windows via simple reverse diffusion sampling (full DB1 improved).

Loads:
- EMA denoiser checkpoint: `results/diffusion_model_full_db1_improved_ema.pt`

Uses the same linear beta schedule as training:
- num_diffusion_steps = 200
- beta_start = 1e-4
- beta_end = 2e-2

Starts from Gaussian noise (1000, 10, 256) and samples x_{t-1} from x_t for t=T-1..0.
Saves final generated samples to `results/generated_diffusion_samples_full_db1_improved_1000.npy`.

This is a minimal, practical baseline (not an industrial DDPM implementation).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


def _make_linear_beta_schedule(
    num_steps: int,
    beta_start: float,
    beta_end: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (betas, alphas, alpha_bars, posterior_variance)."""
    betas = torch.linspace(float(beta_start), float(beta_end), int(num_steps), device=device, dtype=torch.float32)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    # Posterior variance: beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
    alpha_bars_prev = torch.cat([torch.ones(1, device=device, dtype=torch.float32), alpha_bars[:-1]], dim=0)
    posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
    posterior_variance = torch.clamp(posterior_variance, min=1e-20)

    return betas, alphas, alpha_bars, posterior_variance


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.models.diffusion_model import DenoiseConv1D

    ckpt_path = project_root / "results" / "diffusion_model_full_db1_improved_ema.pt"
    out_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy"

    num_samples = 1000
    batch_samples = 50
    channels = 10
    seq_len = 256

    # Schedule (must match training)
    num_diffusion_steps = 200
    beta_start = 1e-4
    beta_end = 2e-2

    if not ckpt_path.exists():
        print(f"Missing checkpoint: {ckpt_path}")
        print("Run: python src/train/train_diffusion.py")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Unexpected checkpoint format: expected a dict with 'model_state_dict'.")

    # Ensure schedule matches the checkpoint if present.
    ckpt_steps = int(ckpt.get("num_diffusion_steps", num_diffusion_steps))
    if ckpt_steps != num_diffusion_steps:
        raise ValueError(f"Checkpoint num_diffusion_steps={ckpt_steps} != expected {num_diffusion_steps}")

    model = DenoiseConv1D(
        in_channels=int(ckpt.get("in_channels", channels)),
        base_channels=int(ckpt.get("base_channels", 64)),
        num_blocks=int(ckpt.get("num_blocks", 4)),
        time_emb_dim=int(ckpt.get("time_emb_dim", 64)),
        dropout=float(ckpt.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    betas, alphas, alpha_bars, posterior_variance = _make_linear_beta_schedule(
        num_steps=num_diffusion_steps,
        beta_start=beta_start,
        beta_end=beta_end,
        device=device,
    )

    # Sampling 1000 windows on CPU can be slow; generate in smaller batches.
    all_samples: list[np.ndarray] = []
    num_done = 0

    with torch.inference_mode():
        while num_done < num_samples:
            cur = int(min(batch_samples, num_samples - num_done))
            batch_idx = num_done // batch_samples + 1
            num_batches = int((num_samples + batch_samples - 1) // batch_samples)
            print(f"Sampling batch {batch_idx}/{num_batches} (n={cur})")

            # Start from x_T ~ N(0, I)
            x = torch.randn(cur, channels, seq_len, device=device)

            for t in reversed(range(num_diffusion_steps)):
                if t % 20 == 0:
                    print(f"  t={t}/{num_diffusion_steps - 1}")

                t_batch = torch.full((cur,), float(t), device=device, dtype=torch.float32)
                eps_hat = model(x, t_batch)

                beta_t = betas[t]
                alpha_t = alphas[t]
                alpha_bar_t = alpha_bars[t]

                # DDPM mean (predicting epsilon)
                coef = beta_t / torch.sqrt(1.0 - alpha_bar_t)
                mean = (1.0 / torch.sqrt(alpha_t)) * (x - coef * eps_hat)

                if t == 0:
                    x = mean
                else:
                    var = posterior_variance[t]
                    noise = torch.randn_like(x)
                    x = mean + torch.sqrt(var) * noise

            all_samples.append(x.detach().cpu().numpy().astype(np.float32, copy=False))
            num_done += cur

    samples = np.concatenate(all_samples, axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, samples)

    print(f"Generated samples: shape={samples.shape}, dtype={samples.dtype}")
    print(
        "Stats: "
        f"min={float(samples.min()):.6f}, max={float(samples.max()):.6f}, "
        f"mean={float(samples.mean()):.6f}, std={float(samples.std()):.6f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
