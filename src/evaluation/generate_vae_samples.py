"""Generate synthetic EMG windows by sampling a trained VAE (full DB1 run).

- Loads a trained VAE checkpoint from `results/vae_model_full_db1.pt`
- Samples latent vectors z ~ N(0, 1)
- Decodes them into synthetic windows shaped (1000, 10, 256)
- Saves samples to `results/generated_vae_samples_full_db1_1000.npy`

No plotting or metrics are computed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.models.vae import Conv1dVAE

    ckpt_path = project_root / "results" / "vae_model_full_db1.pt"
    out_path = project_root / "results" / "generated_vae_samples_full_db1_1000.npy"

    num_samples = 1000

    if not ckpt_path.exists():
        print(f"Missing checkpoint: {ckpt_path}")
        print("Run: python src/train/train_vae.py")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict", ckpt)
        latent_dim = int(ckpt.get("latent_dim", 64))
    else:
        state_dict = ckpt
        latent_dim = 64

    model = Conv1dVAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim, device=device)
        x_hat = model.decode(z)  # (num_samples, 10, 256)

    samples = x_hat.detach().cpu().numpy().astype(np.float32, copy=False)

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
