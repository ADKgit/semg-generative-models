"""Reconstruct EMG windows using a trained TransformerGenerator (full DB1 test set).

Loads:
- Test windows: `data/processed/db1_windows_subject_split_normalized.npz` (X_test)
- Model checkpoint: `results/transformer_model_full_db1.pt`

Runs reconstruction on the first 8 test samples and saves to:
- `results/generated_transformer_samples_full_db1.npy`

Prints shape, dtype, min, max, mean, std.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models.transformer_generator import TransformerGenerator


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    ckpt_path = project_root / "results" / "transformer_model_full_db1.pt"
    out_path = project_root / "results" / "generated_transformer_samples_full_db1.npy"

    k = 8

    if not data_path.exists():
        print(f"Missing dataset file: {data_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    if not ckpt_path.exists():
        print(f"Missing checkpoint: {ckpt_path}")
        print("Run: python src/train/train_transformer.py")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(data_path)
    X_test = np.asarray(data["X_test"], dtype=np.float32)

    if X_test.shape[0] < k:
        raise ValueError(f"Need at least {k} test samples; got {X_test.shape[0]}")
    if X_test.shape[1:] != (10, 256):
        raise ValueError(f"Expected X_test shape (N,10,256); got {X_test.shape}")

    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Unexpected checkpoint format: expected a dict with 'model_state_dict'.")

    model = TransformerGenerator(
        d_model=int(ckpt.get("d_model", 64)),
        nhead=int(ckpt.get("nhead", 4)),
        num_layers=int(ckpt.get("num_layers", 2)),
        dim_feedforward=int(ckpt.get("dim_feedforward", 128)),
        seq_len=int(ckpt.get("seq_len", 256)),
        dropout=float(ckpt.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x = torch.from_numpy(X_test[:k]).to(device)

    with torch.no_grad():
        x_hat = model(x)

    samples = x_hat.detach().cpu().numpy().astype(np.float32, copy=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, samples)

    print(f"Reconstructed samples: shape={samples.shape}, dtype={samples.dtype}")
    print(
        "Stats: "
        f"min={float(samples.min()):.6f}, max={float(samples.max()):.6f}, "
        f"mean={float(samples.mean()):.6f}, std={float(samples.std()):.6f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
