"""Evaluation for Transformer reconstructions on the full DB1 test set.

Loads:
- Real test windows: `data/processed/db1_windows_subject_split_normalized.npz` (X_test)
- Transformer checkpoint: `results/transformer_model_full_db1.pt`

Evaluates reconstructions on:
- the full test set if size <= 1000
- otherwise a fixed random subset of 1000 samples (fixed seed)

Computes:
- average MSE
- average Pearson correlation (flattened)
- real mean/std
- reconstructed mean/std

Saves summary metrics to `results/metrics/transformer_eval_metrics_full_db1.txt`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models.transformer_generator import TransformerGenerator


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    a = a - a.mean()
    b = b - b.mean()

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def _batch_pearson_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Pearson corr for a batch.

    a, b: (B, C, T)
    returns: (B,)
    """
    a2 = np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)
    b2 = np.asarray(b, dtype=np.float64).reshape(b.shape[0], -1)

    a2 = a2 - a2.mean(axis=1, keepdims=True)
    b2 = b2 - b2.mean(axis=1, keepdims=True)

    denom = np.linalg.norm(a2, axis=1) * np.linalg.norm(b2, axis=1)
    num = np.sum(a2 * b2, axis=1)
    corr = np.full((a2.shape[0],), np.nan, dtype=np.float64)
    mask = denom > 0
    corr[mask] = num[mask] / denom[mask]
    return corr


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    ckpt_path = project_root / "results" / "transformer_model_full_db1.pt"
    out_path = project_root / "results" / "metrics" / "transformer_eval_metrics_full_db1.txt"

    if not dataset_path.exists():
        print(f"Missing dataset file: {dataset_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    if not ckpt_path.exists():
        print(f"Missing checkpoint: {ckpt_path}")
        print("Run: python src/train/train_transformer.py")
        return

    data = np.load(dataset_path)
    X_test = np.asarray(data["X_test"], dtype=np.float32)

    if X_test.ndim != 3 or X_test.shape[1:] != (10, 256):
        raise ValueError(f"Expected X_test shape (N,10,256); got {X_test.shape}")

    # Evaluate on full test set if it's not huge; otherwise a fixed random subset.
    max_eval = 1000
    seed = 123
    n_total = int(X_test.shape[0])
    if n_total <= max_eval:
        idx = np.arange(n_total)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_eval, replace=False)

    real = X_test[idx]
    n_eval = int(real.shape[0])
    print(f"Evaluating n={n_eval} samples (test total={n_total})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    batch_size = 128
    mse_sum = 0.0
    corr_sum = 0.0
    corr_count = 0
    recon_sum = 0.0
    recon_sumsq = 0.0
    real_sum = float(real.sum(dtype=np.float64))
    real_sumsq = float(np.square(real.astype(np.float64)).sum())
    elem_count = int(real.size)

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        x = torch.from_numpy(real[start:end]).to(device)
        with torch.no_grad():
            x_hat = model(x)
        recon = x_hat.detach().cpu().numpy().astype(np.float32, copy=False)

        diff = recon - real[start:end]
        mse_per = np.mean(diff * diff, axis=(1, 2), dtype=np.float64)
        mse_sum += float(mse_per.sum(dtype=np.float64))

        corr = _batch_pearson_corr(real[start:end], recon)
        corr_sum += float(np.nansum(corr))
        corr_count += int(np.sum(~np.isnan(corr)))

        recon_sum += float(recon.sum(dtype=np.float64))
        recon_sumsq += float(np.square(recon.astype(np.float64)).sum())

    avg_mse = float(mse_sum / max(n_eval, 1))
    avg_corr = float(corr_sum / max(corr_count, 1))

    real_mean = float(real_sum / elem_count)
    real_var = float(real_sumsq / elem_count - real_mean * real_mean)
    real_std = float(np.sqrt(max(real_var, 0.0)))

    recon_mean = float(recon_sum / elem_count)
    recon_var = float(recon_sumsq / elem_count - recon_mean * recon_mean)
    recon_std = float(np.sqrt(max(recon_var, 0.0)))

    print("=== Transformer reconstruction evaluation (full DB1) ===")
    print(f"n_eval={n_eval}")
    print(f"avg_mse={avg_mse:.6f}")
    print(f"avg_pearson_corr={avg_corr:.6f}")
    print(f"real_mean={real_mean:.6f}")
    print(f"real_std={real_std:.6f}")
    print(f"reconstructed_mean={recon_mean:.6f}")
    print(f"reconstructed_std={recon_std:.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"n_eval={n_eval}",
        f"avg_mse={avg_mse:.6f}",
        f"avg_pearson_corr={avg_corr:.6f}",
        f"real_mean={real_mean:.6f}",
        f"real_std={real_std:.6f}",
        f"reconstructed_mean={recon_mean:.6f}",
        f"reconstructed_std={recon_std:.6f}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved metrics: {out_path}")


if __name__ == "__main__":
    main()
