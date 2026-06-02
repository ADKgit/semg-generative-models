"""PSD-based comparison for EMG windows (real vs generated/reconstructed).

Project context:
- Real test data: `data/processed/db1_windows_subject_split_normalized.npz` (X_test)
- Samples file (choose one):
  - `results/generated_vae_samples_full_db1.npy`
  - `results/generated_vae_samples_full_db1_1000.npy`
    - `results/generated_diffusion_samples_full_db1_improved_1000.npy`
  - `results/generated_diffusion_samples_full_db1_improved.npy`
  - `results/generated_transformer_samples_full_db1.npy`

Data shape:
- EMG windows are expected to be (N, 10, 256) == (samples, channels, time)

Outputs:
- Figure: `results/figures/psd_comparison_<stem>.png`
- Metrics: `results/metrics/psd_comparison_<stem>.txt`

Uses only numpy/scipy/matplotlib.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _ensure_nct(x: np.ndarray) -> np.ndarray:
    """Ensure x has shape (N, 10, 256)."""
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 3:
        raise ValueError(f"Expected 3D array (N,C,T); got {x.shape}")

    if x.shape[1:] == (10, 256):
        return x

    if x.shape[1:] == (256, 10):
        return np.transpose(x, (0, 2, 1))

    raise ValueError(f"Expected (N,10,256) (or (N,256,10)); got {x.shape}")


def _choose_subset(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    n_total = int(x.shape[0])
    if n_total <= n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_total, size=n, replace=False)
    return x[idx]


def _mean_psd_per_channel(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean PSD per channel via Welch.

    x: (N, C, T)
    returns:
      f: (F,)
      psd: (C, F)
    """
    try:
        from scipy.signal import welch
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "scipy is required for PSD comparison. Install scipy and retry."
        ) from e

    n, c, t = x.shape
    if t < 2:
        raise ValueError(f"Time dimension too small for PSD: T={t}")

    # Welch supports multi-dimensional input; compute along the last axis.
    # We use nperseg=t so each window contributes one spectrum per sample.
    f, pxx = welch(
        x.astype(np.float64, copy=False),
        fs=fs,
        nperseg=t,
        noverlap=0,
        axis=-1,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    # pxx shape: (N, C, F)
    mean_pxx = pxx.mean(axis=0, dtype=np.float64)  # (C, F)
    return f.astype(np.float64), mean_pxx


def main() -> None:
    parser = argparse.ArgumentParser(description="PSD-based comparison (real X_test vs samples .npy)")
    parser.add_argument(
        "--samples",
        type=str,
        default="",
        help="Path to generated/reconstructed samples .npy (relative to repo root unless absolute).",
    )
    parser.add_argument("--n-eval", type=int, default=1000, help="Number of samples to evaluate (subsampled)")
    parser.add_argument("--seed", type=int, default=123, help="Seed for subsampling")
    parser.add_argument(
        "--fs",
        type=float,
        default=100.0,
        help="Sampling frequency for PSD (Hz).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"

    # Default to diffusion-1000 when available (user's final diffusion eval path).
    candidates = [
        project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy",
        project_root / "results" / "generated_diffusion_samples_full_db1_improved.npy",
        project_root / "results" / "generated_vae_samples_full_db1_1000.npy",
        project_root / "results" / "generated_vae_samples_full_db1.npy",
        project_root / "results" / "generated_transformer_samples_full_db1.npy",
    ]

    if args.samples:
        samples_path = Path(args.samples)
        if not samples_path.is_absolute():
            samples_path = project_root / samples_path
    else:
        samples_path = next((p for p in candidates if p.exists()), candidates[0])

    if not dataset_path.exists():
        print(f"Missing dataset: {dataset_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    if not samples_path.exists():
        print(f"Missing samples file: {samples_path}")
        print("Provide `--samples` or generate samples first.")
        return

    data = np.load(dataset_path)
    real_all = _ensure_nct(data["X_test"])
    samples_all = _ensure_nct(np.load(samples_path))

    n_real_total = int(real_all.shape[0])
    n_samp_total = int(samples_all.shape[0])

    n_eval = int(args.n_eval)
    if n_eval <= 0:
        raise ValueError(f"n-eval must be > 0; got {n_eval}")

    if n_real_total < n_eval or n_samp_total < n_eval:
        print(
            "Warning: requested n_eval exceeds available samples; "
            f"requested={n_eval}, real_total={n_real_total}, samples_total={n_samp_total}"
        )
        n_eval = int(min(n_eval, n_real_total, n_samp_total))

    real = _choose_subset(real_all, n_eval, seed=args.seed)
    samp = _choose_subset(samples_all, n_eval, seed=args.seed + 1)

    f, psd_real = _mean_psd_per_channel(real, fs=float(args.fs))
    f2, psd_samp = _mean_psd_per_channel(samp, fs=float(args.fs))

    if f.shape != f2.shape or not np.allclose(f, f2):
        raise ValueError("Frequency grids differ between real and samples PSD")

    # Summary metric: per-channel mean absolute PSD difference
    psd_diff_per_channel = np.mean(np.abs(psd_real - psd_samp), axis=1, dtype=np.float64)  # (C,)
    avg_psd_diff = float(psd_diff_per_channel.mean())

    # Plot: 10 channels
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 2, figsize=(12, 12), sharex=True)
    axes = axes.reshape(-1)

    for ch in range(10):
        ax = axes[ch]
        ax.semilogy(f, psd_real[ch], label="real", linewidth=1.5)
        ax.semilogy(f, psd_samp[ch], label="samples", linewidth=1.5)
        ax.set_title(f"Channel {ch}")
        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        if ch % 2 == 0:
            ax.set_ylabel("PSD")
        if ch >= 8:
            ax.set_xlabel("Frequency (Hz)")

    axes[0].legend(loc="best")
    fig.suptitle("PSD comparison: real vs samples", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    out_fig_dir = project_root / "results" / "figures"
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    stem = samples_path.stem
    fs_tag = f"fs{int(round(float(args.fs)))}"
    fig_path = out_fig_dir / f"psd_comparison_{stem}_{fs_tag}.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    out_metrics_dir = project_root / "results" / "metrics"
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_metrics_dir / f"psd_comparison_{stem}_{fs_tag}.txt"

    lines = [
        "=== PSD comparison (full DB1) ===",
        f"dataset={dataset_path}",
        f"samples={samples_path}",
        f"n_eval={n_eval}",
        f"real_total={n_real_total}",
        f"samples_total={n_samp_total}",
        f"fs={float(args.fs):.6f}",
        "",
        "per_channel_avg_abs_psd_diff=" + ",".join(f"{float(v):.6f}" for v in psd_diff_per_channel.tolist()),
        f"avg_abs_psd_diff={avg_psd_diff:.6f}",
        "",
        f"figure={fig_path}",
        "",
    ]

    metrics_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"Saved figure: {fig_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
