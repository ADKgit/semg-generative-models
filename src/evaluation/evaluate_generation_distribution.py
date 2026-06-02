"""Distribution-level evaluation for generated EMG windows.

Compares:
- Real windows: `data/processed/db1_windows_subject_split_normalized.npz` (X_test)
- Generated windows from one of:
    - `results/generated_vae_samples_full_db1_1000.npy`
    - `results/generated_vae_samples_full_db1.npy`
    - `results/generated_diffusion_samples_full_db1_improved_1000.npy`
  - `results/generated_diffusion_samples_full_db1_improved.npy`

Metrics (per channel):
- mean
- std
- absolute mean difference (|mean_real - mean_gen|)
- absolute std difference (|std_real - std_gen|)
- FFT power spectrum difference: mean absolute difference of mean power over frequency bins

Outputs a text report under `results/metrics/`.

Notes:
- Expected window shape is (N, 10, 256) == (N, channels, time).
- Uses full arrays if small; otherwise uses fixed-size random subsets (seeded).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _ensure_nct(x: np.ndarray) -> np.ndarray:
    """Ensure shape is (N, C, T) with C=10, T=256."""
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 3:
        raise ValueError(f"Expected 3D array (N,C,T); got shape {x.shape}")

    if x.shape[1:] == (10, 256):
        return x

    # Common accidental transpose: (N, T, C)
    if x.shape[1:] == (256, 10):
        return np.transpose(x, (0, 2, 1))

    raise ValueError(f"Expected shape (N,10,256) (or (N,256,10)); got {x.shape}")


def _choose_subset(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    n_total = int(x.shape[0])
    if n_total <= n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_total, size=n, replace=False)
    return x[idx]


def _channel_mean_std(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over samples and time. Returns (C,), (C,)"""
    mean = x.mean(axis=(0, 2), dtype=np.float64)
    std = x.std(axis=(0, 2), dtype=np.float64)
    return mean.astype(np.float64), std.astype(np.float64)


def _mean_power_spectrum(x: np.ndarray) -> np.ndarray:
    """Mean FFT power spectrum per channel.

    x: (N, C, T)
    returns: (C, F) mean power where F = T//2 + 1
    """
    x64 = x.astype(np.float64, copy=False)
    fft = np.fft.rfft(x64, axis=-1)
    power = (np.abs(fft) ** 2) / float(x.shape[-1])
    return power.mean(axis=0, dtype=np.float64)


def _format_vec(v: np.ndarray, decimals: int = 6) -> str:
    fmt = f"{{:.{decimals}f}}"
    return "[" + ", ".join(fmt.format(float(x)) for x in v.tolist()) + "]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Distribution-level evaluation for generated EMG windows")
    parser.add_argument(
        "--generated",
        type=str,
        default="",
        help="Path to generated .npy. If omitted, tries VAE then diffusion default paths.",
    )
    parser.add_argument("--max-eval", type=int, default=1000, help="Max samples to use from each set")
    parser.add_argument("--seed", type=int, default=123, help="RNG seed for sub-sampling")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"

    # Default to the diffusion-1000 file when present (user's final diffusion eval path).
    # VAE files remain supported and will produce distinct output filenames via the stem.
    default_candidates = [
        project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy",
        project_root / "results" / "generated_diffusion_samples_full_db1_improved.npy",
        project_root / "results" / "generated_vae_samples_full_db1_1000.npy",
        project_root / "results" / "generated_vae_samples_full_db1.npy",
    ]

    if args.generated:
        generated_path = Path(args.generated)
        if not generated_path.is_absolute():
            generated_path = project_root / generated_path
    else:
        generated_path = next((p for p in default_candidates if p.exists()), default_candidates[0])

    if not dataset_path.exists():
        print(f"Missing dataset file: {dataset_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    if not generated_path.exists():
        print(f"Missing generated file: {generated_path}")
        print("Generate samples first, e.g.:")
        print("  python src/evaluation/generate_vae_samples.py")
        print("  python src/evaluation/generate_diffusion_samples.py")
        return

    data = np.load(dataset_path)
    real_all = _ensure_nct(data["X_test"])
    gen_all = _ensure_nct(np.load(generated_path))

    n_real_total = int(real_all.shape[0])
    n_gen_total = int(gen_all.shape[0])

    n_eval = int(args.max_eval)
    if n_eval <= 0:
        raise ValueError(f"max-eval must be > 0; got {n_eval}")

    # Requirement: compare against a fixed subset of 1000 real X_test samples.
    # If either input has fewer than n_eval samples, fall back to the smaller size.
    if n_real_total < n_eval or n_gen_total < n_eval:
        print(
            "Warning: requested n_eval exceeds available samples; "
            f"requested={n_eval}, real_total={n_real_total}, generated_total={n_gen_total}"
        )
        n_eval = int(min(n_eval, n_real_total, n_gen_total))
        if n_eval <= 0:
            raise ValueError(f"No samples to evaluate: real={n_real_total}, gen={n_gen_total}")

    real = _choose_subset(real_all, n_eval, seed=args.seed)
    gen = _choose_subset(gen_all, n_eval, seed=args.seed + 1)

    # Time-domain mean/std
    real_mean, real_std = _channel_mean_std(real)
    gen_mean, gen_std = _channel_mean_std(gen)

    abs_mean_diff = np.abs(real_mean - gen_mean)
    abs_std_diff = np.abs(real_std - gen_std)

    # Frequency-domain power spectrum
    real_psd = _mean_power_spectrum(real)  # (C, F)
    gen_psd = _mean_power_spectrum(gen)  # (C, F)
    mean_spectral_power_diff = np.mean(np.abs(real_psd - gen_psd), axis=1, dtype=np.float64)

    # Output
    out_dir = project_root / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = generated_path.stem
    out_path = out_dir / f"generation_distribution_eval_{stem}.txt"

    lines = [
        "=== Generation distribution evaluation (full DB1) ===",
        f"dataset={dataset_path}",
        f"generated={generated_path}",
        f"n_eval={n_eval}",
        f"real_total={n_real_total}",
        f"generated_total={n_gen_total}",
        "",
        "--- Per-channel time-domain stats ---",
        f"real_mean={_format_vec(real_mean)}",
        f"gen_mean={_format_vec(gen_mean)}",
        f"real_std={_format_vec(real_std)}",
        f"gen_std={_format_vec(gen_std)}",
        f"abs_mean_diff={_format_vec(abs_mean_diff)}",
        f"abs_std_diff={_format_vec(abs_std_diff)}",
        f"avg_abs_mean_diff={float(abs_mean_diff.mean()):.6f}",
        f"avg_abs_std_diff={float(abs_std_diff.mean()):.6f}",
        "",
        "--- Per-channel frequency-domain stats ---",
        "(mean absolute difference of mean FFT power spectrum)",
        f"mean_spectral_power_diff={_format_vec(mean_spectral_power_diff)}",
        f"avg_mean_spectral_power_diff={float(mean_spectral_power_diff.mean()):.6f}",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"Saved metrics: {out_path}")


if __name__ == "__main__":
    main()
