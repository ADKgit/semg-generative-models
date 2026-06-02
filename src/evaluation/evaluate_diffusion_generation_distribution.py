"""Diffusion generation: distribution + PSD evaluation (full DB1 improved).

Compares:
- Real test windows: `data/processed/db1_windows_subject_split_normalized.npz` (X_test)
- Diffusion generated windows: `results/generated_diffusion_samples_full_db1_improved_1000.npy`

Evaluation subset:
- Uses a fixed subset of 1000 real X_test samples (seeded) and up to 1000 generated samples.

Metrics:
- Per-channel mean/std (time-domain)
- Average absolute mean difference (across channels)
- Average absolute std difference (across channels)
- Simple FFT power spectrum difference (mean abs diff of mean power over frequency bins)
- PSD comparison plot (Welch, fs=100 Hz)

Outputs:
- Distribution metrics: `results/metrics/generation_distribution_eval_generated_diffusion_samples_full_db1_improved_1000.txt`
- PSD metrics:          `results/metrics/psd_comparison_generated_diffusion_samples_full_db1_improved_1000_fs100.txt`
- PSD figure:           `results/figures/psd_comparison_generated_diffusion_samples_full_db1_improved_1000_fs100.png`

Uses only numpy/scipy/matplotlib.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _ensure_nct(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected (N,C,T); got {x.shape}")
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


def _channel_mean_std(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=(0, 2), dtype=np.float64)
    std = x.std(axis=(0, 2), dtype=np.float64)
    return mean.astype(np.float64), std.astype(np.float64)


def _mean_fft_power(x: np.ndarray) -> np.ndarray:
    """Mean one-sided FFT power per channel.

    x: (N, C, T)
    returns: (C, F)
    """
    x64 = x.astype(np.float64, copy=False)
    fft = np.fft.rfft(x64, axis=-1)
    power = (np.abs(fft) ** 2) / float(x.shape[-1])
    return power.mean(axis=0, dtype=np.float64)


def _mean_psd_welch(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean PSD per channel using Welch.

    returns: f (F,), psd (C, F)
    """
    from scipy.signal import welch

    n, c, t = x.shape
    f, pxx = welch(
        x.astype(np.float64, copy=False),
        fs=float(fs),
        nperseg=t,
        noverlap=0,
        axis=-1,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    return f.astype(np.float64), pxx.mean(axis=0, dtype=np.float64)


def _format_vec(v: np.ndarray, decimals: int = 6) -> str:
    fmt = f"{{:.{decimals}f}}"
    return "[" + ", ".join(fmt.format(float(x)) for x in v.tolist()) + "]"


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    gen_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy"

    out_dist_metrics = project_root / "results" / "metrics" / (
        "generation_distribution_eval_generated_diffusion_samples_full_db1_improved_1000.txt"
    )
    out_psd_metrics = project_root / "results" / "metrics" / (
        "psd_comparison_generated_diffusion_samples_full_db1_improved_1000_fs100.txt"
    )
    out_fig = project_root / "results" / "figures" / (
        "psd_comparison_generated_diffusion_samples_full_db1_improved_1000_fs100.png"
    )

    if not dataset_path.exists():
        print(f"Missing dataset: {dataset_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    if not gen_path.exists():
        print(f"Missing generated diffusion samples: {gen_path}")
        print("Run: python src/evaluation/generate_diffusion_samples.py")
        return

    data = np.load(dataset_path)
    real_all = _ensure_nct(data["X_test"])
    gen_all = _ensure_nct(np.load(gen_path))

    seed = 123

    n_real_total = int(real_all.shape[0])
    n_gen_total = int(gen_all.shape[0])

    # Compare against a fixed subset of 1000 real X_test samples (or fewer if not available).
    n_eval = int(min(1000, n_real_total, n_gen_total))
    if n_eval < 1000:
        print(
            "Warning: fewer than 1000 samples available; "
            f"using n_eval={n_eval} (real_total={n_real_total}, generated_total={n_gen_total})"
        )

    real = _choose_subset(real_all, n_eval, seed=seed)
    gen = _choose_subset(gen_all, n_eval, seed=seed + 1)

    # Time-domain metrics
    real_mean, real_std = _channel_mean_std(real)
    gen_mean, gen_std = _channel_mean_std(gen)
    abs_mean_diff = np.abs(real_mean - gen_mean)
    abs_std_diff = np.abs(real_std - gen_std)

    avg_abs_mean_diff = float(abs_mean_diff.mean())
    avg_abs_std_diff = float(abs_std_diff.mean())

    # Simple FFT power metric
    real_fft = _mean_fft_power(real)
    gen_fft = _mean_fft_power(gen)
    mean_spectral_power_diff = np.mean(np.abs(real_fft - gen_fft), axis=1, dtype=np.float64)
    avg_mean_spectral_power_diff = float(mean_spectral_power_diff.mean())

    # PSD plot (Welch)
    fs = 100.0
    f, psd_real = _mean_psd_welch(real, fs=fs)
    f2, psd_gen = _mean_psd_welch(gen, fs=fs)
    if f.shape != f2.shape or not np.allclose(f, f2):
        raise ValueError("Frequency grids differ between real and generated PSD")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 2, figsize=(12, 12), sharex=True)
    axes = axes.reshape(-1)

    for ch in range(10):
        ax = axes[ch]
        ax.semilogy(f, psd_real[ch], label="real", linewidth=1.5)
        ax.semilogy(f, psd_gen[ch], label="diffusion", linewidth=1.5)
        ax.set_title(f"Channel {ch}")
        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        if ch % 2 == 0:
            ax.set_ylabel("PSD")
        if ch >= 8:
            ax.set_xlabel("Frequency (Hz)")

    axes[0].legend(loc="best")
    fig.suptitle("PSD comparison: real vs diffusion generated", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    if out_fig.exists():
        raise FileExistsError(f"Refusing to overwrite existing figure: {out_fig}")
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    # PSD difference metric (same idea as other PSD evaluator)
    psd_diff_per_channel = np.mean(np.abs(psd_real - psd_gen), axis=1, dtype=np.float64)
    avg_abs_psd_diff = float(psd_diff_per_channel.mean())

    # Save distribution metrics
    out_dist_metrics.parent.mkdir(parents=True, exist_ok=True)
    if out_dist_metrics.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics file: {out_dist_metrics}")

    dist_lines = [
        "=== Generation distribution evaluation (full DB1) ===",
        f"dataset={dataset_path}",
        f"generated={gen_path}",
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
        f"avg_abs_mean_diff={avg_abs_mean_diff:.6f}",
        f"avg_abs_std_diff={avg_abs_std_diff:.6f}",
        "",
        "--- Per-channel frequency-domain stats ---",
        "(mean absolute difference of mean FFT power spectrum)",
        f"mean_spectral_power_diff={_format_vec(mean_spectral_power_diff)}",
        f"avg_mean_spectral_power_diff={avg_mean_spectral_power_diff:.6f}",
        "",
    ]
    out_dist_metrics.write_text("\n".join(dist_lines) + "\n", encoding="utf-8")

    # Save PSD metrics
    out_psd_metrics.parent.mkdir(parents=True, exist_ok=True)
    if out_psd_metrics.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics file: {out_psd_metrics}")

    psd_lines = [
        "=== PSD comparison (full DB1) ===",
        f"dataset={dataset_path}",
        f"samples={gen_path}",
        f"n_eval={n_eval}",
        f"real_total={n_real_total}",
        f"samples_total={n_gen_total}",
        f"fs={fs:.6f}",
        "",
        "per_channel_avg_abs_psd_diff=" + ",".join(f"{float(v):.6f}" for v in psd_diff_per_channel.tolist()),
        f"avg_abs_psd_diff={avg_abs_psd_diff:.6f}",
        "",
        f"figure={out_fig}",
        "",
    ]
    out_psd_metrics.write_text("\n".join(psd_lines) + "\n", encoding="utf-8")

    print("\n".join(dist_lines))
    print(f"Saved metrics: {out_dist_metrics}")
    print("\n".join(psd_lines))
    print(f"Saved metrics: {out_psd_metrics}")
    print(f"Saved PSD figure: {out_fig}")


if __name__ == "__main__":
    main()
