"""Evaluate diversity of unconditional synthetic EMG windows.

This script compares diversity statistics for two generated sample sets:
- VAE samples:       results/generated_vae_samples_full_db1_1000.npy
- Diffusion samples: results/generated_diffusion_samples_full_db1_improved_1000.npy

Data convention:
- EMG windows are shaped (N, 10, 256) == (samples, channels, time)

Metrics computed per model:
1) Per-channel standard deviation across all generated samples
   - We compute std over (samples AND time) for each channel: std(x[:, ch, :]).
   - This is a simple check for overall signal variability per channel.

2) Pairwise Pearson correlation on a random subset of 100 samples (seed=42)
   - Each window is flattened to length 10*256 before comparison.
   - We compute all pairwise correlations among the 100 samples (upper triangle).
   - Report mean and std of those correlations.
   - If mean correlation > 0.95, we flag low diversity.

3) Mean pairwise Euclidean distance on the same 100-sample subset
   - Each window is flattened before distance computation.
   - We compute mean distance across all unique pairs.

Outputs:
- Prints results to console.
- Saves a text summary to: results/metrics/synthetic_diversity_eval.txt

Constraints:
- Does not import any model classes.
- Does not retrain.
"""

from __future__ import annotations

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


def _pick_subset(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Pick a fixed random subset of samples (no replacement)."""
    n_total = int(x.shape[0])
    if n_total < n:
        raise ValueError(f"Not enough samples to select subset: total={n_total}, need={n}")
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(n_total, size=int(n), replace=False)
    return x[idx]


def _pairwise_pearson_stats(flat: np.ndarray) -> tuple[float, float]:
    """Mean and std of pairwise Pearson correlation (upper triangle).

    flat: (M, D)
    """
    x = np.asarray(flat, dtype=np.float64)

    # Center each vector.
    x = x - x.mean(axis=1, keepdims=True)

    # Normalize each vector to unit norm to turn dot product into correlation.
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    x = x / norms

    # Correlation matrix (M x M). Diagonal is 1.
    corr = x @ x.T

    iu = np.triu_indices(corr.shape[0], k=1)
    vals = corr[iu]
    return float(vals.mean()), float(vals.std(ddof=0))


def _mean_pairwise_euclidean(flat: np.ndarray) -> float:
    """Mean pairwise Euclidean distance (upper triangle).

    flat: (M, D)

    Uses identity: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    """
    x = np.asarray(flat, dtype=np.float64)
    m = int(x.shape[0])

    # Squared norms per row.
    sq = np.sum(x * x, axis=1, dtype=np.float64)  # (M,)

    # Dot products.
    dot = x @ x.T  # (M, M)

    # Squared distances matrix.
    d2 = sq[:, None] + sq[None, :] - 2.0 * dot
    d2 = np.maximum(d2, 0.0)

    iu = np.triu_indices(m, k=1)
    dist = np.sqrt(d2[iu])
    return float(dist.mean())


def _eval_one(name: str, x_all: np.ndarray, *, subset_n: int, seed: int) -> list[str]:
    """Compute metrics for one generated set and return report lines."""
    x_all = _ensure_nct(x_all)

    # 1) Per-channel std over all samples and timepoints.
    per_ch_std = x_all.std(axis=(0, 2), dtype=np.float64)  # (10,)

    # 2-3) Pairwise metrics on a fixed subset.
    x_sub = _pick_subset(x_all, n=subset_n, seed=seed)
    flat = x_sub.reshape(subset_n, -1)  # flatten (10,256) -> (2560,)

    mean_corr, std_corr = _pairwise_pearson_stats(flat)
    mean_dist = _mean_pairwise_euclidean(flat)

    low_div = mean_corr > 0.95

    fmt_std = ", ".join(f"{float(v):.6f}" for v in per_ch_std.tolist())

    lines: list[str] = []
    lines.append(f"--- {name} ---")
    lines.append(f"total_samples={int(x_all.shape[0])}")
    lines.append("per_channel_std_over_(samples,time)=" + fmt_std)
    lines.append(f"pairwise_subset_n={subset_n}, seed={seed}")
    lines.append(f"pairwise_pearson_mean={mean_corr:.6f}")
    lines.append(f"pairwise_pearson_std={std_corr:.6f}")
    lines.append(f"pairwise_euclidean_mean={mean_dist:.6f}")
    lines.append(f"low_diversity_flag(mean_corr>0.95)={str(low_div)}")
    lines.append("")

    return lines


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    vae_path = project_root / "results" / "generated_vae_samples_full_db1_1000.npy"
    diff_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy"

    if not vae_path.exists():
        raise FileNotFoundError(f"Missing VAE samples: {vae_path}")
    if not diff_path.exists():
        raise FileNotFoundError(f"Missing diffusion samples: {diff_path}")

    vae = np.load(vae_path)
    diff = np.load(diff_path)

    subset_n = 100
    seed = 42

    out_lines: list[str] = []
    out_lines.append("=== Synthetic diversity evaluation (unconditional samples) ===")
    out_lines.append(f"vae_file={vae_path}")
    out_lines.append(f"diffusion_file={diff_path}")
    out_lines.append("window_shape_expected=(N,10,256)")
    out_lines.append("")
    out_lines.append("Metrics notes:")
    out_lines.append("- per_channel_std_over_(samples,time): std computed across all samples and timepoints, per channel")
    out_lines.append("- pairwise Pearson/distance: computed on a fixed random subset of 100 samples (seed=42), after flattening each window")
    out_lines.append("- low_diversity_flag: set True if mean pairwise Pearson correlation > 0.95")
    out_lines.append("")

    out_lines.extend(_eval_one("VAE", vae, subset_n=subset_n, seed=seed))
    out_lines.extend(_eval_one("Diffusion", diff, subset_n=subset_n, seed=seed))

    text = "\n".join(out_lines).rstrip() + "\n"
    print(text)

    out_path = project_root / "results" / "metrics" / "synthetic_diversity_eval.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
