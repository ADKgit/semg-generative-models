"""Compute unbiased RBF-kernel MMD^2 for real vs synthetic EMG windows.

Compares the subject-wise normalized DB1 test split against unconditional
synthetic windows from the VAE and diffusion generators.

Outputs:
- evaluation_outputs/mmd_results.txt
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _ensure_nct(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array (N,C,T); got {x.shape}")
    if x.shape[1:] == (10, 256):
        return x
    if x.shape[1:] == (256, 10):
        return np.transpose(x, (0, 2, 1))
    raise ValueError(f"Expected (N,10,256) (or (N,256,10)); got {x.shape}")


def _flatten_windows(x: np.ndarray) -> torch.Tensor:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array before flattening; got {x.shape}")
    return torch.from_numpy(x.reshape(x.shape[0], -1)).to(torch.float32)


def _pairwise_sq_dists(x: torch.Tensor) -> torch.Tensor:
    x2 = (x * x).sum(dim=1, keepdim=True)
    dist2 = x2 + x2.T - 2.0 * (x @ x.T)
    return torch.clamp(dist2, min=0.0)


def _median_heuristic_bandwidth(x: torch.Tensor) -> float:
    dist2 = _pairwise_sq_dists(x)
    n = int(dist2.shape[0])
    mask = ~torch.eye(n, dtype=torch.bool, device=dist2.device)
    vals = dist2[mask]
    vals = vals[vals > 0]
    if vals.numel() == 0:
        raise ValueError("Cannot compute median heuristic bandwidth: no positive pairwise distances")
    median_dist2 = torch.median(vals)
    bandwidth = torch.sqrt(median_dist2 / 2.0)
    return float(bandwidth.item())


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, bandwidth: float) -> torch.Tensor:
    dist2 = _pairwise_sq_dists(torch.cat([x, y], dim=0))
    n = int(x.shape[0])
    xy = dist2[:n, n:]
    return torch.exp(-xy / (2.0 * bandwidth * bandwidth))


def _mmd2_unbiased(x: torch.Tensor, y: torch.Tensor, bandwidth: float) -> float:
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Unbiased estimator expects equal sample sizes; got {x.shape[0]} and {y.shape[0]}")
    n = int(x.shape[0])
    if n < 2:
        raise ValueError("Need at least 2 samples per set for unbiased MMD^2")

    k_xx = _rbf_kernel(x, x, bandwidth)
    k_yy = _rbf_kernel(y, y, bandwidth)
    k_xy = _rbf_kernel(x, y, bandwidth)

    sum_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (n * (n - 1))
    sum_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (n * (n - 1))
    sum_xy = k_xy.mean()

    mmd2 = sum_xx + sum_yy - 2.0 * sum_xy
    return float(mmd2.item())


def _load_samples(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing samples file: {path}")
    return _ensure_nct(np.load(path))


def _prepare_subset(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    x = _ensure_nct(x)
    n_total = int(x.shape[0])
    n_use = int(min(n, n_total))
    if n_use <= 0:
        raise ValueError(f"No samples available to evaluate from array with shape {x.shape}")
    if n_total == n_use:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_total, size=n_use, replace=False)
    return x[idx]


def _format2(value: float) -> str:
    return f"{value:.2g}"


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    vae_path = project_root / "results" / "generated_vae_samples_full_db1_1000.npy"
    diffusion_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy"
    out_path = project_root / "evaluation_outputs" / "mmd_results.txt"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset_path}")

    real_data = np.load(dataset_path)
    real_all = _ensure_nct(real_data["X_test"])
    real_1000 = _prepare_subset(real_all, n=1000, seed=42)

    vae_all = _load_samples(vae_path)
    diff_all = _load_samples(diffusion_path)

    # Use at most 1000 synthetic samples, matching the real subset size.
    vae_1000 = _prepare_subset(vae_all, n=1000, seed=42)
    diff_1000 = _prepare_subset(diff_all, n=1000, seed=42)

    real_t = _flatten_windows(real_1000)
    vae_t = _flatten_windows(vae_1000)
    diff_t = _flatten_windows(diff_1000)

    # Sanity floor: split the real subset into two halves of 500.
    real_half_1 = real_t[:500]
    real_half_2 = real_t[500:1000]

    shared_bandwidth = _median_heuristic_bandwidth(real_t)

    mmd2_real_vae = _mmd2_unbiased(real_t, vae_t, shared_bandwidth)
    mmd2_real_diff = _mmd2_unbiased(real_t, diff_t, shared_bandwidth)
    mmd2_floor = _mmd2_unbiased(real_half_1, real_half_2, shared_bandwidth)

    lines = [
        "=== MMD^2 evaluation (RBF kernel, unbiased estimator) ===",
        f"real_subset_size={int(real_t.shape[0])}",
        f"synthetic_subset_size={int(vae_t.shape[0])}",
        "",
        f"vae_mmd2={mmd2_real_vae:.6g}",
        f"diffusion_mmd2={mmd2_real_diff:.6g}",
        f"sanity_floor_mmd2={mmd2_floor:.6g}",
        f"shared_bandwidth={shared_bandwidth:.6g}",
        "",
    ]

    print("=== MMD^2 evaluation (RBF kernel, unbiased estimator) ===")
    print(f"real_subset_size={int(real_t.shape[0])}")
    print(f"synthetic_subset_size={int(vae_t.shape[0])}")
    print("")
    print(f"vae_mmd2={_format2(mmd2_real_vae)}")
    print(f"diffusion_mmd2={_format2(mmd2_real_diff)}")
    print(f"sanity_floor_mmd2={_format2(mmd2_floor)}")
    print(f"shared_bandwidth={_format2(shared_bandwidth)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved results: {out_path}")


if __name__ == "__main__":
    main()
