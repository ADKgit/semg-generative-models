"""Qualitative per-gesture comparison (real vs unconditional generated samples).

This script creates simple qualitative figures for gestures 1, 2, and 3.

Context / important note:
- Real windows are taken from X_test conditioned on y_test == gesture label.
- Generated samples (VAE + diffusion) are unconditional and have NO labels.
  They are plotted as-is and are NOT gesture-matched.

Data shapes (project convention):
- Windows: (N, 10, 256) == (samples, channels, time)

Outputs:
- results/figures/qualitative_gesture_{label}.png

Requirements:
- Do not import or load model classes.
- Only load arrays from disk and plot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _ensure_nct(x: np.ndarray) -> np.ndarray:
    """Ensure array has shape (N, 10, 256)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array (N,C,T); got {x.shape}")
    if x.shape[1:] == (10, 256):
        return x
    # Common accidental transpose: (N, 256, 10)
    if x.shape[1:] == (256, 10):
        return np.transpose(x, (0, 2, 1))
    raise ValueError(f"Expected (N,10,256) (or (N,256,10)); got {x.shape}")


def _pick_real_indices_for_gesture(y_test: np.ndarray, gesture_label: int, n: int, seed: int) -> np.ndarray:
    """Pick n indices from y_test where y_test == gesture_label."""
    y = np.asarray(y_test).astype(np.int64, copy=False)
    idx = np.where(y == int(gesture_label))[0]
    if idx.size < n:
        raise ValueError(f"Not enough real samples for gesture {gesture_label}: found {idx.size}, need {n}")
    rng = np.random.default_rng(int(seed) + int(gesture_label))
    return rng.choice(idx, size=int(n), replace=False)


def _pick_fixed_generated_indices(n_total: int, n: int) -> np.ndarray:
    """Pick a simple fixed set of indices for generated samples (same across gestures)."""
    if n_total < n:
        raise ValueError(f"Not enough generated samples: total={n_total}, need {n}")
    return np.arange(int(n), dtype=np.int64)


def _plot_gesture_figure(
    *,
    gesture_label: int,
    real: np.ndarray,
    vae_samples: np.ndarray,
    diff_samples: np.ndarray,
    channels: list[int],
    out_path: Path,
) -> None:
    """Plot 3 channels x 3 samples grid, overlaying Real/VAE/Diffusion for each subplot."""
    import matplotlib.pyplot as plt

    # Layout: rows=channels, cols=samples (3x3)
    n_rows = len(channels)
    n_cols = int(real.shape[0])

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 2.8 * n_rows), sharex=True, sharey=False)

    # Make axes always 2D for consistent indexing.
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = np.array([axes])
    elif n_cols == 1:
        axes = np.array([[ax] for ax in axes])

    t = np.arange(real.shape[-1])

    for r, ch in enumerate(channels):
        for c in range(n_cols):
            ax = axes[r, c]

            ax.plot(t, real[c, ch], label="Real", linewidth=1.5)
            ax.plot(t, vae_samples[c, ch], label="VAE (unconditional)", linewidth=1.2)
            ax.plot(t, diff_samples[c, ch], label="Diffusion (unconditional)", linewidth=1.2)

            # Title each subplot clearly (Real / VAE / Diffusion) via legend + sample tag.
            ax.set_title(f"Sample {c + 1} (Real / VAE / Diffusion)")

            if c == 0:
                ax.set_ylabel(f"Channel {ch}")
            if r == n_rows - 1:
                ax.set_xlabel("Sample index (0..255)")

            ax.grid(True, linestyle=":", linewidth=0.6)

            # Keep legend only once to reduce clutter.
            if r == 0 and c == 0:
                ax.legend(loc="best", fontsize=9)

    fig.suptitle(
        f"Gesture {gesture_label}: Real test windows vs unconditional generated samples\n"
        "(Generated samples are NOT gesture-matched; shown by fixed indices)",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    vae_path = project_root / "results" / "generated_vae_samples_full_db1_1000.npy"
    diffusion_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset_path}")
    if not vae_path.exists():
        raise FileNotFoundError(f"Missing VAE samples: {vae_path}")
    if not diffusion_path.exists():
        raise FileNotFoundError(f"Missing diffusion samples: {diffusion_path}")

    data = np.load(dataset_path)
    X_test = _ensure_nct(data["X_test"])
    y_test = np.asarray(data["y_test"]).astype(np.int64)

    vae_all = _ensure_nct(np.load(vae_path))
    diff_all = _ensure_nct(np.load(diffusion_path))

    # Gestures and plotting settings
    gesture_labels = [1, 2, 3]
    channels_to_plot = [0, 4, 9]

    n_real = 3
    n_gen = 3
    seed = 123

    # Pick the SAME generated samples for all gesture figures (unconditional, by index only).
    vae_gen_idx = _pick_fixed_generated_indices(int(vae_all.shape[0]), n_gen)
    diff_gen_idx = _pick_fixed_generated_indices(int(diff_all.shape[0]), n_gen)

    vae_fixed = vae_all[vae_gen_idx]
    diff_fixed = diff_all[diff_gen_idx]

    for lab in gesture_labels:
        real_idx = _pick_real_indices_for_gesture(y_test, gesture_label=int(lab), n=n_real, seed=seed)
        real_sel = X_test[real_idx]

        out_path = project_root / "results" / "figures" / f"qualitative_gesture_{int(lab)}.png"
        _plot_gesture_figure(
            gesture_label=int(lab),
            real=real_sel,
            vae_samples=vae_fixed,
            diff_samples=diff_fixed,
            channels=channels_to_plot,
            out_path=out_path,
        )

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
