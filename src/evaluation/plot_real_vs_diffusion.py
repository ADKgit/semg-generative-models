"""Plot real vs diffusion-generated EMG waveforms (channels 1-3) (full DB1 improved).

Loads:
- Real windows: `data/processed/db1_windows_subject_split_normalized.npz` (X_test)
- Generated samples: `results/generated_diffusion_samples_full_db1_improved.npy`

Selects the first sample from each and plots channels 1-3.
Saves figure to `results/figures/real_vs_diffusion_full_db1_improved_ch1_3.png`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    gen_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved.npy"
    out_path = project_root / "results" / "figures" / "real_vs_diffusion_full_db1_improved_ch1_3.png"

    if not dataset_path.exists():
        print(f"Missing dataset file: {dataset_path}")
        print("Run: python src/data/renormalize_subject_split.py")
        return

    if not gen_path.exists():
        print(f"Missing generated samples file: {gen_path}")
        print("Run: python src/evaluation/generate_diffusion_samples.py")
        return

    data = np.load(dataset_path)
    X_real = np.asarray(data["X_test"], dtype=np.float32)
    X_gen = np.asarray(np.load(gen_path), dtype=np.float32)

    real_sample = np.asarray(X_real[0], dtype=np.float32)  # (10, 256)
    gen_sample = np.asarray(X_gen[0], dtype=np.float32)  # (10, 256)

    print(f"Real sample shape: {real_sample.shape}")
    print(f"Generated sample shape: {gen_sample.shape}")

    if real_sample.shape != (10, 256):
        raise ValueError(f"Expected real sample shape (10, 256); got {real_sample.shape}")
    if gen_sample.shape != (10, 256):
        raise ValueError(f"Expected generated sample shape (10, 256); got {gen_sample.shape}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(real_sample.shape[1])

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 6), sharex=True)
    for i, ax in enumerate(axes):
        ch = i  # channels 0,1,2 => ch1..ch3
        ax.plot(t, real_sample[ch], label="real")
        ax.plot(t, gen_sample[ch], label="generated")
        ax.set_ylabel(f"ch{ch + 1}")
        if i == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("sample")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
