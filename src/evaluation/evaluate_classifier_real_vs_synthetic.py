"""Train a simple gesture classifier on real data, then probe it on synthetic samples.

Goal
- Train a small PyTorch classifier on REAL (X_train/y_train) only.
- Evaluate it on REAL X_test (accuracy + balanced accuracy).
- Run the trained classifier on UNCONDITIONAL synthetic samples (VAE + diffusion)
  and summarize its predictions.

Important
- Synthetic samples are unconditional and have NO true gesture labels.
- This script does NOT report synthetic "accuracy".
  It reports predicted class distributions and confidence statistics only.

Data
- Real dataset: data/processed/db1_windows_subject_split_normalized.npz
  keys: X_train, y_train, X_test, y_test
  window shape: (N, 10, 256)
- Synthetic arrays:
  - results/generated_vae_samples_full_db1_1000.npy
  - results/generated_diffusion_samples_full_db1_improved_1000.npy

Outputs
- results/metrics/classifier_real_vs_synthetic.txt
- results/figures/classifier_real_vs_synthetic.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_nct(x: np.ndarray) -> np.ndarray:
    """Ensure array has shape (N, 10, 256)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array (N,C,T); got {x.shape}")
    if x.shape[1:] == (10, 256):
        return x
    if x.shape[1:] == (256, 10):
        return np.transpose(x, (0, 2, 1))
    raise ValueError(f"Expected (N,10,256) (or (N,256,10)); got {x.shape}")


def remap_labels(y_train: np.ndarray, y_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, int]]:
    """Remap original integer labels to contiguous [0..K-1] for classifier training.

    Returns:
      y_train_m, y_test_m, fwd_map(original->contig), inv_map(contig->original)
    """
    y_all = np.concatenate([np.asarray(y_train).ravel(), np.asarray(y_test).ravel()]).astype(np.int64, copy=False)
    uniq = np.unique(y_all)

    fwd = {int(v): int(i) for i, v in enumerate(uniq.tolist())}
    inv = {int(i): int(v) for i, v in enumerate(uniq.tolist())}

    y_train_m = np.vectorize(lambda v: fwd[int(v)], otypes=[np.int64])(np.asarray(y_train))
    y_test_m = np.vectorize(lambda v: fwd[int(v)], otypes=[np.int64])(np.asarray(y_test))

    return y_train_m.astype(np.int64), y_test_m.astype(np.int64), fwd, inv


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Balanced accuracy = mean per-class recall."""
    y_true = np.asarray(y_true).astype(np.int64, copy=False)
    y_pred = np.asarray(y_pred).astype(np.int64, copy=False)

    recalls: list[float] = []
    for c in range(int(num_classes)):
        mask = y_true == c
        denom = int(mask.sum())
        if denom == 0:
            continue
        recalls.append(float((y_pred[mask] == c).sum()) / denom)

    return float(np.mean(recalls)) if recalls else float("nan")


class SmallCNN(nn.Module):
    """Small 1D CNN for windows shaped (B, 10, 256)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(10, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(128, int(num_classes)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class RealEval:
    accuracy: float
    balanced_accuracy: float


@torch.no_grad()
def eval_on_real(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> RealEval:
    model.eval()
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []

    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        ys.append(yb.numpy())
        ps.append(pred)

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)

    acc = float((y_true == y_pred).mean())
    bal = balanced_accuracy(y_true, y_pred, num_classes=num_classes)
    return RealEval(accuracy=acc, balanced_accuracy=bal)


@torch.no_grad()
def predict_on_unlabeled(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Run classifier on unlabeled samples.

    Returns:
      pred: (N,) int64 predicted class indices (contiguous labels)
      conf: (N,) float32 confidence = max softmax probability
    """
    model.eval()

    ds = TensorDataset(torch.from_numpy(x), torch.zeros((x.shape[0],), dtype=torch.int64))
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False)

    preds: list[np.ndarray] = []
    confs: list[np.ndarray] = []

    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
        preds.append(pred.cpu().numpy())
        confs.append(conf.cpu().numpy())

    return np.concatenate(preds).astype(np.int64), np.concatenate(confs).astype(np.float32)


def summarize_synthetic_predictions(
    *,
    name: str,
    pred: np.ndarray,
    conf: np.ndarray,
    inv_map: dict[int, int],
    num_classes: int,
    top_k: int = 5,
) -> tuple[list[str], np.ndarray]:
    """Create a text summary and return (lines, class_proportions)."""
    pred = np.asarray(pred).astype(np.int64, copy=False)
    conf = np.asarray(conf).astype(np.float64, copy=False)

    counts = np.bincount(pred, minlength=int(num_classes)).astype(np.int64)
    total = int(pred.shape[0])
    props = counts / max(total, 1)

    avg_conf = float(conf.mean()) if total > 0 else float("nan")

    # Top predicted classes by count.
    top_idx = np.argsort(-counts)[: int(min(top_k, num_classes))]

    top_lines: list[str] = []
    for i in top_idx.tolist():
        orig = inv_map.get(int(i), int(i))
        top_lines.append(
            f"  - class={orig} (contig={i}): count={int(counts[i])}, proportion={float(props[i]):.6f}"
        )

    # Mean confidence among samples predicted as the most common class.
    top_class = int(top_idx[0]) if top_idx.size > 0 else -1
    if top_class >= 0:
        mask = pred == top_class
        top_class_mean_conf = float(conf[mask].mean()) if int(mask.sum()) > 0 else float("nan")
        top_class_orig = inv_map.get(top_class, top_class)
    else:
        top_class_mean_conf = float("nan")
        top_class_orig = -1

    lines: list[str] = []
    lines.append(f"--- {name} synthetic (UNLABELED; unconditional) ---")
    lines.append(f"n_samples={total}")
    lines.append("Predicted class distribution (by count/proportion):")
    lines.extend(top_lines)
    lines.append(f"average_prediction_confidence={avg_conf:.6f}")
    lines.append(f"top_predicted_class={top_class_orig} (contig={top_class})")
    lines.append(f"mean_confidence_for_top_predicted_class={top_class_mean_conf:.6f}")
    lines.append("")

    return lines, props.astype(np.float64)


def main() -> None:
    # Fixed settings (keep simple)
    seed = 42
    epochs = 25  # requirement: 20 to 30
    batch_size = 64  # requirement: 64
    lr = 1e-3

    set_seed(seed)

    project_root = Path(__file__).resolve().parents[2]

    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    vae_path = project_root / "results" / "generated_vae_samples_full_db1_1000.npy"
    diff_path = project_root / "results" / "generated_diffusion_samples_full_db1_improved_1000.npy"

    out_txt = project_root / "results" / "metrics" / "classifier_real_vs_synthetic.txt"
    out_fig = project_root / "results" / "figures" / "classifier_real_vs_synthetic.png"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset_path}")
    if not vae_path.exists():
        raise FileNotFoundError(f"Missing VAE samples: {vae_path}")
    if not diff_path.exists():
        raise FileNotFoundError(f"Missing diffusion samples: {diff_path}")

    data = np.load(dataset_path)
    X_train = ensure_nct(data["X_train"])
    y_train = np.asarray(data["y_train"]).astype(np.int64)
    X_test = ensure_nct(data["X_test"])
    y_test = np.asarray(data["y_test"]).astype(np.int64)

    y_train_m, y_test_m, _fwd, inv = remap_labels(y_train, y_test)
    num_classes = int(max(y_train_m.max(initial=0), y_test_m.max(initial=0)) + 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Train classifier on REAL only
    model = SmallCNN(num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_m))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            loss_sum += float(loss.detach().cpu().item())
            n_batches += 1

        if epoch in (1, epochs) or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{epochs} | train_loss={loss_sum / max(n_batches, 1):.6f}")

    # Evaluate on REAL test
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test_m))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    real_eval = eval_on_real(model, test_loader, device=device, num_classes=num_classes)

    # Probe on synthetic (unlabeled)
    X_vae = ensure_nct(np.load(vae_path))
    X_diff = ensure_nct(np.load(diff_path))

    pred_vae, conf_vae = predict_on_unlabeled(model, X_vae, device=device, batch_size=batch_size)
    pred_diff, conf_diff = predict_on_unlabeled(model, X_diff, device=device, batch_size=batch_size)

    lines: list[str] = []
    lines.append("=== Classifier: real test vs synthetic probe ===")
    lines.append(f"dataset={dataset_path}")
    lines.append(f"vae_samples={vae_path}")
    lines.append(f"diffusion_samples={diff_path}")
    lines.append("")
    lines.append("Important:")
    lines.append("- Synthetic samples are unconditional and UNLABELED.")
    lines.append("- No synthetic accuracy is reported.")
    lines.append("")

    lines.append("--- Training setup ---")
    lines.append(f"epochs={epochs}")
    lines.append(f"batch_size={batch_size}")
    lines.append(f"optimizer=Adam(lr={lr})")
    lines.append(f"seed={seed}")
    lines.append(f"device={device}")
    lines.append("")

    lines.append("--- Real test performance (labeled) ---")
    lines.append(f"num_classes={num_classes}")
    lines.append(f"test_accuracy={real_eval.accuracy:.6f}")
    lines.append(f"test_balanced_accuracy={real_eval.balanced_accuracy:.6f}")
    lines.append("")

    vae_lines, vae_props = summarize_synthetic_predictions(
        name="VAE",
        pred=pred_vae,
        conf=conf_vae,
        inv_map=inv,
        num_classes=num_classes,
    )
    diff_lines, diff_props = summarize_synthetic_predictions(
        name="Diffusion",
        pred=pred_diff,
        conf=conf_diff,
        inv_map=inv,
        num_classes=num_classes,
    )
    lines.extend(vae_lines)
    lines.extend(diff_lines)

    # Save text
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # Save figure: (1) real test acc; (2) VAE predicted distribution; (3) diffusion predicted distribution
    import matplotlib.pyplot as plt

    # Use original label IDs on x-axis when possible.
    orig_labels = [inv.get(i, i) for i in range(num_classes)]
    x = np.arange(num_classes)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].bar(["Accuracy", "Balanced"], [real_eval.accuracy, real_eval.balanced_accuracy], color=["#4C78A8", "#F58518"])
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("Real test performance")
    axes[0].set_ylabel("Score")
    axes[0].grid(True, axis="y", linestyle=":", linewidth=0.6)

    axes[1].bar(x, vae_props, color="#54A24B")
    axes[1].set_title("VAE synthetic: predicted class distribution")
    axes[1].set_xlabel("Gesture class (original label)")
    axes[1].set_ylabel("Proportion")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(v) for v in orig_labels], rotation=90, fontsize=8)
    axes[1].grid(True, axis="y", linestyle=":", linewidth=0.6)

    axes[2].bar(x, diff_props, color="#E45756")
    axes[2].set_title("Diffusion synthetic: predicted class distribution")
    axes[2].set_xlabel("Gesture class (original label)")
    axes[2].set_ylabel("Proportion")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(v) for v in orig_labels], rotation=90, fontsize=8)
    axes[2].grid(True, axis="y", linestyle=":", linewidth=0.6)

    fig.suptitle(
        "Classifier trained on REAL data; evaluated on REAL test and probed on UNLABELED synthetic samples\n"
        "(Synthetic distributions reflect classifier behavior, not accuracy)",
        y=1.02,
    )
    fig.tight_layout()

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved metrics: {out_txt}")
    print(f"Saved figure:  {out_fig}")


if __name__ == "__main__":
    main()
