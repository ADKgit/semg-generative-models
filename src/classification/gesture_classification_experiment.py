"""Downstream gesture classification experiment (real vs real+synthetic).

Goal
- Test whether synthetic EMG windows help a simple gesture classifier.

Data
- Loads subject-wise split dataset:
  `data/processed/db1_windows_subject_split_normalized.npz`
  Expected keys: X_train, y_train, X_val, y_val, X_test, y_test
  Shapes: X_* (N, 10, 256)

Two training settings
1) Real-only: train on (X_train, y_train), validate on (X_val, y_val), test on X_test
2) Real + synthetic: pseudo-label synthetic windows using the real-only model, then
   train a fresh classifier on (X_train + X_synth, y_train + y_synth) and test on X_test

Metrics
- Accuracy
- Balanced accuracy (mean per-class recall)

Outputs
- Writes a short report to `results/metrics/gesture_classification_experiment.txt`

Notes
- Synthetic windows are usually unconditional (no labels). This script uses pseudo-labels
  from the baseline classifier. Mention this clearly in your report.
"""

from __future__ import annotations

import argparse
import sys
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
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected (N,C,T) array; got {x.shape}")
    if x.shape[1:] == (10, 256):
        return x
    if x.shape[1:] == (256, 10):
        return np.transpose(x, (0, 2, 1))
    raise ValueError(f"Expected (N,10,256) (or (N,256,10)); got {x.shape}")


def remap_labels(*ys: np.ndarray) -> tuple[list[np.ndarray], dict[int, int]]:
    """Remap integer labels to contiguous [0..K-1]."""
    all_y = np.concatenate([np.asarray(y).ravel() for y in ys])
    uniq = np.unique(all_y)
    mapping = {int(v): int(i) for i, v in enumerate(uniq.tolist())}
    out = [np.vectorize(lambda v: mapping[int(v)], otypes=[np.int64])(np.asarray(y)) for y in ys]
    return out, mapping


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Mean per-class recall."""
    y_true = np.asarray(y_true).astype(np.int64, copy=False)
    y_pred = np.asarray(y_pred).astype(np.int64, copy=False)

    recalls: list[float] = []
    for c in range(num_classes):
        mask = y_true == c
        denom = int(mask.sum())
        if denom == 0:
            continue
        recalls.append(float((y_pred[mask] == c).sum()) / denom)

    if not recalls:
        return float("nan")
    return float(np.mean(recalls))


class SmallCNNClassifier(nn.Module):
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
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class EvalResult:
    accuracy: float
    balanced_accuracy: float


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> EvalResult:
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
    return EvalResult(accuracy=acc, balanced_accuracy=bal)


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[nn.Module, EvalResult]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SmallCNNClassifier(num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.int64)))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.int64)))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_state: dict[str, torch.Tensor] | None = None
    best_val = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        val_res = evaluate(model, val_loader, device=device, num_classes=num_classes)
        score = float(val_res.balanced_accuracy)

        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val = evaluate(model, val_loader, device=device, num_classes=num_classes)
    return model, final_val


@torch.no_grad()
def pseudo_label(model: nn.Module, X: np.ndarray, batch_size: int, seed: int) -> np.ndarray:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    ds = TensorDataset(torch.from_numpy(X), torch.zeros((X.shape[0],), dtype=torch.int64))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds: list[np.ndarray] = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        preds.append(pred)

    return np.concatenate(preds).astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gesture classification: real vs real+synthetic")
    parser.add_argument(
        "--synthetic",
        type=str,
        default="",
        help="Path to synthetic samples .npy (relative to repo root unless absolute). If missing, runs real-only.",
    )
    parser.add_argument("--n-synth", type=int, default=1000, help="How many synthetic samples to use (max)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"
    out_path = project_root / "results" / "metrics" / "gesture_classification_experiment_v2.txt"

    if not dataset_path.exists():
        print(f"Missing dataset: {dataset_path}")
        return

    data = np.load(dataset_path)
    X_train = ensure_nct(data["X_train"])
    y_train = np.asarray(data["y_train"]).astype(np.int64)
    X_val = ensure_nct(data["X_val"])
    y_val = np.asarray(data["y_val"]).astype(np.int64)
    X_test = ensure_nct(data["X_test"])
    y_test = np.asarray(data["y_test"]).astype(np.int64)

    (y_train_m, y_val_m, y_test_m), mapping = remap_labels(y_train, y_val, y_test)
    num_classes = int(max(y_train_m.max(), y_val_m.max(), y_test_m.max()) + 1)

    # Real-only training
    model_real, val_real = train_classifier(
        X_train,
        y_train_m,
        X_val,
        y_val_m,
        num_classes,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        seed=int(args.seed),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_m.astype(np.int64))),
        batch_size=int(args.batch_size),
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test_m.astype(np.int64))),
        batch_size=int(args.batch_size),
        shuffle=False,
    )
    train_real = evaluate(model_real.to(device), train_loader, device=device, num_classes=num_classes)
    test_real = evaluate(model_real.to(device), test_loader, device=device, num_classes=num_classes)

    # Synthetic augmentation (optional)
    synth_used = False
    synth_path = None
    test_aug: EvalResult | None = None
    val_aug: EvalResult | None = None
    train_aug: EvalResult | None = None

    if args.synthetic:
        synth_path = Path(args.synthetic)
        if not synth_path.is_absolute():
            synth_path = project_root / synth_path

    if synth_path is None:
        # Default candidates (first that exists)
        candidates = [
            project_root / "results" / "generated_vae_samples_full_db1_1000.npy",
            project_root / "results" / "generated_vae_samples_full_db1.npy",
            project_root / "results" / "generated_diffusion_samples_full_db1_improved.npy",
            project_root / "results" / "generated_transformer_samples_full_db1.npy",
        ]
        synth_path = next((p for p in candidates if p.exists()), None)

    if synth_path is not None and synth_path.exists():
        X_synth_all = ensure_nct(np.load(synth_path))
        n_synth = int(min(max(int(args.n_synth), 0), X_synth_all.shape[0]))
        if n_synth > 0:
            rng = np.random.default_rng(int(args.seed))
            idx = rng.choice(int(X_synth_all.shape[0]), size=n_synth, replace=False)
            X_synth = X_synth_all[idx]

            # Pseudo-label using the baseline real-only classifier
            y_synth = pseudo_label(model_real.to(device), X_synth, batch_size=int(args.batch_size), seed=int(args.seed) + 999)

            X_aug = np.concatenate([X_train, X_synth], axis=0)
            y_aug = np.concatenate([y_train_m, y_synth], axis=0)

            model_aug, val_aug = train_classifier(
                X_aug,
                y_aug,
                X_val,
                y_val_m,
                num_classes,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                lr=float(args.lr),
                seed=int(args.seed) + 1,
            )
            train_aug_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_aug), torch.from_numpy(y_aug.astype(np.int64))),
                batch_size=int(args.batch_size),
                shuffle=False,
            )
            train_aug = evaluate(model_aug.to(device), train_aug_loader, device=device, num_classes=num_classes)
            test_aug = evaluate(model_aug.to(device), test_loader, device=device, num_classes=num_classes)
            synth_used = True

    # Write report
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("=== Gesture classification downstream experiment ===")
    lines.append(f"dataset={dataset_path}")
    lines.append(f"num_classes={num_classes}")
    lines.append(f"train_size={int(X_train.shape[0])}, val_size={int(X_val.shape[0])}, test_size={int(X_test.shape[0])}")
    lines.append(f"epochs={int(args.epochs)}, batch_size={int(args.batch_size)}, lr={float(args.lr):.6f}, seed={int(args.seed)}")
    lines.append("")

    lines.append("--- Setting A: train on REAL only ---")
    lines.append(f"train_accuracy={train_real.accuracy:.6f}")
    lines.append(f"train_balanced_accuracy={train_real.balanced_accuracy:.6f}")
    lines.append(f"val_accuracy={val_real.accuracy:.6f}")
    lines.append(f"val_balanced_accuracy={val_real.balanced_accuracy:.6f}")
    lines.append(f"test_accuracy={test_real.accuracy:.6f}")
    lines.append(f"test_balanced_accuracy={test_real.balanced_accuracy:.6f}")
    lines.append("")

    lines.append("--- Setting B: train on REAL + SYNTHETIC ---")
    if synth_used and test_aug is not None and val_aug is not None and train_aug is not None and synth_path is not None:
        lines.append(f"synthetic_file={synth_path}")
        lines.append("synthetic_labels=pseudo_labels_from_setting_A_model")
        lines.append(f"n_synth_used={n_synth}")
        lines.append(f"train_accuracy={train_aug.accuracy:.6f}")
        lines.append(f"train_balanced_accuracy={train_aug.balanced_accuracy:.6f}")
        lines.append(f"val_accuracy={val_aug.accuracy:.6f}")
        lines.append(f"val_balanced_accuracy={val_aug.balanced_accuracy:.6f}")
        lines.append(f"test_accuracy={test_aug.accuracy:.6f}")
        lines.append(f"test_balanced_accuracy={test_aug.balanced_accuracy:.6f}")
    else:
        lines.append("status=skipped (no synthetic file found or n_synth_used=0)")
        lines.append("To include synthetic data, pass --synthetic path/to/generated.npy")
    lines.append("")

    lines.append("Notes (for fairness / report writing):")
    lines.append("- Setting B uses pseudo-labels for synthetic windows (synthetic samples are typically unlabeled).")
    lines.append("- This can inflate or reduce gains depending on pseudo-label quality; report this clearly.")
    lines.append("- Test set is always REAL X_test (subject-wise split), so both settings are evaluated fairly on the same test data.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
