"""Build a final comparison table from saved metrics text files.

Reads metrics for:
- Transformer (full DB1)
- VAE (full DB1)
- Diffusion (full DB1 improved)
- VAE reconstruction (full DB1) (optional; included if file exists)

Extracts key values:
- model name
- task type (reconstruction / generation / denoising)
- MSE
- Pearson correlation
- real mean/std
- output mean/std (reconstructed/generated)

Outputs:
- CSV: `results/metrics/final_results_summary.csv`
- Console table: printed to stdout

Assumes metrics files are simple `key=value` lines (like `avg_mse=...`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MetricsSpec:
    model: str
    task_type: str
    rel_path: Path
    optional: bool = False


def _try_parse_number(value: str) -> Any:
    v = value.strip()
    if v == "":
        return ""
    try:
        if any(ch in v for ch in (".", "e", "E")):
            return float(v)
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def parse_metrics_file(path: Path) -> dict[str, Any]:
    """Parse a key=value metrics file into a dict."""
    raw: dict[str, Any] = {}
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        if "=" not in s:
            continue
        key, value = s.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        raw[key] = _try_parse_number(value)
    return raw


def _first_present(d: dict[str, Any], keys: list[str]) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    return ""


def _format_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _print_table(rows: list[dict[str, Any]], columns: list[str]) -> None:
    if not rows:
        print("No metrics found.")
        return

    widths: dict[str, int] = {}
    for col in columns:
        max_len = len(col)
        for r in rows:
            max_len = max(max_len, len(_format_cell(r.get(col, ""))))
        widths[col] = max_len

    def fmt_row(r: dict[str, Any]) -> str:
        return " | ".join(_format_cell(r.get(c, "")).ljust(widths[c]) for c in columns)

    header = " | ".join(c.ljust(widths[c]) for c in columns)
    sep = "-+-".join("-" * widths[c] for c in columns)

    print(header)
    print(sep)
    for r in rows:
        print(fmt_row(r))


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    metrics_dir = project_root / "results" / "metrics"

    specs = [
        MetricsSpec(
            model="Transformer",
            task_type="reconstruction",
            rel_path=Path("results/metrics/transformer_eval_metrics_full_db1.txt"),
            optional=False,
        ),
        MetricsSpec(
            model="VAE",
            task_type="reconstruction",
            rel_path=Path("results/metrics/vae_eval_metrics_full_db1.txt"),
            optional=False,
        ),
        MetricsSpec(
            model="Diffusion (improved)",
            task_type="denoising",
            rel_path=Path("results/metrics/diffusion_eval_metrics_full_db1_improved.txt"),
            optional=False,
        ),
        MetricsSpec(
            model="VAE (reconstruction eval)",
            task_type="reconstruction",
            rel_path=Path("results/metrics/vae_reconstruction_eval_full_db1.txt"),
            optional=True,
        ),
    ]

    rows: list[dict[str, Any]] = []

    for spec in specs:
        path = project_root / spec.rel_path
        if not path.exists():
            if spec.optional:
                continue
            print(f"Missing required metrics file: {path}")
            continue

        metrics = parse_metrics_file(path)
        mse = _first_present(metrics, ["avg_mse", "mse"]) 
        pearson = _first_present(metrics, ["avg_pearson_corr", "avg_pearson", "pearson_corr"]) 

        real_mean = _first_present(metrics, ["real_mean"])
        real_std = _first_present(metrics, ["real_std"])

        output_mean = _first_present(
            metrics,
            [
                "reconstructed_mean",
                "generated_mean",
                "gen_mean",
                "sample_mean",
                "output_mean",
            ],
        )
        output_std = _first_present(
            metrics,
            [
                "reconstructed_std",
                "generated_std",
                "gen_std",
                "sample_std",
                "output_std",
            ],
        )

        n_eval = _first_present(metrics, ["n_eval", "n", "num_samples"]) 

        rows.append(
            {
                "model": spec.model,
                "task_type": spec.task_type,
                "n_eval": n_eval,
                "mse": mse,
                "pearson_corr": pearson,
                "real_mean": real_mean,
                "real_std": real_std,
                "output_mean": output_mean,
                "output_std": output_std,
                "metrics_file": str(path.relative_to(project_root)),
            }
        )

    # Deterministic output ordering
    rows.sort(key=lambda r: str(r.get("model", "")))

    out_csv = metrics_dir / "final_results_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "model",
        "task_type",
        "n_eval",
        "mse",
        "pearson_corr",
        "real_mean",
        "real_std",
        "output_mean",
        "output_std",
        "metrics_file",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})

    print("\n=== Final results summary ===")
    _print_table(rows, columns=[
        "model",
        "task_type",
        "n_eval",
        "mse",
        "pearson_corr",
        "real_mean",
        "real_std",
        "output_mean",
        "output_std",
    ])
    print(f"\nSaved CSV: {out_csv}")


if __name__ == "__main__":
    main()
