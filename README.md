# Muscle Activity Data Generation

**Final-year project, BSc Computer Science, University of Sussex**

- Student: Adarsh Krishnan
- Supervisor: Dr Temitayo Olugbade
- Year: 2025–2026

This repository contains the source code, recorded result files, and figures for
the project "Muscle Activity Data Generation". The project compares a convolutional
variational autoencoder (VAE), a Transformer autoencoder, and a diffusion-based
denoising model on synthetic multichannel EMG generation using the NinaPro DB1
dataset.

## Repository structure

- `src/data/` — NinaPro DB1 loading, segmentation, windowing, splitting, normalisation
- `src/models/` — VAE, Transformer autoencoder, diffusion U-Net
- `src/train/` — training scripts for all three models
- `src/evaluation/` — paired evaluation, unconditional generation, distribution metrics, PSD comparison, diversity analysis, classifier probe, MMD², qualitative plotting
- `src/classification/` — downstream gesture-classification probe and augmentation experiment
- `src/utils/` — shared helpers
- `results/metrics/` — recorded text outputs from evaluation runs (the source files cited in Appendix B of the report)
- `results/figures/` — figures referenced in Chapter 10 of the report
- `evaluation_outputs/` — MMD² results
- `compute_majority_class_baseline.py` — standalone script for the majority-class baseline numbers cited in Section 11.5

## Environment

- Python 3.12.6
- PyTorch 2.11.0 (CPU build)
- NumPy, SciPy, pandas, matplotlib, scikit-learn, tqdm

Install dependencies with `pip install -r requirements.txt`. See `VENV_SETUP.md`
for full virtual-environment setup. As noted in Section 7.3 of the report,
dependency versions were not pinned in a lockfile.

## Data

The NinaPro DB1 dataset is not included in this submission. Download it from
https://ninapro.hevs.ch/ (Atzori et al., 2014) and place the `.mat` files under
`data/raw/`, organised as `data/raw/sN/SN_A1_E{1,2,3}.mat` for subjects
N = 1 to 27.

## Run order

Run the pipeline end-to-end in this order. Each stage writes its output to disk
and is consumed by the next.

1. Preprocessing: `python src/data/build_db1_dataset.py`
2. Subject-wise split: `python src/data/split_db1_by_subject.py`
3. Normalisation: `python src/data/renormalize_subject_split.py`
4. Train models:
   - `python src/train/train_vae.py`
   - `python src/train/train_transformer.py`
   - `python src/train/train_diffusion.py`
5. Generate samples:
   - `python src/evaluation/generate_vae_samples.py`
   - `python src/evaluation/generate_transformer_samples.py`
   - `python src/evaluation/generate_diffusion_samples.py`
6. Paired evaluation:
   - `python src/evaluation/evaluate_vae_reconstruction_full_db1.py`
   - `python src/evaluation/evaluate_transformer_samples.py`
   - `python src/evaluation/evaluate_diffusion_samples.py`
7. Unconditional and distribution-level evaluation:
   - `python src/evaluation/evaluate_generation_distribution.py`
   - `python src/evaluation/evaluate_diffusion_generation_distribution.py`
   - `python src/evaluation/evaluate_psd_comparison.py`
   - `python src/evaluation/evaluate_synthetic_diversity.py`
   - `python src/evaluation/evaluate_mmd.py`
8. Downstream classifier probe and augmentation:
   - `python src/classification/gesture_classification_experiment.py`
   - `python src/evaluation/evaluate_classifier_real_vs_synthetic.py`
9. Qualitative plotting:
   - `python src/evaluation/evaluate_per_gesture_qualitative.py`
   - `python src/evaluation/plot_real_vs_generated.py`
   - `python src/evaluation/plot_real_vs_transformer.py`
   - `python src/evaluation/plot_real_vs_diffusion.py`

## Mapping scripts to report outputs

| Report reference | Script(s) | Output(s) |
|---|---|---|
| Table B.1 (paired metrics) | `evaluate_vae_reconstruction_full_db1.py`, `evaluate_transformer_samples.py`, `evaluate_diffusion_samples.py` | `results/metrics/{vae,transformer,diffusion}_eval_metrics_full_db1*.txt` |
| Table B.2 (distribution metrics, MMD²) | `evaluate_generation_distribution.py`, `evaluate_diffusion_generation_distribution.py`, `evaluate_mmd.py` | `results/metrics/generation_distribution_*.txt`, `evaluation_outputs/mmd_results.txt` |
| Table B.3 (PSD comparison) | `evaluate_psd_comparison.py` | `results/metrics/psd_comparison_*.txt`, `results/figures/psd_comparison_*.png` |
| Table B.4 (diversity) | `evaluate_synthetic_diversity.py` | `results/metrics/synthetic_diversity_eval.txt` |
| Table B.5 (classifier probe) | `evaluate_classifier_real_vs_synthetic.py` | `results/metrics/classifier_real_vs_synthetic.txt`, `results/figures/classifier_real_vs_synthetic.png` |
| Table B.6 (augmentation) | `gesture_classification_experiment.py` | `results/metrics/gesture_classification_experiment_v2.txt` |
| Table B.7 (β-VAE sensitivity) | `train_vae.py`, `evaluate_vae_reconstruction_full_db1.py`, `evaluate_generation_distribution.py` | `results/metrics/vae_eval_metrics_beta_*.txt` |
| Section 11.5 baseline | `compute_majority_class_baseline.py` | stdout |
| Figure 7.1 | included as static asset | `notebooks/EMG Generation and Evaluation Pipeline.png` |
| Figure 10.1 | `evaluate_psd_comparison.py` | `results/figures/psd_comparison_generated_diffusion_samples_full_db1_improved_1000_fs100.png` |
| Figure 10.2 | `evaluate_per_gesture_qualitative.py` | `results/figures/qualitative_gesture_2.png` |
| Figure 10.3 | `evaluate_classifier_real_vs_synthetic.py` | `results/figures/classifier_real_vs_synthetic.png` |

## Testing

Defensive checks (input shape validation, required-field validation, numerical
stability guards, runtime consistency guards) are embedded throughout the
pipeline and are referenced by file path and line range in Chapter 8 of the
report. No formal pytest suite is included.

## Acknowledgements

This project uses the following third-party libraries: PyTorch, NumPy, SciPy,
pandas, matplotlib, scikit-learn, and tqdm. These are not authored by me.

The NinaPro DB1 dataset is the work of Atzori et al. (2014) and is used here
under its public-research terms.# semg-generative-models

