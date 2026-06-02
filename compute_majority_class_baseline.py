"""Compute majority-class baseline metrics on test split.

Loads the test split from the subject-wise normalized dataset and computes:
1. Proportion of test windows in majority class (accuracy baseline)
2. Balanced accuracy of majority-class predictor (1/num_classes_in_test)
3. Per-class window counts
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

# Load test split from the same dataset used by gesture_classification_experiment.py
project_root = Path(__file__).resolve().parent
dataset_path = project_root / "data" / "processed" / "db1_windows_subject_split_normalized.npz"

if not dataset_path.exists():
    print(f"Dataset not found at {dataset_path}")
    exit(1)

data = np.load(dataset_path)
y_test = data["y_test"]

print("=" * 70)
print("MAJORITY-CLASS BASELINE (Test Split)")
print("=" * 70)

# Count windows per class
unique_classes, class_counts = np.unique(y_test, return_counts=True)
num_classes_in_test = len(unique_classes)
total_test_samples = len(y_test)

print(f"\nTotal test windows: {total_test_samples}")
print(f"Number of classes in test set: {num_classes_in_test}")
print("\nWindows per class:")
for cls, count in zip(unique_classes, class_counts):
    print(f"  Class {int(cls):2d}: {int(count):5d} windows")

# Compute majority class
majority_class = unique_classes[np.argmax(class_counts)]
majority_count = class_counts.max()

# Proportion of test windows in majority class (accuracy baseline)
majority_proportion = majority_count / total_test_samples

# Balanced accuracy of majority-class predictor
# (mean per-class recall for a predictor that always predicts majority class)
# Only gets the majority class correct (100%), all others get 0%
balanced_acc_majority = 1.0 / num_classes_in_test

print("\n" + "=" * 70)
print("BASELINE METRICS")
print("=" * 70)
print(f"Majority class: {int(majority_class)}")
print(f"Majority class count: {int(majority_count)}")
print(f"\nMajority-class proportion (accuracy baseline): {majority_proportion:.6f}")
print(f"Balanced accuracy (majority predictor):        {balanced_acc_majority:.6f} (= 1/{num_classes_in_test})")
print("=" * 70)
