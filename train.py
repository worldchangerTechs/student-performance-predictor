import json
import pickle
from pathlib import Path

import numpy as np

from pass_fail_data import FEATURE_COLUMNS, load_pass_fail_records


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "docs" / "integrated_dataset.csv"
MODEL_PATH = BASE_DIR / "pass_fail_model.pkl"
METRICS_PATH = BASE_DIR / "pass_fail_metrics.json"

records = load_pass_fail_records(DATA_PATH)
X = records[FEATURE_COLUMNS].to_numpy(dtype=float)
y = records["PassTarget"].to_numpy(dtype=int)
groups = records["StudentID"].astype("string").to_numpy()

if not np.isfinite(X).all():
    raise ValueError("Training features contain missing or non-numeric values.")
if set(np.unique(y)) != {0, 1}:
    raise ValueError("Training data must include both Pass and Fail outcomes.")

rng = np.random.default_rng(42)
unique_groups = rng.permutation(np.unique(groups))
test_group_count = max(1, int(round(len(unique_groups) * 0.2)))
test_groups = set(unique_groups[:test_group_count])
test_mask = np.isin(groups, list(test_groups))

X_train, X_test = X[~test_mask], X[test_mask]
y_train, y_test = y[~test_mask], y[test_mask]

means = X_train.mean(axis=0)
stds = X_train.std(axis=0)
stds = np.where(stds > 1e-12, stds, 1.0)
X_train_scaled = (X_train - means) / stds
X_test_scaled = (X_test - means) / stds

epochs = 3000
progress_interval = 500
coefficients = np.zeros(X_train.shape[1])
bias = 0.0
print(f"Data source: {DATA_PATH} (local file; offline training)")
print(
    f"Training on {len(y_train)} rows from {len(np.unique(groups[~test_mask]))} students "
    f"for {epochs} epochs; validating on {len(y_test)} rows."
)
for epoch in range(epochs):
    logits = np.clip(X_train_scaled @ coefficients + bias, -35, 35)
    probabilities = 1 / (1 + np.exp(-logits))
    errors = probabilities - y_train
    coefficients -= 0.1 * (X_train_scaled.T @ errors) / len(y_train)
    bias -= 0.1 * float(np.mean(errors))
    if (epoch + 1) % progress_interval == 0 or epoch + 1 == epochs:
        current_logits = np.clip(X_train_scaled @ coefficients + bias, -35, 35)
        current_probabilities = np.clip(
            1 / (1 + np.exp(-current_logits)),
            1e-12,
            1 - 1e-12,
        )
        training_loss = float(
            -np.mean(
                y_train * np.log(current_probabilities)
                + (1 - y_train) * np.log(1 - current_probabilities)
            )
        )
        print(f"Epoch {epoch + 1}/{epochs} - training loss: {training_loss:.6f}")

test_logits = np.clip(X_test_scaled @ coefficients + bias, -35, 35)
pass_probabilities = 1 / (1 + np.exp(-test_logits))
y_pred = (pass_probabilities >= 0.5).astype(int)

true_fail = y_test == 0
true_pass = y_test == 1
pred_fail = y_pred == 0
pred_pass = y_pred == 1
fail_recall = float(np.mean(pred_fail[true_fail])) if np.any(true_fail) else 0.0
pass_recall = float(np.mean(pred_pass[true_pass])) if np.any(true_pass) else 0.0
fail_precision = (
    float(np.sum(true_fail & pred_fail) / np.sum(pred_fail))
    if np.any(pred_fail)
    else 0.0
)
pass_precision = (
    float(np.sum(true_pass & pred_pass) / np.sum(pred_pass))
    if np.any(pred_pass)
    else 0.0
)
confusion_matrix = {
    "actual_fail": {
        "predicted_fail": int(np.sum(true_fail & pred_fail)),
        "predicted_pass": int(np.sum(true_fail & pred_pass)),
    },
    "actual_pass": {
        "predicted_fail": int(np.sum(true_pass & pred_fail)),
        "predicted_pass": int(np.sum(true_pass & pred_pass)),
    },
}

cat_index = FEATURE_COLUMNS.index("CATScore")
odds_ratio_per_10_cat_points = float(
    np.exp(np.clip(coefficients[cat_index] * 10 / stds[cat_index], -50, 50))
)
metrics = {
    "data_source": str(DATA_PATH),
    "training_mode": "offline_file",
    "rows_used": int(len(y)),
    "unique_students": int(len(unique_groups)),
    "train_rows": int(len(y_train)),
    "test_rows": int(len(y_test)),
    "test_students": int(test_group_count),
    "features": FEATURE_COLUMNS,
    "gender_encoding": {"0": "Female", "1": "Male"},
    "target": "Outcome (normalized to Pass/Fail)",
    "train_outcome_counts": {
        "fail": int(np.sum(y_train == 0)),
        "pass": int(np.sum(y_train == 1)),
    },
    "test_outcome_counts": {
        "fail": int(np.sum(y_test == 0)),
        "pass": int(np.sum(y_test == 1)),
    },
    "test_accuracy": float(np.mean(y_pred == y_test)),
    "test_balanced_accuracy": float((fail_recall + pass_recall) / 2),
    "final_train_loss": training_loss,
    "confusion_matrix": confusion_matrix,
    "fail_precision": fail_precision,
    "fail_recall": fail_recall,
    "pass_precision": pass_precision,
    "pass_recall": pass_recall,
    "odds_ratio_per_10_cat_points_adjusted": odds_ratio_per_10_cat_points,
    "coefficients": {
        feature: float(coefficient)
        for feature, coefficient in zip(FEATURE_COLUMNS, coefficients)
    },
}

model_data = {
    "feature_columns": FEATURE_COLUMNS,
    "coefficients": coefficients,
    "bias": bias,
    "means": means,
    "stds": stds,
    "pass_threshold": 0.5,
    "gender_encoding": {0: "Female", 1: "Male"},
}
with MODEL_PATH.open("wb") as model_file:
    pickle.dump(model_data, model_file)

METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

print("\nTraining and holdout evaluation metrics:")
print(json.dumps(metrics, indent=2))
print(f"Trained model saved to: {MODEL_PATH}")
print(f"Metrics saved to: {METRICS_PATH}")
