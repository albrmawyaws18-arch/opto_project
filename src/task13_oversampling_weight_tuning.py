
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# =========================================================
# 1. Configuration
# =========================================================

TRAIN_PATH = Path(
    "results/feature_selection/selected_dataset/train_selected.csv"
)
VAL_PATH = Path(
    "results/feature_selection/selected_dataset/validation_selected.csv"
)

OUT_DIR = Path("results/task_13_oversampling_weight_tuning")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "base_severity"

FEATURES = [
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact",
]

SEEDS = [11, 22, 33, 42, 55]

LEARNING_RATE = 0.05
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 12
L2 = 0.01
TARGET_COUNT = 5000

EXPERIMENTS = [
    "C_oversampling_no_weights",
    "E_oversampling_balanced_weights",
    "F_oversampling_sqrt_weights",
]

# =========================================================
# 2. Load and preprocess data
# =========================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

print("Train:", train_df.shape)
print("Validation:", val_df.shape)

imputer = SimpleImputer(
    strategy="constant",
    fill_value="Unknown",
)

try:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )
except TypeError:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=False,
    )

X_train = imputer.fit_transform(
    train_df[FEATURES].astype("object")
)
X_val = imputer.transform(
    val_df[FEATURES].astype("object")
)

X_train = encoder.fit_transform(X_train)
X_val = encoder.transform(X_val)

# Add intercept
X_train = np.column_stack([
    X_train,
    np.ones(len(X_train)),
])
X_val = np.column_stack([
    X_val,
    np.ones(len(X_val)),
])

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(
    train_df[TARGET].astype(str)
)
y_val = label_encoder.transform(
    val_df[TARGET].astype(str)
)

classes = label_encoder.classes_
n_classes = len(classes)

print("Classes:", classes.tolist())
print("Encoded features:", X_train.shape[1])

# =========================================================
# 3. Oversampling
# =========================================================

def oversample_data(X, y, target_count, seed):

    rng = np.random.default_rng(seed)
    selected_indices = []

    for class_id in range(n_classes):

        class_indices = np.where(y == class_id)[0]

        if len(class_indices) < target_count:
            extra = rng.choice(
                class_indices,
                size=target_count - len(class_indices),
                replace=True,
            )

            final_indices = np.concatenate([
                class_indices,
                extra,
            ])
        else:
            final_indices = class_indices.copy()

        selected_indices.extend(final_indices.tolist())

    selected_indices = np.asarray(selected_indices)
    rng.shuffle(selected_indices)

    return X[selected_indices], y[selected_indices]


# =========================================================
# 4. Calculate weights AFTER oversampling
# =========================================================

def get_class_weights(y, method):

    counts = np.bincount(
        y,
        minlength=n_classes,
    ).astype(float)

    # Balanced weights calculated from oversampled distribution
    balanced = len(y) / (
        n_classes * np.maximum(counts, 1)
    )

    if method == "none":
        return np.ones(n_classes)

    if method == "balanced":
        weights = balanced

    elif method == "sqrt":
        weights = np.sqrt(balanced)

    else:
        raise ValueError(f"Unknown weight method: {method}")

    # Normalize so average sample weight is 1
    average_sample_weight = np.sum(counts * weights) / len(y)
    weights = weights / average_sample_weight

    return weights


# =========================================================
# 5. Softmax and loss
# =========================================================

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(X, y, W):

    probs = softmax(X @ W)
    eps = 1e-12

    return -np.mean(
        np.log(probs[np.arange(len(y)), y] + eps)
    )


# =========================================================
# 6. SGD training
# =========================================================

def train_sgd(X, y, Xv, yv, seed, class_weights):

    rng = np.random.default_rng(seed)

    W = np.zeros((X.shape[1], n_classes))

    sample_weights = class_weights[y]

    best_W = W.copy()
    best_val_loss = float("inf")
    best_epoch = 0

    patience_counter = 0
    history = []

    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):

        indices = rng.permutation(len(y))

        for start in range(0, len(y), BATCH_SIZE):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            xb = X[batch_indices]
            yb = y[batch_indices]
            wb = sample_weights[batch_indices]

            probs = softmax(xb @ W)

            targets = np.zeros_like(probs)
            targets[np.arange(len(yb)), yb] = 1.0

            errors = (probs - targets) * wb[:, None]

            grad = xb.T @ errors
            grad /= max(np.sum(wb), 1e-12)

            # L2 regularization; exclude intercept
            grad[:-1] += L2 * W[:-1]

            W -= LEARNING_RATE * grad

        val_loss = cross_entropy(Xv, yv, W)

        history.append({
            "epoch": epoch,
            "validation_loss": val_loss,
        })

        if val_loss < best_val_loss - 1e-7:

            best_val_loss = val_loss
            best_W = W.copy()
            best_epoch = epoch
            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    elapsed = time.time() - start_time

    probabilities = softmax(Xv @ best_W)
    predictions = np.argmax(probabilities, axis=1)

    return {
        "weights": best_W,
        "predictions": predictions,
        "accuracy": accuracy_score(yv, predictions),
        "macro_f1": f1_score(
            yv,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            yv,
            predictions,
            average="weighted",
            zero_division=0,
        ),
        "validation_loss": best_val_loss,
        "best_epoch": best_epoch,
        "time_seconds": elapsed,
        "history": history,
    }


# =========================================================
# 7. Experiment settings
# =========================================================

WEIGHT_METHODS = {
    "C_oversampling_no_weights": "none",
    "E_oversampling_balanced_weights": "balanced",
    "F_oversampling_sqrt_weights": "sqrt",
}

all_results = []
all_histories = []
all_class_metrics = []
saved_models = {}

# =========================================================
# 8. Run experiments
# =========================================================

for experiment_name in EXPERIMENTS:

    method = WEIGHT_METHODS[experiment_name]

    print("\n" + "=" * 75)
    print("EXPERIMENT:", experiment_name)
    print("WEIGHT METHOD:", method)
    print("=" * 75)

    for seed in SEEDS:

        X_exp, y_exp = oversample_data(
            X_train,
            y_train,
            TARGET_COUNT,
            seed,
        )

        class_weights = get_class_weights(
            y_exp,
            method,
        )

        counts = np.bincount(
            y_exp,
            minlength=n_classes,
        )

        print(
            f"\nSeed={seed} | samples={len(y_exp)}"
        )

        print(
            "Distribution:",
            dict(zip(classes, counts.tolist())),
        )

        print(
            "Weights:",
            dict(zip(
                classes,
                np.round(class_weights, 4).tolist(),
            )),
        )

        result = train_sgd(
            X_exp,
            y_exp,
            X_val,
            y_val,
            seed,
            class_weights,
        )

        all_results.append({
            "experiment": experiment_name,
            "seed": seed,
            "training_samples": len(y_exp),
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "weighted_f1": result["weighted_f1"],
            "validation_loss": result["validation_loss"],
            "best_epoch": result["best_epoch"],
            "time_seconds": result["time_seconds"],
        })

        # Per-class F1, precision and recall
        report = classification_report(
            y_val,
            result["predictions"],
            labels=np.arange(n_classes),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )

        for class_name in classes:
            all_class_metrics.append({
                "experiment": experiment_name,
                "seed": seed,
                "class": class_name,
                "precision": report[class_name]["precision"],
                "recall": report[class_name]["recall"],
                "f1": report[class_name]["f1-score"],
            })

        for item in result["history"]:
            all_histories.append({
                "experiment": experiment_name,
                "seed": seed,
                **item,
            })

        saved_models[(experiment_name, seed)] = {
            "weights": result["weights"],
            "experiment": experiment_name,
            "seed": seed,
            "features": FEATURES,
            "target": TARGET,
            "classes": classes.tolist(),
            "imputer": imputer,
            "encoder": encoder,
            "label_encoder": label_encoder,
            "class_weights": class_weights.tolist(),
        }

        print(
            f"Accuracy={result['accuracy']:.4f} | "
            f"Macro-F1={result['macro_f1']:.4f} | "
            f"Weighted-F1={result['weighted_f1']:.4f} | "
            f"Epoch={result['best_epoch']} | "
            f"Time={result['time_seconds']:.2f}s"
        )


# =========================================================
# 9. Save results
# =========================================================

results_df = pd.DataFrame(all_results)
results_df.to_csv(
    OUT_DIR / "all_runs.csv",
    index=False,
)

history_df = pd.DataFrame(all_histories)
history_df.to_csv(
    OUT_DIR / "convergence_history.csv",
    index=False,
)

class_metrics_df = pd.DataFrame(all_class_metrics)
class_metrics_df.to_csv(
    OUT_DIR / "per_class_metrics.csv",
    index=False,
)

summary = (
    results_df.groupby("experiment")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        validation_loss_mean=("validation_loss", "mean"),
        time_mean=("time_seconds", "mean"),
        epoch_mean=("best_epoch", "mean"),
    )
    .reset_index()
    .sort_values("macro_f1_mean", ascending=False)
)

summary.to_csv(
    OUT_DIR / "comparison_summary.csv",
    index=False,
)

print("\n\nFINAL COMPARISON")
print("=" * 110)
print(summary.to_string(index=False))

# Per-class average across seeds
class_summary = (
    class_metrics_df.groupby(["experiment", "class"])
    .agg(
        precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
    )
    .reset_index()
)

class_summary.to_csv(
    OUT_DIR / "per_class_summary.csv",
    index=False,
)

print("\nPER-CLASS SUMMARY")
print(class_summary.to_string(index=False))


# =========================================================
# 10. Save best candidate
# =========================================================

best_experiment = summary.iloc[0]["experiment"]

best_runs = results_df[
    results_df["experiment"] == best_experiment
]

best_seed = int(
    best_runs.sort_values("validation_loss").iloc[0]["seed"]
)

best_model = saved_models[(best_experiment, best_seed)]

joblib.dump(
    best_model,
    OUT_DIR / "best_candidate_model.joblib",
)

# Re-run selected configuration for detailed report
best_method = WEIGHT_METHODS[best_experiment]

X_best, y_best = oversample_data(
    X_train,
    y_train,
    TARGET_COUNT,
    best_seed,
)

best_class_weights = get_class_weights(
    y_best,
    best_method,
)

best_result = train_sgd(
    X_best,
    y_best,
    X_val,
    y_val,
    best_seed,
    best_class_weights,
)

print("\nBEST CANDIDATE:", best_experiment)
print("SEED:", best_seed)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_val,
        best_result["predictions"],
        labels=np.arange(n_classes),
        target_names=classes,
        zero_division=0,
    )
)

print("\nCONFUSION MATRIX")
print(
    confusion_matrix(
        y_val,
        best_result["predictions"],
        labels=np.arange(n_classes),
    )
)

with open(OUT_DIR / "experiment_config.json", "w") as f:
    json.dump({
        "experiments": WEIGHT_METHODS,
        "seeds": SEEDS,
        "target_count": TARGET_COUNT,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "l2": L2,
        "best_candidate": best_experiment,
        "best_seed": best_seed,
    }, f, indent=4)

print("\nAll results saved to:", OUT_DIR)
