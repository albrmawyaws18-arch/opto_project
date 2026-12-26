
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    ROOT / "results/feature_selection/selected_dataset/train_selected.csv"
)
VAL_PATH = (
    ROOT / "results/feature_selection/selected_dataset/validation_selected.csv"
)

OUTPUT_DIR = ROOT / "results/task_13_classical_optimizers"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

SEED = 42
MAX_EPOCHS = 40
NEWTON_MAX_ITER = 25
PATIENCE = 8
REGULARIZATION = 0.01

np.random.seed(SEED)


# ============================================================
# 2. LOAD DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

X_train_raw = train_df[FEATURES]
X_val_raw = val_df[FEATURES]

label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_df[TARGET])
y_val = label_encoder.transform(val_df[TARGET])

classes = label_encoder.classes_
n_classes = len(classes)

print("=" * 65)
print("TASK 13: GD vs SGD vs NEWTON'S METHOD")
print("=" * 65)

print("Training:", X_train_raw.shape)
print("Validation:", X_val_raw.shape)
print("Classes:", list(classes))


# ============================================================
# 3. PREPROCESSING
# ============================================================

imputer = SimpleImputer(
    strategy="constant",
    fill_value="Unknown"
)

X_train_imputed = imputer.fit_transform(X_train_raw)
X_val_imputed = imputer.transform(X_val_raw)

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_encoded = encoder.fit_transform(X_train_imputed)
X_val_encoded = encoder.transform(X_val_imputed)

# Add intercept column
X_train = np.column_stack([
    X_train_encoded,
    np.ones(len(X_train_encoded))
])

X_val = np.column_stack([
    X_val_encoded,
    np.ones(len(X_val_encoded))
])

n_features = X_train.shape[1]
n_train = len(X_train)

# One-hot targets
Y_train = np.eye(n_classes)[y_train]

# Balanced class weights
class_counts = np.bincount(y_train)
class_weights = n_train / (n_classes * class_counts)

sample_weights = class_weights[y_train]
sample_weights = sample_weights / sample_weights.mean()

print("Encoded features:", n_features)
print("Number of classes:", n_classes)


# ============================================================
# 4. COMMON FUNCTIONS
# ============================================================

def softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(logits)

    return exp_values / np.sum(
        exp_values,
        axis=1,
        keepdims=True
    )


def objective(X, Y, weights, W):
    probabilities = softmax(X @ W)
    probabilities = np.clip(probabilities, 1e-12, 1.0)

    sample_losses = -np.sum(
        Y * np.log(probabilities),
        axis=1
    )

    loss = np.sum(
        weights * sample_losses
    ) / np.sum(weights)

    # L2 regularization, excluding intercept
    loss += 0.5 * REGULARIZATION * np.sum(W[:-1] ** 2)

    return loss


def gradient(X, Y, weights, W):
    probabilities = softmax(X @ W)
    residual = probabilities - Y

    grad = X.T @ (residual * weights[:, None])
    grad /= np.sum(weights)

    grad[:-1] += REGULARIZATION * W[:-1]

    return grad


def evaluate(W):
    # Training predictions
    train_probabilities = softmax(X_train @ W)
    train_predictions = np.argmax(
        train_probabilities,
        axis=1
    )

    # Validation predictions
    val_probabilities = softmax(X_val @ W)
    val_predictions = np.argmax(
        val_probabilities,
        axis=1
    )

    return {
        "train_accuracy": accuracy_score(
            y_train,
            train_predictions
        ),

        "train_macro_f1": f1_score(
            y_train,
            train_predictions,
            average="macro",
            zero_division=0
        ),

        "accuracy": accuracy_score(
            y_val,
            val_predictions
        ),

        "macro_f1": f1_score(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        ),
    }


def save_history_plot(histories):
    plt.figure(figsize=(12, 7))

    for name, history in histories.items():
        plt.plot(
            history["epoch"],
            history["train_loss"],
            label=name
        )

    plt.xlabel("Epoch / Iteration")
    plt.ylabel("Training Loss")
    plt.title("Task 13 - Optimizer Convergence")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "optimizer_convergence.png",
        dpi=200
    )

    plt.close()


# ============================================================
# 5. EXPERIMENT RUNNER
# ============================================================

results = []
all_histories = {}


def run_experiment(name, method, setting):

    start_time = time.perf_counter()

    # Same initial weights for every experiment
    W = np.zeros((n_features, n_classes))

    history = {
        "epoch": [],
        "train_loss": [],
        "validation_loss": [],
    }

    best_val_loss = float("inf")
    best_W = W.copy()
    best_epoch = 0

    patience_counter = 0
    completed_iterations = 0

    rng = np.random.default_rng(SEED)

    max_iterations = (
        NEWTON_MAX_ITER
        if method == "Newton"
        else MAX_EPOCHS
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for iteration in range(1, max_iterations + 1):

        # ====================================================
        # GRADIENT DESCENT
        # ====================================================

        if method == "GD":

            grad = gradient(
                X_train,
                Y_train,
                sample_weights,
                W
            )

            W -= setting["learning_rate"] * grad

        # ====================================================
        # STOCHASTIC GRADIENT DESCENT
        # ====================================================

        elif method == "SGD":

            batch_size = setting["batch_size"]

            indices = rng.permutation(n_train)

            for start in range(0, n_train, batch_size):

                batch_indices = indices[
                    start:start + batch_size
                ]

                X_batch = X_train[batch_indices]
                Y_batch = Y_train[batch_indices]

                weights_batch = sample_weights[
                    batch_indices
                ]

                grad = gradient(
                    X_batch,
                    Y_batch,
                    weights_batch,
                    W
                )

                W -= setting["learning_rate"] * grad

        # ====================================================
        # NEWTON'S METHOD
        # ====================================================

        elif method == "Newton":

            probabilities = softmax(X_train @ W)

            grad = gradient(
                X_train,
                Y_train,
                sample_weights,
                W
            )

            dimension = n_features * n_classes

            hessian = np.zeros(
                (dimension, dimension)
            )

            for k in range(n_classes):

                idx_k = (
                    np.arange(n_features) * n_classes + k
                )

                for j in range(n_classes):

                    idx_j = (
                        np.arange(n_features) * n_classes + j
                    )

                    if k == j:

                        factor = (
                            probabilities[:, k]
                            * (1.0 - probabilities[:, j])
                        )

                    else:

                        factor = (
                            -probabilities[:, k]
                            * probabilities[:, j]
                        )

                    factor = factor * sample_weights
                    factor = factor / np.sum(sample_weights)

                    block = X_train.T @ (
                        X_train * factor[:, None]
                    )

                    hessian[
                        np.ix_(idx_k, idx_j)
                    ] = block

            # Regularization on non-intercept parameters
            for feature_index in range(n_features - 1):

                for class_index in range(n_classes):

                    index = (
                        feature_index * n_classes
                        + class_index
                    )

                    hessian[index, index] += REGULARIZATION

            damping = setting["damping"]

            hessian += damping * np.eye(dimension)

            try:

                direction = np.linalg.solve(
                    hessian,
                    grad.ravel()
                ).reshape(
                    n_features,
                    n_classes
                )

            except np.linalg.LinAlgError:

                direction = np.linalg.lstsq(
                    hessian,
                    grad.ravel(),
                    rcond=None
                )[0].reshape(
                    n_features,
                    n_classes
                )

            W -= direction

        else:
            raise ValueError(
                f"Unknown method: {method}"
            )

        completed_iterations = iteration

        # ====================================================
        # RECORD CONVERGENCE
        # ====================================================

        train_loss = objective(
            X_train,
            Y_train,
            sample_weights,
            W
        )

        val_loss = objective(
            X_val,
            np.eye(n_classes)[y_val],
            np.ones(len(y_val)),
            W
        )

        history["epoch"].append(iteration)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)

        # Save best model according to validation loss
        if val_loss < best_val_loss - 1e-8:

            best_val_loss = val_loss
            best_W = W.copy()
            best_epoch = iteration
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

        if method == "Newton":

            if np.linalg.norm(grad) < 1e-6:
                break

    # ========================================================
    # FINAL EVALUATION
    # ========================================================

    elapsed_time = time.perf_counter() - start_time

    metrics = evaluate(best_W)

    result = {
        "experiment": name,
        "method": method,
        **setting,

        **metrics,

        "best_validation_loss": best_val_loss,
        "best_iteration": best_epoch,
        "completed_iterations": completed_iterations,
        "execution_time_seconds": elapsed_time,
    }

    results.append(result)
    all_histories[name] = history

    # Save model
    joblib.dump(
        {
            "weights": best_W,
            "label_encoder": label_encoder,
            "imputer": imputer,
            "encoder": encoder,
            "features": FEATURES,
        },
        OUTPUT_DIR / f"{name}_model.joblib"
    )

    # Print results
    print(
        f"{name:25s} | "
        f"Train Acc: {metrics['train_accuracy']:.6f} | "
        f"Train F1: {metrics['train_macro_f1']:.6f} | "
        f"Val Acc: {metrics['accuracy']:.6f} | "
        f"Val F1: {metrics['macro_f1']:.6f} | "
        f"Time: {elapsed_time:.2f}s"
    )


# ============================================================
# 6. GRADIENT DESCENT EXPERIMENTS
# ============================================================

print("\n--- GRADIENT DESCENT ---")

for learning_rate in [0.1, 0.5, 1.0]:

    run_experiment(
        f"GD_lr_{learning_rate}",
        "GD",
        {
            "learning_rate": learning_rate
        }
    )


# ============================================================
# 7. SGD EXPERIMENTS
# ============================================================

print("\n--- STOCHASTIC GRADIENT DESCENT ---")

for learning_rate in [0.01, 0.05]:

    for batch_size in [64, 256]:

        run_experiment(
            f"SGD_lr_{learning_rate}_batch_{batch_size}",
            "SGD",
            {
                "learning_rate": learning_rate,
                "batch_size": batch_size,
            }
        )


# ============================================================
# 8. NEWTON EXPERIMENTS
# ============================================================

print("\n--- NEWTON'S METHOD ---")

for damping in [0.0001, 0.01, 0.1]:

    run_experiment(
        f"Newton_damping_{damping}",
        "Newton",
        {
            "damping": damping
        }
    )


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "classical_optimizer_comparison.csv",
    index=False
)


# Save training history
history_rows = []

for experiment_name, history in all_histories.items():

    for i in range(len(history["epoch"])):

        history_rows.append({
            "experiment": experiment_name,
            "iteration": history["epoch"][i],
            "train_loss": history["train_loss"][i],
            "validation_loss": history["validation_loss"][i],
        })

history_df = pd.DataFrame(history_rows)

history_df.to_csv(
    OUTPUT_DIR / "classical_optimizer_history.csv",
    index=False
)


# Save convergence plot
save_history_plot(all_histories)


# ============================================================
# 10. SAVE CONFIGURATION
# ============================================================

configuration = {
    "dataset": "Selected CVSS dataset",

    "train_rows": len(X_train),
    "validation_rows": len(X_val),

    "features": FEATURES,
    "encoded_features": n_features,

    "classes": list(classes),

    "regularization": REGULARIZATION,

    "max_epochs": MAX_EPOCHS,
    "newton_max_iterations": NEWTON_MAX_ITER,

    "patience": PATIENCE,
    "random_seed": SEED,

    "experiments": [
        "GD: learning rates 0.1, 0.5, 1.0",
        "SGD: learning rates 0.01, 0.05; batch sizes 64, 256",
        "Newton: damping 0.0001, 0.01, 0.1",
    ],

    "metrics": [
        "train_accuracy",
        "train_macro_f1",
        "accuracy",
        "macro_f1",
        "best_validation_loss",
        "execution_time_seconds",
    ],
}

with open(
    OUTPUT_DIR / "experiment_configuration.json",
    "w"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("TASK 13 CLASSICAL OPTIMIZERS COMPLETED")
print("=" * 75)

print(
    results_df[
        [
            "experiment",
            "train_accuracy",
            "train_macro_f1",
            "accuracy",
            "macro_f1",
            "best_iteration",
            "execution_time_seconds",
        ]
    ].to_string(index=False)
)

print("\nSaved results to:")
print(OUTPUT_DIR)
