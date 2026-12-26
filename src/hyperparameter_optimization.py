
# ============================================================
# TASK 9: HYPERPARAMETER OPTIMIZATION USING PSO
# Classifier: MLP Neural Network
# Objective: Minimize 1 - Validation Macro-F1
# ============================================================

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyswarms as ps

from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 1. PROJECT SETUP
# ============================================================

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "results" / "feature_selection"
    / "selected_dataset"
)

OUTPUT_DIR = ROOT / "results" / "hyperparameter_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_selected.csv"
VAL_PATH = DATA_DIR / "validation_selected.csv"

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

RANDOM_STATE = 42

print("=" * 65)
print("TASK 9 - PSO HYPERPARAMETER OPTIMIZATION")
print("=" * 65)


# ============================================================
# 2. LOAD TRAINING AND VALIDATION DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()

X_val = val_df[FEATURES].copy()
y_val = val_df[TARGET].copy()

if y_train.isna().any() or y_val.isna().any():
    raise ValueError("Target contains missing values.")

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("\nTraining classes:")
print(y_train.value_counts())

print("\nValidation classes:")
print(y_val.value_counts())


# ============================================================
# 3. HYPERPARAMETER SEARCH SPACE
# ============================================================

# PSO uses continuous positions.
# Categorical and discrete parameters are rounded to valid choices.

ARCHITECTURES = [
    (32,),
    (64, 32),
    (128, 64),
    (64, 32, 16),
    (128, 64, 32),
]

ACTIVATIONS = ["relu", "tanh"]
BATCH_SIZES = [32, 64, 128]


def decode_particle(position):
    """Convert a PSO particle into valid MLP hyperparameters."""

    architecture_index = int(
        np.clip(np.rint(position[0]), 0, len(ARCHITECTURES) - 1)
    )

    activation_index = int(
        np.clip(np.rint(position[1]), 0, len(ACTIVATIONS) - 1)
    )

    learning_rate = 10 ** float(position[2])
    alpha = 10 ** float(position[3])

    batch_index = int(
        np.clip(np.rint(position[4]), 0, len(BATCH_SIZES) - 1)
    )

    return {
        "hidden_layer_sizes": ARCHITECTURES[architecture_index],
        "activation": ACTIVATIONS[activation_index],
        "learning_rate_init": learning_rate,
        "alpha": alpha,
        "batch_size": BATCH_SIZES[batch_index],
    }


# ============================================================
# 4. MODEL PIPELINE
# ============================================================

def create_pipeline(params):

    preprocessing = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            ),
        ]
    )

    model = MLPClassifier(
        hidden_layer_sizes=params["hidden_layer_sizes"],
        activation=params["activation"],
        solver="adam",
        learning_rate_init=params["learning_rate_init"],
        alpha=params["alpha"],
        batch_size=params["batch_size"],
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessing),
            ("classifier", model),
        ]
    )


# ============================================================
# 5. OBJECTIVE FUNCTION
# ============================================================

evaluation_records = []


def objective_function(particles):

    costs = []

    for particle_number, particle in enumerate(particles):

        params = decode_particle(particle)

        pipeline = create_pipeline(params)

        try:
            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_val)

            macro_f1 = f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            )

            cost = 1.0 - macro_f1

        except Exception as error:
            print("Model evaluation failed:", error)
            macro_f1 = 0.0
            cost = 1.0

        record = {
            "evaluation": len(evaluation_records) + 1,
            "particle": particle_number + 1,
            "hidden_layer_sizes": str(params["hidden_layer_sizes"]),
            "activation": params["activation"],
            "learning_rate_init": params["learning_rate_init"],
            "alpha": params["alpha"],
            "batch_size": params["batch_size"],
            "validation_macro_f1": macro_f1,
            "objective_value": cost,
        }

        evaluation_records.append(record)
        costs.append(cost)

        print(
            f"Evaluation {record['evaluation']:03d} | "
            f"Macro-F1: {macro_f1:.6f} | "
            f"Cost: {cost:.6f}"
        )

    return np.array(costs)


# ============================================================
# 6. RUN PARTICLE SWARM OPTIMIZATION
# ============================================================

# Dimensions:
# 0: Architecture index       [0, 4]
# 1: Activation index         [0, 1]
# 2: log10 learning rate      [-4, -2]
# 3: log10 alpha              [-4, -2]
# 4: Batch size index         [0, 2]

lower_bounds = np.array([0, 0, -4, -4, 0], dtype=float)
upper_bounds = np.array([4, 1, -2, -2, 2], dtype=float)

bounds = (lower_bounds, upper_bounds)

options = {
    "c1": 1.5,
    "c2": 1.5,
    "w": 0.7,
}

optimizer = ps.single.GlobalBestPSO(
    n_particles=8,
    dimensions=5,
    options=options,
    bounds=bounds,
)

print("\nStarting PSO optimization...")

best_cost, best_position = optimizer.optimize(
    objective_function,
    iters=10,
    verbose=True,
)

# ============================================================
# 7. EXTRACT BEST HYPERPARAMETERS
# ============================================================

best_params = decode_particle(best_position)

print("\n" + "=" * 65)
print("BEST HYPERPARAMETERS")
print("=" * 65)

for name, value in best_params.items():
    print(f"{name}: {value}")

print("\nBest objective value:", best_cost)
print("Best validation Macro-F1:", 1.0 - best_cost)


# ============================================================
# 8. TRAIN FINAL OPTIMIZED MODEL
# ============================================================

best_pipeline = create_pipeline(best_params)

best_pipeline.fit(X_train, y_train)

best_predictions = best_pipeline.predict(X_val)

best_macro_f1 = f1_score(
    y_val,
    best_predictions,
    average="macro",
    zero_division=0,
)

best_accuracy = accuracy_score(
    y_val,
    best_predictions,
)

print("\nFinal optimized model:")
print("Validation Accuracy:", round(best_accuracy, 6))
print("Validation Macro-F1:", round(best_macro_f1, 6))


# ============================================================
# 9. SAVE OPTIMIZATION RESULTS
# ============================================================

history_df = pd.DataFrame(evaluation_records)

history_df.to_csv(
    OUTPUT_DIR / "pso_history.csv",
    index=False,
)

pd.DataFrame(optimizer.cost_history, columns=["best_objective_value"]).assign(
    iteration=lambda df: np.arange(1, len(df) + 1)
).to_csv(
    OUTPUT_DIR / "pso_iteration_history.csv",
    index=False,
)

best_information = {
    "optimization_algorithm": "Particle Swarm Optimization (PSO)",
    "classifier": "MLP Neural Network",
    "objective": "Minimize 1 - Validation Macro-F1",
    "best_hyperparameters": {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in best_params.items()
    },
    "best_objective_value": float(best_cost),
    "validation_macro_f1": float(best_macro_f1),
    "validation_accuracy": float(best_accuracy),
    "number_of_particles": 8,
    "number_of_iterations": 10,
    "random_state": RANDOM_STATE,
}

with open(
    OUTPUT_DIR / "best_hyperparameters.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(best_information, file, indent=4)

joblib.dump(
    best_pipeline,
    OUTPUT_DIR / "best_optimized_mlp.joblib",
)

pd.DataFrame(
    [{
        "model": "MLP - PSO Optimized",
        "validation_accuracy": best_accuracy,
        "validation_macro_f1": best_macro_f1,
        "objective_value": 1.0 - best_macro_f1,
    }]
).to_csv(
    OUTPUT_DIR / "optimization_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("TASK 9 COMPLETED")
print("=" * 65)

print("\nResults saved in:")
print(OUTPUT_DIR)
