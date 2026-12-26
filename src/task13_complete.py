
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier


# =========================================================
# 1. Configuration
# =========================================================

TRAIN_PATH = Path(
    "results/feature_selection/selected_dataset/train_selected.csv"
)
VAL_PATH = Path(
    "results/feature_selection/selected_dataset/validation_selected.csv"
)

OUT = Path("results/task_13_complete")
OUT.mkdir(parents=True, exist_ok=True)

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

SEEDS = [11, 22, 33]

TRAIN_LIMIT = 5000
VAL_LIMIT = 2000

MAX_EPOCHS = 60
PATIENCE = 8
L2 = 0.01

# Same computational budget for GA, PSO and SA
META_BUDGET = 40

# Classical optimizer settings
GD_LRS = [0.05, 0.1, 0.5, 1.0]
SGD_SETTINGS = [
    (0.01, 32),
    (0.03, 32),
    (0.05, 32),
    (0.05, 64),
    (0.05, 128),
]
NEWTON_DAMPING = [1e-5, 1e-4, 1e-3, 1e-2]


# =========================================================
# 2. Load and preprocess
# =========================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

train_df = train_df.dropna(subset=[TARGET]).copy()
val_df = val_df.dropna(subset=[TARGET]).copy()

# Stratified manageable subsets
if len(train_df) > TRAIN_LIMIT:
    train_df, _ = train_test_split(
        train_df,
        train_size=TRAIN_LIMIT,
        stratify=train_df[TARGET],
        random_state=42,
    )

if len(val_df) > VAL_LIMIT:
    val_df, _ = train_test_split(
        val_df,
        train_size=VAL_LIMIT,
        stratify=val_df[TARGET],
        random_state=42,
    )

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

X_train = encoder.fit_transform(X_train).astype(float)
X_val = encoder.transform(X_val).astype(float)

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(
    train_df[TARGET].astype(str)
)
y_val = label_encoder.transform(
    val_df[TARGET].astype(str)
)

classes = label_encoder.classes_
K = len(classes)

# Add intercept
X_train = np.column_stack([X_train, np.ones(len(X_train))])
X_val = np.column_stack([X_val, np.ones(len(X_val))])

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Classes:", classes.tolist())


# =========================================================
# 3. Common evaluation
# =========================================================

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def metrics(y_true, pred):
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(
            y_true, pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, pred, average="weighted", zero_division=0
        ),
    }


def evaluate_weights(X, y, W):
    pred = np.argmax(softmax(X @ W), axis=1)
    return metrics(y, pred)


# =========================================================
# 4. Classical optimizers: GD, SGD, Newton
# =========================================================

def loss_gradient(X, y, W):
    probs = softmax(X @ W)

    targets = np.zeros_like(probs)
    targets[np.arange(len(y)), y] = 1

    loss = -np.mean(
        np.log(probs[np.arange(len(y)), y] + 1e-12)
    )

    grad = X.T @ (probs - targets) / len(y)
    grad[:-1] += L2 * W[:-1]

    loss += 0.5 * L2 * np.sum(W[:-1] ** 2)

    return loss, grad


def fit_classical(method, lr=0.05, batch_size=32,
                  damping=1e-4, seed=42):

    rng = np.random.default_rng(seed)

    d = X_train.shape[1]
    W = np.zeros((d, K))

    best_W = W.copy()
    best_loss = float("inf")
    best_epoch = 0
    wait = 0
    history = []

    start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):

        if method == "GD":
            _, grad = loss_gradient(X_train, y_train, W)
            W -= lr * grad

        elif method == "SGD":
            indices = rng.permutation(len(y_train))

            for start_idx in range(0, len(indices), batch_size):
                batch = indices[start_idx:start_idx + batch_size]

                _, grad = loss_gradient(
                    X_train[batch], y_train[batch], W
                )

                W -= lr * grad

        elif method == "Newton":

            _, grad = loss_gradient(X_train, y_train, W)

            probs = softmax(X_train @ W)
            d = X_train.shape[1]

            H = np.zeros((d * K, d * K))

            for a in range(K):
                for b in range(K):

                    factor = probs[:, a] * (
                        (1.0 if a == b else 0.0) - probs[:, b]
                    )

                    block = X_train.T @ (
                        X_train * factor[:, None]
                    ) / len(y_train)

                    if a == b:
                        block[:-1, :-1] += L2 * np.eye(d - 1)

                    ia = np.arange(d) * K + a
                    ib = np.arange(d) * K + b

                    H[np.ix_(ia, ib)] = block

            H += damping * np.eye(d * K)

            try:
                update = np.linalg.solve(
                    H, grad.reshape(-1)
                ).reshape(d, K)

            except np.linalg.LinAlgError:
                update = np.linalg.lstsq(
                    H, grad.reshape(-1), rcond=None
                )[0].reshape(d, K)

            W -= update

        val_loss, _ = loss_gradient(X_val, y_val, W)

        history.append({
            "epoch": epoch,
            "validation_loss": val_loss,
        })

        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_W = W.copy()
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            break

    elapsed = time.time() - start

    result = evaluate_weights(X_val, y_val, best_W)

    return {
        **result,
        "validation_loss": best_loss,
        "best_epoch": best_epoch,
        "time_seconds": elapsed,
        "history": history,
        "weights": best_W,
    }


classical_results = []
classical_history = []

for seed in SEEDS:

    print("\nCLASSICAL SEED:", seed)

    for lr in GD_LRS:

        result = fit_classical(
            "GD", lr=lr, seed=seed
        )

        classical_results.append({
            "method": "GD",
            "learning_rate": lr,
            "batch_size": "full",
            "damping": None,
            "seed": seed,
            **{k: v for k, v in result.items()
               if k not in ("history", "weights")},
        })

        for row in result["history"]:
            classical_history.append({
                "method": "GD",
                "parameter": lr,
                "seed": seed,
                **row,
            })

    for lr, batch in SGD_SETTINGS:

        result = fit_classical(
            "SGD",
            lr=lr,
            batch_size=batch,
            seed=seed,
        )

        classical_results.append({
            "method": "SGD",
            "learning_rate": lr,
            "batch_size": batch,
            "damping": None,
            "seed": seed,
            **{k: v for k, v in result.items()
               if k not in ("history", "weights")},
        })

        for row in result["history"]:
            classical_history.append({
                "method": "SGD",
                "parameter": f"{lr}_{batch}",
                "seed": seed,
                **row,
            })

    for damping in NEWTON_DAMPING:

        result = fit_classical(
            "Newton",
            damping=damping,
            seed=seed,
        )

        classical_results.append({
            "method": "Newton",
            "learning_rate": None,
            "batch_size": None,
            "damping": damping,
            "seed": seed,
            **{k: v for k, v in result.items()
               if k not in ("history", "weights")},
        })

        for row in result["history"]:
            classical_history.append({
                "method": "Newton",
                "parameter": damping,
                "seed": seed,
                **row,
            })


classical_df = pd.DataFrame(classical_results)
classical_df.to_csv(
    OUT / "classical_all_runs.csv", index=False
)

pd.DataFrame(classical_history).to_csv(
    OUT / "classical_convergence.csv", index=False
)

classical_summary = (
    classical_df.groupby(
        ["method", "learning_rate", "batch_size", "damping"],
        dropna=False,
    )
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

classical_summary.to_csv(
    OUT / "classical_summary.csv", index=False
)


# =========================================================
# 5. Metaheuristic common objective
#    GA, PSO and SA optimize the same MLP hyperparameters
# =========================================================

ARCHITECTURES = [
    (32,),
    (64, 32),
    (128, 64, 32),
]

ACTIVATIONS = ["relu", "tanh"]
BATCHES = [32, 64, 128]

LOW = np.array([0, 0, -4.0, -5.0, 0.0])
HIGH = np.array([2, 1, -1.0, -1.0, 2.0])


def decode(position):
    p = np.clip(position, LOW, HIGH)

    arch = ARCHITECTURES[int(round(p[0]))]
    activation = ACTIVATIONS[int(round(p[1]))]

    learning_rate = 10 ** p[2]
    alpha = 10 ** p[3]
    batch = BATCHES[int(round(p[4]))]

    return {
        "hidden_layer_sizes": arch,
        "activation": activation,
        "learning_rate_init": learning_rate,
        "alpha": alpha,
        "batch_size": batch,
    }


def evaluate_mlp(position, seed):

    params = decode(position)

    model = MLPClassifier(
        **params,
        solver="adam",
        max_iter=80,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        tol=1e-4,
        random_state=seed,
    )

    start = time.time()

    model.fit(X_train[:, :-1], y_train)

    pred = model.predict(X_val[:, :-1])

    elapsed = time.time() - start

    score = f1_score(
        y_val, pred,
        average="macro",
        zero_division=0,
    )

    return {
        "score": score,
        "accuracy": accuracy_score(y_val, pred),
        "macro_f1": score,
        "weighted_f1": f1_score(
            y_val, pred,
            average="weighted",
            zero_division=0,
        ),
        "time_seconds": elapsed,
        "params": params,
        "iterations": int(model.n_iter_),
    }


def random_position(rng):
    return rng.uniform(LOW, HIGH)


# =========================================================
# 6. Genetic Algorithm: 40 evaluations
# =========================================================

def run_ga(seed):

    rng = np.random.default_rng(seed)

    population = [
        random_position(rng) for _ in range(8)
    ]

    records = []
    best = None

    def evaluate(pos, step):
        nonlocal best

        result = evaluate_mlp(pos, seed)

        records.append({
            "algorithm": "GA",
            "seed": seed,
            "evaluation": len(records) + 1,
            "step": step,
            "score": result["score"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "time_seconds": result["time_seconds"],
            "params": json.dumps(result["params"]),
        })

        if best is None or result["score"] > best["score"]:
            best = {
                **result,
                "position": pos.copy(),
            }

        return result["score"]

    scores = [evaluate(p, 0) for p in population]

    for generation in range(1, 5):

        new_population = []

        for _ in range(8):

            i, j = rng.integers(0, len(population), size=2)

            parent1 = (
                population[i] if scores[i] >= scores[j]
                else population[j]
            )

            i, j = rng.integers(0, len(population), size=2)

            parent2 = (
                population[i] if scores[i] >= scores[j]
                else population[j]
            )

            mask = rng.random(len(LOW)) < 0.5

            child = np.where(mask, parent1, parent2)

            mutation = rng.random(len(LOW)) < 0.2
            child[mutation] += rng.normal(
                0, 0.25, mutation.sum()
            )

            child = np.clip(child, LOW, HIGH)

            new_population.append(child)

        population = new_population
        scores = [
            evaluate(p, generation) for p in population
        ]

    return best, records


# =========================================================
# 7. Particle Swarm Optimization: 40 evaluations
# =========================================================

def run_pso(seed):

    rng = np.random.default_rng(seed)

    n_particles = 8
    positions = np.array([
        random_position(rng) for _ in range(n_particles)
    ])

    velocities = np.zeros_like(positions)

    personal_positions = positions.copy()
    personal_scores = np.full(n_particles, -np.inf)

    global_position = None
    global_score = -np.inf
    best = None

    records = []

    for iteration in range(5):

        for i in range(n_particles):

            result = evaluate_mlp(positions[i], seed)
            score = result["score"]

            records.append({
                "algorithm": "PSO",
                "seed": seed,
                "evaluation": len(records) + 1,
                "step": iteration,
                "score": score,
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "time_seconds": result["time_seconds"],
                "params": json.dumps(result["params"]),
            })

            if score > personal_scores[i]:
                personal_scores[i] = score
                personal_positions[i] = positions[i].copy()

            if score > global_score:
                global_score = score
                global_position = positions[i].copy()
                best = {
                    **result,
                    "position": positions[i].copy(),
                }

        for i in range(n_particles):

            r1 = rng.random(len(LOW))
            r2 = rng.random(len(LOW))

            velocities[i] = (
                0.7 * velocities[i]
                + 1.5 * r1 * (
                    personal_positions[i] - positions[i]
                )
                + 1.5 * r2 * (
                    global_position - positions[i]
                )
            )

            positions[i] = np.clip(
                positions[i] + velocities[i],
                LOW,
                HIGH,
            )

    return best, records


# =========================================================
# 8. Simulated Annealing: 40 evaluations
# =========================================================

def run_sa(seed):

    rng = np.random.default_rng(seed)

    current = random_position(rng)
    current_result = evaluate_mlp(current, seed)

    best = {
        **current_result,
        "position": current.copy(),
    }

    temperature = 1.0
    cooling = 0.90

    records = []

    for evaluation in range(META_BUDGET):

        if evaluation > 0:

            candidate = current.copy()

            index = rng.integers(0, len(candidate))

            candidate[index] += rng.normal(0, 0.4)

            candidate = np.clip(candidate, LOW, HIGH)

            candidate_result = evaluate_mlp(candidate, seed)

            delta = (
                candidate_result["score"]
                - current_result["score"]
            )

            if (
                delta > 0
                or rng.random() < np.exp(
                    delta / max(temperature, 1e-12)
                )
            ):
                current = candidate
                current_result = candidate_result

            if candidate_result["score"] > best["score"]:
                best = {
                    **candidate_result,
                    "position": candidate.copy(),
                }

        else:
            candidate = current
            candidate_result = current_result

        records.append({
            "algorithm": "SA",
            "seed": seed,
            "evaluation": evaluation + 1,
            "step": evaluation,
            "score": candidate_result["score"],
            "accuracy": candidate_result["accuracy"],
            "macro_f1": candidate_result["macro_f1"],
            "time_seconds": candidate_result["time_seconds"],
            "temperature": temperature,
            "params": json.dumps(candidate_result["params"]),
        })

        temperature *= cooling

    return best, records


# =========================================================
# 9. Run all metaheuristics
# =========================================================

meta_records = []
meta_best = []

for seed in SEEDS:

    print("\nMETAHEURISTIC SEED:", seed)

    for algorithm, function in [
        ("GA", run_ga),
        ("PSO", run_pso),
        ("SA", run_sa),
    ]:

        print("Running:", algorithm)

        best, records = function(seed)

        meta_records.extend(records)

        meta_best.append({
            "algorithm": algorithm,
            "seed": seed,
            "accuracy": best["accuracy"],
            "macro_f1": best["macro_f1"],
            "weighted_f1": best["weighted_f1"],
            "time_seconds": sum(
                r["time_seconds"] for r in records
            ),
            "iterations": best["iterations"],
            "best_hyperparameters": json.dumps(
                best["params"]
            ),
        })

        joblib.dump(
            best,
            OUT / f"best_{algorithm.lower()}_seed_{seed}.joblib",
        )


meta_df = pd.DataFrame(meta_records)
meta_df.to_csv(
    OUT / "metaheuristic_all_evaluations.csv",
    index=False,
)

best_df = pd.DataFrame(meta_best)
best_df.to_csv(
    OUT / "metaheuristic_best_per_seed.csv",
    index=False,
)

meta_summary = (
    best_df.groupby("algorithm")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        time_mean=("time_seconds", "mean"),
        time_std=("time_seconds", "std"),
    )
    .reset_index()
    .sort_values("macro_f1_mean", ascending=False)
)

meta_summary.to_csv(
    OUT / "metaheuristic_summary.csv",
    index=False,
)


# =========================================================
# 10. Final configuration and summary
# =========================================================

configuration = {
    "train_subset": len(y_train),
    "validation_subset": len(y_val),
    "features": FEATURES,
    "target": TARGET,
    "seeds": SEEDS,
    "metaheuristic_evaluations_per_algorithm_per_seed": META_BUDGET,
    "GA": {
        "population_size": 8,
        "generations": 4,
        "evaluations": 40,
    },
    "PSO": {
        "particles": 8,
        "iterations": 5,
        "evaluations": 40,
        "inertia": 0.7,
        "c1": 1.5,
        "c2": 1.5,
    },
    "SA": {
        "evaluations": 40,
        "initial_temperature": 1.0,
        "cooling_rate": 0.90,
    },
    "MLP": {
        "architectures": [list(x) for x in ARCHITECTURES],
        "activations": ACTIVATIONS,
        "learning_rate_range": [1e-4, 1e-1],
        "alpha_range": [1e-5, 1e-1],
        "batch_sizes": BATCHES,
        "max_iter": 80,
    },
    "GD_learning_rates": GD_LRS,
    "SGD_settings": SGD_SETTINGS,
    "Newton_damping": NEWTON_DAMPING,
}

with open(OUT / "experiment_configuration.json", "w") as f:
    json.dump(configuration, f, indent=4)


# Save preprocessing for reproducibility
joblib.dump(
    {
        "imputer": imputer,
        "encoder": encoder,
        "label_encoder": label_encoder,
        "features": FEATURES,
        "target": TARGET,
    },
    OUT / "preprocessing.joblib",
)


print("\n" + "=" * 75)
print("TASK 13 COMPLETE EXPERIMENT")
print("=" * 75)

print("\nCLASSICAL OPTIMIZERS")
print(classical_summary.to_string(index=False))

print("\nMETAHEURISTIC OPTIMIZERS")
print(meta_summary.to_string(index=False))

print("\nAll results saved to:", OUT)
