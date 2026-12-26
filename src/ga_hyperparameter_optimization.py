
# ============================================================
# TASK 9: HYPERPARAMETER OPTIMIZATION USING GENETIC ALGORITHM
# Classifier: MLP Neural Network
# Objective: Minimize 1 - Validation Macro-F1
# ============================================================

import json
import random
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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

OUTPUT_DIR = ROOT / "results" / "ga_hyperparameter_optimization"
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

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("=" * 65)
print("TASK 9 - GENETIC ALGORITHM HYPERPARAMETER OPTIMIZATION")
print("=" * 65)


# ============================================================
# 2. LOAD DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()

X_val = val_df[FEATURES].copy()
y_val = val_df[TARGET].copy()

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# ============================================================
# 3. SEARCH SPACE
# ============================================================

ARCHITECTURES = [
    (32,),
    (64, 32),
    (128, 64),
    (64, 32, 16),
    (128, 64, 32),
]

ACTIVATIONS = ["relu", "tanh"]
BATCH_SIZES = [32, 64, 128]


def decode_individual(individual):

    return {
        "hidden_layer_sizes": ARCHITECTURES[individual[0]],
        "activation": ACTIVATIONS[individual[1]],
        "learning_rate_init": 10 ** individual[2],
        "alpha": 10 ** individual[3],
        "batch_size": BATCH_SIZES[individual[4]],
    }


def create_random_individual():

    return [
        random.randint(0, 4),
        random.randint(0, 1),
        random.randint(-4, -2),
        random.randint(-4, -2),
        random.randint(0, 2),
    ]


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
# 5. FITNESS EVALUATION
# ============================================================

evaluation_records = []
evaluation_cache = {}


def evaluate_individual(individual):

    key = tuple(individual)

    # Reuse an existing evaluation if the same solution appears again.
    if key in evaluation_cache:
        return evaluation_cache[key]

    params = decode_individual(individual)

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
        print("Evaluation failed:", error)
        macro_f1 = 0.0
        cost = 1.0

    record = {
        "evaluation": len(evaluation_records) + 1,
        "hidden_layer_sizes": str(params["hidden_layer_sizes"]),
        "activation": params["activation"],
        "learning_rate_init": params["learning_rate_init"],
        "alpha": params["alpha"],
        "batch_size": params["batch_size"],
        "validation_macro_f1": macro_f1,
        "objective_value": cost,
    }

    evaluation_records.append(record)
    evaluation_cache[key] = cost

    print(
        f"Evaluation {record['evaluation']:03d} | "
        f"Macro-F1: {macro_f1:.6f} | "
        f"Cost: {cost:.6f}"
    )

    return cost


# ============================================================
# 6. GENETIC ALGORITHM OPERATORS
# ============================================================

def tournament_selection(population, fitness_values, k=3):

    candidates = random.sample(
        range(len(population)),
        k=min(k, len(population)),
    )

    winner = min(
        candidates,
        key=lambda index: fitness_values[index],
    )

    return population[winner].copy()


def crossover(parent1, parent2):

    if random.random() > 0.8:
        return parent1.copy(), parent2.copy()

    point = random.randint(1, len(parent1) - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2


def mutation(individual):

    mutation_probability = 0.15

    for index in range(len(individual)):

        if random.random() < mutation_probability:

            if index == 0:
                individual[index] = random.randint(0, 4)

            elif index == 1:
                individual[index] = random.randint(0, 1)

            elif index in [2, 3]:
                individual[index] = random.randint(-4, -2)

            elif index == 4:
                individual[index] = random.randint(0, 2)

    return individual


# ============================================================
# 7. RUN GENETIC ALGORITHM
# ============================================================

POPULATION_SIZE = 8
GENERATIONS = 10
ELITE_SIZE = 2

population = [
    create_random_individual()
    for _ in range(POPULATION_SIZE)
]

generation_history = []

best_individual = None
best_cost = float("inf")

print("\nStarting Genetic Algorithm...")

for generation in range(GENERATIONS):

    print(f"\nGeneration {generation + 1}/{GENERATIONS}")

    fitness_values = [
        evaluate_individual(individual)
        for individual in population
    ]

    generation_best_index = int(np.argmin(fitness_values))
    generation_best_cost = fitness_values[generation_best_index]

    if generation_best_cost < best_cost:
        best_cost = generation_best_cost
        best_individual = population[generation_best_index].copy()

    generation_history.append({
        "generation": generation + 1,
        "best_objective_value": best_cost,
        "best_macro_f1": 1.0 - best_cost,
        "average_objective_value": float(np.mean(fitness_values)),
    })

    print("Generation best Macro-F1:", 1.0 - generation_best_cost)
    print("Overall best Macro-F1:", 1.0 - best_cost)

    # Elitism: preserve the best individuals.
    sorted_indices = np.argsort(fitness_values)

    new_population = [
        population[index].copy()
        for index in sorted_indices[:ELITE_SIZE]
    ]

    # Generate new offspring.
    while len(new_population) < POPULATION_SIZE:

        parent1 = tournament_selection(population, fitness_values)
        parent2 = tournament_selection(population, fitness_values)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:
            new_population.append(child2)

    population = new_population


# ============================================================
# 8. EXTRACT BEST HYPERPARAMETERS
# ============================================================

best_params = decode_individual(best_individual)

print("\n" + "=" * 65)
print("BEST GA HYPERPARAMETERS")
print("=" * 65)

for name, value in best_params.items():
    print(f"{name}: {value}")

print("\nBest objective value:", best_cost)
print("Best validation Macro-F1:", 1.0 - best_cost)


# ============================================================
# 9. TRAIN FINAL OPTIMIZED MODEL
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
# 10. SAVE RESULTS
# ============================================================

history_df = pd.DataFrame(evaluation_records)

history_df.to_csv(
    OUTPUT_DIR / "ga_history.csv",
    index=False,
)

pd.DataFrame(generation_history).to_csv(
    OUTPUT_DIR / "ga_generation_history.csv",
    index=False,
)

best_information = {
    "optimization_algorithm": "Genetic Algorithm (GA)",
    "classifier": "MLP Neural Network",
    "objective": "Minimize 1 - Validation Macro-F1",
    "best_hyperparameters": {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in best_params.items()
    },
    "best_objective_value": float(best_cost),
    "validation_macro_f1": float(best_macro_f1),
    "validation_accuracy": float(best_accuracy),
    "population_size": POPULATION_SIZE,
    "generations": GENERATIONS,
    "unique_model_evaluations": len(evaluation_records),
    "random_state": RANDOM_STATE,
}

with open(
    OUTPUT_DIR / "best_ga_hyperparameters.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(best_information, file, indent=4)

joblib.dump(
    best_pipeline,
    OUTPUT_DIR / "best_ga_optimized_mlp.joblib",
)

pd.DataFrame(
    [{
        "model": "MLP - GA Optimized",
        "validation_accuracy": best_accuracy,
        "validation_macro_f1": best_macro_f1,
        "objective_value": 1.0 - best_macro_f1,
    }]
).to_csv(
    OUTPUT_DIR / "ga_optimization_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("GA OPTIMIZATION COMPLETED")
print("=" * 65)

print("Unique evaluations:", len(evaluation_records))
print("Results saved in:", OUTPUT_DIR)
