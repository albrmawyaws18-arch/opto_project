
# ============================================================
# TASK 9: GENETIC ALGORITHM - 80 UNIQUE EVALUATIONS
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

DATA_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"

OUTPUT_DIR = ROOT / "results" / "ga_hyperparameter_optimization_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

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

print("=" * 65)
print("GENETIC ALGORITHM - 80 UNIQUE EVALUATIONS")
print("=" * 65)


# ============================================================
# 2. LOAD DATA
# ============================================================

train_df = pd.read_csv(DATA_DIR / "train_selected.csv")
val_df = pd.read_csv(DATA_DIR / "validation_selected.csv")

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()

X_val = val_df[FEATURES].copy()
y_val = val_df[TARGET].copy()

print("Training shape:", X_train.shape)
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

POPULATION_SIZE = 8
GENERATIONS = 10
ELITE_SIZE = 2
MAX_UNIQUE_EVALUATIONS = 80

MUTATION_RATE = 0.15
CROSSOVER_RATE = 0.80


def create_random_individual():
    return [
        random.randint(0, 4),
        random.randint(0, 1),
        random.randint(-4, -2),
        random.randint(-4, -2),
        random.randint(0, 2),
    ]


def decode_individual(individual):
    return {
        "hidden_layer_sizes": ARCHITECTURES[individual[0]],
        "activation": ACTIVATIONS[individual[1]],
        "learning_rate_init": 10 ** individual[2],
        "alpha": 10 ** individual[3],
        "batch_size": BATCH_SIZES[individual[4]],
    }


def individual_key(individual):
    return tuple(individual)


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
# 5. EVALUATION
# ============================================================

evaluation_records = []
evaluated_solutions = set()


def evaluate_individual(individual):

    key = individual_key(individual)

    if key in evaluated_solutions:
        raise ValueError("Duplicate individual reached evaluation.")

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
        raise RuntimeError(
            f"Model evaluation failed for {params}"
        ) from error

    evaluated_solutions.add(key)

    record = {
        "evaluation": len(evaluation_records) + 1,
        "individual": str(key),
        "hidden_layer_sizes": str(params["hidden_layer_sizes"]),
        "activation": params["activation"],
        "learning_rate_init": params["learning_rate_init"],
        "alpha": params["alpha"],
        "batch_size": params["batch_size"],
        "validation_macro_f1": macro_f1,
        "objective_value": cost,
    }

    evaluation_records.append(record)

    print(
        f"Evaluation {record['evaluation']:03d}/80 | "
        f"Macro-F1: {macro_f1:.6f} | "
        f"Cost: {cost:.6f}"
    )

    return cost


# ============================================================
# 6. CREATE UNIQUE POPULATION
# ============================================================

def create_unique_population(size):

    population = []
    local_keys = set()

    while len(population) < size:

        candidate = create_random_individual()
        key = individual_key(candidate)

        if key in local_keys or key in evaluated_solutions:
            continue

        local_keys.add(key)
        population.append(candidate)

    return population


# ============================================================
# 7. GA OPERATORS
# ============================================================

def tournament_selection(population, fitness_values, k=3):

    candidates = random.sample(
        range(len(population)),
        min(k, len(population)),
    )

    winner = min(
        candidates,
        key=lambda index: fitness_values[index],
    )

    return population[winner].copy()


def crossover(parent1, parent2):

    if random.random() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()

    point = random.randint(1, len(parent1) - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2


def mutation(individual):

    individual = individual.copy()

    for index in range(len(individual)):

        if random.random() < MUTATION_RATE:

            if index == 0:
                individual[index] = random.randint(0, 4)

            elif index == 1:
                individual[index] = random.randint(0, 1)

            elif index in [2, 3]:
                individual[index] = random.randint(-4, -2)

            elif index == 4:
                individual[index] = random.randint(0, 2)

    return individual


def create_new_unique_child(parent1, parent2):

    # Try crossover and mutation first.
    for _ in range(100):

        child1, child2 = crossover(parent1, parent2)

        for child in [child1, child2]:

            child = mutation(child)
            key = individual_key(child)

            if key not in evaluated_solutions:
                return child

    # If repeated solutions persist, generate a fresh random solution.
    while True:

        child = create_random_individual()

        if individual_key(child) not in evaluated_solutions:
            return child


# ============================================================
# 8. RUN GENETIC ALGORITHM
# ============================================================

population = create_unique_population(POPULATION_SIZE)

generation_history = []

best_individual = None
best_cost = float("inf")

generation = 0

print("\nStarting Genetic Algorithm...")

while len(evaluation_records) < MAX_UNIQUE_EVALUATIONS:

    generation += 1

    print(f"\nGeneration {generation}")

    # Evaluate only individuals that have not been evaluated before.
    current_population = []
    current_fitness = []

    for individual in population:

        if len(evaluation_records) >= MAX_UNIQUE_EVALUATIONS:
            break

        if individual_key(individual) in evaluated_solutions:
            continue

        fitness = evaluate_individual(individual)

        current_population.append(individual)
        current_fitness.append(fitness)

        if fitness < best_cost:
            best_cost = fitness
            best_individual = individual.copy()

    if not current_population:
        break

    generation_best = min(current_fitness)

    generation_history.append({
        "generation": generation,
        "evaluations_completed": len(evaluation_records),
        "generation_best_cost": generation_best,
        "overall_best_cost": best_cost,
        "overall_best_macro_f1": 1.0 - best_cost,
    })

    print("Generation best Macro-F1:", 1.0 - generation_best)
    print("Overall best Macro-F1:", 1.0 - best_cost)
    print("Unique evaluations:", len(evaluation_records))

    if len(evaluation_records) >= MAX_UNIQUE_EVALUATIONS:
        break

    # Elitism from the current evaluated population.
    sorted_indices = np.argsort(current_fitness)

    new_population = [
        current_population[index].copy()
        for index in sorted_indices[:min(ELITE_SIZE, len(current_population))]
    ]

    # Generate new, unevaluated offspring.
    while (
        len(new_population) < POPULATION_SIZE
        and len(evaluated_solutions) + len(new_population) < 1000
    ):

        parent1 = tournament_selection(
            current_population,
            current_fitness,
        )

        parent2 = tournament_selection(
            current_population,
            current_fitness,
        )

        child = create_new_unique_child(parent1, parent2)

        # Keep population members unique.
        existing_population_keys = {
            individual_key(item) for item in new_population
        }

        if (
            individual_key(child) not in existing_population_keys
            and individual_key(child) not in evaluated_solutions
        ):
            new_population.append(child)

        if len(new_population) == 0:
            break

    # Fill remaining population slots with fresh unique candidates.
    while len(new_population) < POPULATION_SIZE:

        candidate = create_random_individual()

        if (
            individual_key(candidate) not in evaluated_solutions
            and individual_key(candidate) not in {
                individual_key(item) for item in new_population
            }
        ):
            new_population.append(candidate)

    population = new_population


# ============================================================
# 9. VERIFY EVALUATION COUNT
# ============================================================

assert len(evaluation_records) == MAX_UNIQUE_EVALUATIONS
assert len(evaluated_solutions) == MAX_UNIQUE_EVALUATIONS

print("\nExactly 80 unique evaluations completed.")


# ============================================================
# 10. BEST HYPERPARAMETERS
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
# 11. TRAIN FINAL OPTIMIZED MODEL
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
# 12. SAVE RESULTS
# ============================================================

pd.DataFrame(evaluation_records).to_csv(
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
    "unique_evaluations": len(evaluation_records),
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

pd.DataFrame([{
    "model": "MLP - GA Optimized",
    "validation_accuracy": best_accuracy,
    "validation_macro_f1": best_macro_f1,
    "objective_value": 1.0 - best_macro_f1,
    "unique_evaluations": len(evaluation_records),
}]).to_csv(
    OUTPUT_DIR / "ga_optimization_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("GA OPTIMIZATION COMPLETED")
print("=" * 65)

print("Unique evaluations:", len(evaluation_records))
print("Results saved in:", OUTPUT_DIR)
