
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "feature_selection"

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_X_FILE = RESULTS / "X_train_processed.joblib"
VALIDATION_X_FILE = RESULTS / "X_validation_processed.joblib"

TRAIN_Y_FILE = RESULTS / "y_train.joblib"
VALIDATION_Y_FILE = RESULTS / "y_validation.joblib"

FEATURE_NAMES_FILE = RESULTS / "initial_features.joblib"
PROCESSED_NAMES_FILE = RESULTS / "feature_names.joblib"

CLASSES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

RANDOM_STATE = 42

# Genetic Algorithm settings
POPULATION_SIZE = 16
GENERATIONS = 10
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.80
MUTATION_RATE = 0.08
ELITE_SIZE = 2

# Feature penalty in the fitness function
LAMBDA = 0.01

# Random Forest settings
N_ESTIMATORS = 120
MAX_DEPTH = None
N_JOBS = -1


# ============================================================
# 2. Load prepared data
# ============================================================

def load_data():

    X_train = joblib.load(TRAIN_X_FILE)
    X_validation = joblib.load(VALIDATION_X_FILE)

    y_train = joblib.load(TRAIN_Y_FILE)
    y_validation = joblib.load(VALIDATION_Y_FILE)

    original_features = joblib.load(FEATURE_NAMES_FILE)
    processed_features = joblib.load(PROCESSED_NAMES_FILE)

    if len(original_features) != 11:
        raise ValueError(
            f"Expected 11 original features, found {len(original_features)}"
        )

    if X_train.shape[1] != len(processed_features):
        raise ValueError(
            "Training matrix and processed feature names do not match."
        )

    if X_validation.shape[1] != len(processed_features):
        raise ValueError(
            "Validation matrix and processed feature names do not match."
        )

    if X_train.shape[0] != len(y_train):
        raise ValueError(
            "Training features and labels have different sizes."
        )

    if X_validation.shape[0] != len(y_validation):
        raise ValueError(
            "Validation features and labels have different sizes."
        )

    return (
        X_train,
        X_validation,
        np.asarray(y_train),
        np.asarray(y_validation),
        original_features,
        processed_features,
    )


# ============================================================
# 3. Map original features to processed columns
# ============================================================

def build_feature_mapping(original_features, processed_features):

    mapping = {}

    for feature in original_features:

        matching_columns = []

        numeric_name = f"num__{feature}"
        categorical_prefix = f"cat__{feature}_"

        for index, processed_name in enumerate(processed_features):

            if (
                processed_name == numeric_name
                or processed_name.startswith(categorical_prefix)
            ):
                matching_columns.append(index)

        if not matching_columns:
            raise ValueError(
                f"No processed columns found for original feature: {feature}"
            )

        mapping[feature] = matching_columns

    return mapping


def get_selected_columns(chromosome, original_features, feature_mapping):

    selected_columns = []

    for bit, feature in zip(chromosome, original_features):

        if bit == 1:
            selected_columns.extend(feature_mapping[feature])

    return selected_columns


# ============================================================
# 4. Fitness function
# ============================================================

def create_classifier():

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


def evaluate_chromosome(
    chromosome,
    X_train,
    X_validation,
    y_train,
    y_validation,
    original_features,
    feature_mapping,
):

    selected_count = int(np.sum(chromosome))

    if selected_count == 0:
        return -1.0, 0.0

    selected_columns = get_selected_columns(
        chromosome,
        original_features,
        feature_mapping,
    )

    X_train_selected = X_train[:, selected_columns]
    X_validation_selected = X_validation[:, selected_columns]

    model = create_classifier()

    model.fit(X_train_selected, y_train)

    predictions = model.predict(X_validation_selected)

    macro_f1 = f1_score(
        y_validation,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    fitness = (
        macro_f1
        - LAMBDA * selected_count / len(original_features)
    )

    return fitness, macro_f1


# ============================================================
# 5. Genetic Algorithm operations
# ============================================================

def create_initial_population(rng, number_of_features):

    population = []

    for _ in range(POPULATION_SIZE):

        chromosome = rng.integers(
            0,
            2,
            size=number_of_features,
        )

        if chromosome.sum() == 0:
            chromosome[rng.integers(0, number_of_features)] = 1

        population.append(chromosome)

    return population


def tournament_selection(population, fitness_scores, rng):

    candidates = rng.choice(
        len(population),
        size=TOURNAMENT_SIZE,
        replace=False,
    )

    winner = max(
        candidates,
        key=lambda index: fitness_scores[index],
    )

    return population[winner].copy()


def crossover(parent1, parent2, rng):

    if rng.random() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()

    point = rng.integers(1, len(parent1))

    child1 = np.concatenate([
        parent1[:point],
        parent2[point:],
    ])

    child2 = np.concatenate([
        parent2[:point],
        parent1[point:],
    ])

    return child1, child2


def mutation(chromosome, rng):

    mutated = chromosome.copy()

    for index in range(len(mutated)):

        if rng.random() < MUTATION_RATE:
            mutated[index] = 1 - mutated[index]

    if mutated.sum() == 0:
        mutated[rng.integers(0, len(mutated))] = 1

    return mutated


# ============================================================
# 6. Main Genetic Algorithm
# ============================================================

def main():

    print("=" * 70)
    print("GENETIC ALGORITHM - FEATURE SELECTION")
    print("=" * 70)

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        original_features,
        processed_features,
    ) = load_data()

    feature_mapping = build_feature_mapping(
        original_features,
        processed_features,
    )

    print("\nDataset information:")
    print(f"Training records:       {X_train.shape[0]}")
    print(f"Validation records:     {X_validation.shape[0]}")
    print(f"Original features:      {len(original_features)}")
    print(f"Processed columns:      {X_train.shape[1]}")

    print("\nOriginal features:")

    for feature in original_features:
        print(
            f"- {feature}: "
            f"{len(feature_mapping[feature])} processed columns"
        )

    rng = np.random.default_rng(RANDOM_STATE)

    population = create_initial_population(
        rng,
        len(original_features),
    )

    fitness_cache = {}

    def evaluate_population(current_population):

        fitness_scores = []
        f1_scores = []

        for chromosome in current_population:

            key = tuple(chromosome.tolist())

            if key not in fitness_cache:

                fitness, macro_f1 = evaluate_chromosome(
                    chromosome,
                    X_train,
                    X_validation,
                    y_train,
                    y_validation,
                    original_features,
                    feature_mapping,
                )

                fitness_cache[key] = (fitness, macro_f1)

            fitness, macro_f1 = fitness_cache[key]

            fitness_scores.append(fitness)
            f1_scores.append(macro_f1)

        return fitness_scores, f1_scores

    history_rows = []

    # --------------------------------------------------------
    # Genetic Algorithm generations
    # --------------------------------------------------------

    for generation in range(GENERATIONS):

        fitness_scores, f1_scores = evaluate_population(population)

        best_index = int(np.argmax(fitness_scores))

        generation_best = population[best_index].copy()

        best_fitness = fitness_scores[best_index]
        best_f1 = f1_scores[best_index]

        average_fitness = float(np.mean(fitness_scores))

        selected_count = int(generation_best.sum())

        history_rows.append({
            "generation": generation + 1,
            "best_fitness": best_fitness,
            "best_validation_macro_f1": best_f1,
            "average_fitness": average_fitness,
            "selected_features": selected_count,
        })

        print(f"\nGeneration {generation + 1}/{GENERATIONS}")
        print(f"Best fitness:       {best_fitness:.5f}")
        print(f"Validation Macro F1:{best_f1:.5f}")
        print(f"Selected features:  {selected_count}")

        # Elitism
        sorted_indices = np.argsort(fitness_scores)[::-1]

        new_population = [
            population[index].copy()
            for index in sorted_indices[:ELITE_SIZE]
        ]

        # Selection, crossover, and mutation
        while len(new_population) < POPULATION_SIZE:

            parent1 = tournament_selection(
                population,
                fitness_scores,
                rng,
            )

            parent2 = tournament_selection(
                population,
                fitness_scores,
                rng,
            )

            child1, child2 = crossover(
                parent1,
                parent2,
                rng,
            )

            child1 = mutation(child1, rng)
            child2 = mutation(child2, rng)

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

    # --------------------------------------------------------
    # Evaluate final population and record it
    # --------------------------------------------------------

    final_fitness, final_f1 = evaluate_population(population)

    best_index = int(np.argmax(final_fitness))

    best_chromosome = population[best_index].copy()

    best_fitness = final_fitness[best_index]
    best_macro_f1 = final_f1[best_index]

    final_selected_count = int(best_chromosome.sum())

    # Record the final population as generation 11.
    history_rows.append({
        "generation": GENERATIONS + 1,
        "best_fitness": best_fitness,
        "best_validation_macro_f1": best_macro_f1,
        "average_fitness": float(np.mean(final_fitness)),
        "selected_features": final_selected_count,
    })

    selected_features = [
        feature
        for bit, feature in zip(best_chromosome, original_features)
        if bit == 1
    ]

    selected_columns = get_selected_columns(
        best_chromosome,
        original_features,
        feature_mapping,
    )

    # --------------------------------------------------------
    # Evaluate full feature baseline on validation
    # --------------------------------------------------------

    baseline_chromosome = np.ones(
        len(original_features),
        dtype=int,
    )

    baseline_fitness, baseline_f1 = evaluate_chromosome(
        baseline_chromosome,
        X_train,
        X_validation,
        y_train,
        y_validation,
        original_features,
        feature_mapping,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    history = pd.DataFrame(history_rows)

    history.to_csv(
        OUTPUT / "ga_generation_history.csv",
        index=False,
    )

    selected_df = pd.DataFrame({
        "feature": original_features,
        "selected": best_chromosome,
    })

    selected_df.to_csv(
        OUTPUT / "selected_features.csv",
        index=False,
    )

    joblib.dump(
        selected_features,
        OUTPUT / "selected_features.joblib",
    )

    joblib.dump(
        selected_columns,
        OUTPUT / "selected_processed_columns.joblib",
    )

    joblib.dump(
        best_chromosome,
        OUTPUT / "best_chromosome.joblib",
    )

    results = pd.DataFrame([
        {
            "model": "All features",
            "number_of_features": len(original_features),
            "validation_macro_f1": baseline_f1,
            "fitness": baseline_fitness,
        },
        {
            "model": "GA selected features",
            "number_of_features": len(selected_features),
            "validation_macro_f1": best_macro_f1,
            "fitness": best_fitness,
        },
    ])

    results.to_csv(
        OUTPUT / "ga_validation_results.csv",
        index=False,
    )

    settings = {
        "algorithm": "Genetic Algorithm",
        "population_size": POPULATION_SIZE,
        "generations": GENERATIONS,
        "tournament_size": TOURNAMENT_SIZE,
        "crossover_rate": CROSSOVER_RATE,
        "mutation_rate": MUTATION_RATE,
        "elite_size": ELITE_SIZE,
        "lambda_penalty": LAMBDA,
        "random_state": RANDOM_STATE,
        "classifier": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "fitness_metric": (
            "Macro F1 - lambda * selected_features / total_features"
        ),
        "validation_metric": "Macro F1",
        "selected_features": selected_features,
        "best_chromosome": best_chromosome.tolist(),
    }

    joblib.dump(
        settings,
        OUTPUT / "ga_settings.joblib",
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("GENETIC ALGORITHM COMPLETED")
    print("=" * 70)

    print("\nBest chromosome:")
    print(best_chromosome.tolist())

    print("\nSelected original features:")

    for feature in selected_features:
        print(f"- {feature}")

    print(f"\nSelected feature count: {len(selected_features)}")
    print(f"Processed columns selected: {len(selected_columns)}")

    print(f"\nBest validation Macro F1: {best_macro_f1:.5f}")
    print(f"Best fitness:             {best_fitness:.5f}")

    print("\nFull feature baseline:")
    print(f"Validation Macro F1: {baseline_f1:.5f}")

    print("\nValidation comparison:")
    print(results.to_string(index=False))

    print(f"\nResults saved in:\n{OUTPUT}")

    print("\nFinal test data was not loaded or used.")


if __name__ == "__main__":
    main()
