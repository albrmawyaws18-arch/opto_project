import pandas as pd

from pathlib import Path

ROOT = Path("results/task_11_evaluation/datasets")

train = pd.read_csv(
    ROOT / "emerging_class_train.csv"
)

test = pd.read_csv(
    ROOT / "emerging_class_test.csv"
)

features = [
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact",
]

known_combinations = set(
    map(
        tuple,
        train[features].fillna("Unknown").astype(str).to_numpy()
    )
)

test_combinations = list(
    map(
        tuple,
        test[features].fillna("Unknown").astype(str).to_numpy()
    )
)

seen = pd.Series([
    combo in known_combinations
    for combo in test_combinations
])

print("Combination familiarity by class:")
print(
    pd.DataFrame({
        "true_class": test["base_severity"],
        "seen_in_training": seen,
    })
    .groupby("true_class")["seen_in_training"]
    .agg(["count", "sum", "mean"])
)

print("\nUnseen combinations by class:")
print(
    pd.DataFrame({
        "true_class": test["base_severity"],
        "unseen": ~seen,
    })
    .groupby("true_class")["unseen"]
    .sum()
)