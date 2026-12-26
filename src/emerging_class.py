
from pathlib import Path

import pandas as pd


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "shift_scenarios" / "emerging_class"

TRAIN_FILE = RESULTS / "train_original.csv"
VALIDATION_FILE = RESULTS / "validation_original.csv"
TEST_FILE = RESULTS / "test_original.csv"

TARGET = "base_severity"

EMERGING_CLASS = "LOW"


# ============================================================
# Load original datasets
# ============================================================

def load_data():

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    test = pd.read_csv(TEST_FILE)

    for name, data in [
        ("training", train),
        ("validation", validation),
        ("test", test),
    ]:

        if TARGET not in data.columns:
            raise ValueError(
                f"Target column '{TARGET}' missing in {name} dataset."
            )

    return train, validation, test


# ============================================================
# Prepare emerging class scenario
# ============================================================

def prepare_scenario(train, validation, test):

    # Exclude the emerging class from initial training.
    initial_train = train[
        train[TARGET] != EMERGING_CLASS
    ].copy()

    # Keep the original validation and test records.
    new_validation = validation.copy()
    new_test = test.copy()

    # Mark records belonging to the emerging class.
    new_validation["is_unknown"] = (
        new_validation[TARGET] == EMERGING_CLASS
    )

    new_test["is_unknown"] = (
        new_test[TARGET] == EMERGING_CLASS
    )

    # Preserve the original labels for later evaluation.
    new_validation["true_label"] = new_validation[TARGET]
    new_test["true_label"] = new_test[TARGET]

    return initial_train, new_validation, new_test


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    train, validation, test = load_data()

    print("=" * 65)
    print("EMERGING CLASS ANALYSIS")
    print("=" * 65)

    print("\nOriginal dataset sizes:")
    print(f"Training:   {train.shape}")
    print(f"Validation: {validation.shape}")
    print(f"Test:       {test.shape}")

    initial_train, new_validation, new_test = prepare_scenario(
        train,
        validation,
        test,
    )

    # Verify that the emerging class is absent from initial training.
    if (initial_train[TARGET] == EMERGING_CLASS).any():
        raise ValueError(
            "Emerging class was not completely excluded from training."
        )

    if not (new_validation["is_unknown"] == (
        new_validation[TARGET] == EMERGING_CLASS
    )).all():
        raise ValueError("Validation unknown-class markers are incorrect.")

    if not (new_test["is_unknown"] == (
        new_test[TARGET] == EMERGING_CLASS
    )).all():
        raise ValueError("Test unknown-class markers are incorrect.")

    # Save scenario datasets.
    initial_train.to_csv(
        OUTPUT / "initial_train_without_emerging_class.csv",
        index=False,
    )

    new_validation.to_csv(
        OUTPUT / "validation_with_emerging_class.csv",
        index=False,
    )

    new_test.to_csv(
        OUTPUT / "test_with_emerging_class.csv",
        index=False,
    )

    # Class distribution report.
    distribution_rows = []

    datasets = {
        "original_train": train,
        "initial_train": initial_train,
        "validation": new_validation,
        "test": new_test,
    }

    for dataset_name, data in datasets.items():

        counts = data[TARGET].value_counts()

        for class_name, count in counts.items():

            distribution_rows.append({
                "dataset": dataset_name,
                "class": class_name,
                "count": int(count),
                "percentage": count / len(data) * 100,
            })

    distribution_report = pd.DataFrame(distribution_rows)

    distribution_report.to_csv(
        OUTPUT / "class_distribution_report.csv",
        index=False,
    )

    # Summary.
    summary = pd.DataFrame([
        {
            "dataset": "original_train",
            "total_records": len(train),
            "emerging_class_records": int(
                (train[TARGET] == EMERGING_CLASS).sum()
            ),
        },
        {
            "dataset": "initial_train",
            "total_records": len(initial_train),
            "emerging_class_records": int(
                (initial_train[TARGET] == EMERGING_CLASS).sum()
            ),
        },
        {
            "dataset": "validation",
            "total_records": len(new_validation),
            "emerging_class_records": int(
                new_validation["is_unknown"].sum()
            ),
        },
        {
            "dataset": "test",
            "total_records": len(new_test),
            "emerging_class_records": int(
                new_test["is_unknown"].sum()
            ),
        },
    ])

    summary.to_csv(
        OUTPUT / "emerging_class_summary.csv",
        index=False,
    )

    # Print results.
    print(f"\nEmerging class: {EMERGING_CLASS}")

    print("\nPrepared dataset sizes:")
    print(f"Initial training: {initial_train.shape}")
    print(f"Validation:       {new_validation.shape}")
    print(f"Test:             {new_test.shape}")

    print("\nEmerging class records:")
    print(
        f"Original training: "
        f"{(train[TARGET] == EMERGING_CLASS).sum()}"
    )
    print(
        f"Initial training:  "
        f"{(initial_train[TARGET] == EMERGING_CLASS).sum()}"
    )
    print(
        f"Validation:        {new_validation['is_unknown'].sum()}"
    )
    print(
        f"Test:              {new_test['is_unknown'].sum()}"
    )

    print("\nClass distribution:")
    print(distribution_report.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nOriginal datasets were not modified.")
    print(
        "\nNote: is_unknown is a ground-truth evaluation marker, "
        "not a model prediction."
    )


if __name__ == "__main__":
    main()
