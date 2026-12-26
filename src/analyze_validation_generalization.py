
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
PREDICTIONS_FILE = (
    ROOT
    / "results"
    / "missing_values_comparison"
    / "unknown"
    / "mlp_neural_network_predictions.csv"
)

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


def main():
    train = pd.read_csv(DATA_DIR / "train_selected.csv")
    validation = pd.read_csv(DATA_DIR / "validation_selected.csv")
    predictions = pd.read_csv(PREDICTIONS_FILE)

    if len(validation) != len(predictions):
        raise ValueError(
            "Validation and predictions have different row counts."
        )

    # Identify feature combinations previously seen in training.
    train_combinations = set(
        map(
            tuple,
            train[FEATURES].fillna("__MISSING__").to_numpy(),
        )
    )

    validation_combinations = list(
        map(
            tuple,
            validation[FEATURES].fillna("__MISSING__").to_numpy(),
        )
    )

    seen_mask = pd.Series(
        [combination in train_combinations
         for combination in validation_combinations]
    )

    # Check that prediction labels match validation labels.
    if not (
        predictions["true_label"].astype(str).reset_index(drop=True)
        == validation["base_severity"].astype(str).reset_index(drop=True)
    ).all():
        raise ValueError(
            "Prediction order does not match validation row order."
        )

    results = []

    for group_name, mask in [
        ("Seen combinations", seen_mask),
        ("New combinations", ~seen_mask),
    ]:
        subset = predictions.loc[mask].copy()

        if subset.empty:
            continue

        y_true = subset["true_label"]
        y_pred = subset["predicted_label"]

        results.append({
            "group": group_name,
            "records": len(subset),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "weighted_f1": f1_score(
                y_true, y_pred, average="weighted", zero_division=0
            ),
        })

        print(f"\n{'=' * 55}")
        print(group_name)
        print(f"{'=' * 55}")
        print("Records:", len(subset))
        print(
            classification_report(
                y_true, y_pred, zero_division=0
            )
        )

    output = pd.DataFrame(results)

    output_dir = ROOT / "results" / "missing_values_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    output.to_csv(
        output_dir / "validation_seen_vs_new_combinations.csv",
        index=False,
    )

    print("\nSUMMARY")
    print(output.to_string(index=False))
    print("\nSaved: validation_seen_vs_new_combinations.csv")


if __name__ == "__main__":
    main()
