
from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
FEATURE_SELECTION_DIR = RESULTS / "feature_selection"

INPUT_FILES = {
    "train": RESULTS / "train_original.csv",
    "validation": RESULTS / "validation_original.csv",
    "test": RESULTS / "test_original.csv",
}

SELECTED_FEATURES_FILE = (
    FEATURE_SELECTION_DIR / "selected_features.joblib"
)

TARGET = "base_severity"

OUTPUT_DIR = FEATURE_SELECTION_DIR / "selected_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Feature descriptions and scientific justification
# ============================================================

FEATURE_DESCRIPTIONS = {
    "attack_vector": {
        "description": (
            "Describes how an attacker can access or exploit "
            "the vulnerability."
        ),
        "justification": (
            "Represents the accessibility and attack path of a "
            "vulnerability, which is relevant to severity assessment."
        ),
    },

    "attack_complexity": {
        "description": (
            "Describes the conditions beyond the attacker's control "
            "that affect exploitation difficulty."
        ),
        "justification": (
            "Captures the difficulty of exploiting a vulnerability "
            "and provides information relevant to its severity."
        ),
    },

    "privileges_required": {
        "description": (
            "Indicates the privileges an attacker must have "
            "before exploiting the vulnerability."
        ),
        "justification": (
            "Represents the access requirements for exploitation "
            "and helps characterize vulnerability risk."
        ),
    },

    "user_interaction": {
        "description": (
            "Indicates whether another user's interaction is "
            "required for exploitation."
        ),
        "justification": (
            "Captures whether exploitation depends on user action, "
            "which is relevant to vulnerability exploitability."
        ),
    },

    "scope": {
        "description": (
            "Describes whether exploitation can affect resources "
            "beyond the vulnerable component's security authority."
        ),
        "justification": (
            "Provides information about the potential reach and "
            "impact of a vulnerability."
        ),
    },

    "confidentiality_impact": {
        "description": (
            "Describes the potential impact on the confidentiality "
            "of information."
        ),
        "justification": (
            "Represents the potential exposure of sensitive "
            "information caused by a vulnerability."
        ),
    },

    "integrity_impact": {
        "description": (
            "Describes the potential impact on the integrity "
            "of information or resources."
        ),
        "justification": (
            "Captures the potential for unauthorized modification "
            "of information or resources."
        ),
    },

    "availability_impact": {
        "description": (
            "Describes the potential impact on the availability "
            "of systems or resources."
        ),
        "justification": (
            "Represents the potential disruption of systems "
            "or services caused by a vulnerability."
        ),
    },
}


# ============================================================
# 3. Load selected features
# ============================================================

def load_selected_features():

    if not SELECTED_FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Selected features file not found: "
            f"{SELECTED_FEATURES_FILE}"
        )

    selected_features = joblib.load(
        SELECTED_FEATURES_FILE
    )

    if not selected_features:
        raise ValueError(
            "The selected feature list is empty."
        )

    if len(selected_features) != len(set(selected_features)):
        raise ValueError(
            "Duplicate features found in selected features."
        )

    expected_features = set(FEATURE_DESCRIPTIONS)

    unknown_features = (
        set(selected_features) - expected_features
    )

    if unknown_features:
        raise ValueError(
            f"Unexpected selected features: {unknown_features}"
        )

    print("\nSelected features loaded:")

    for feature in selected_features:
        print(f"- {feature}")

    print(
        f"\nTotal selected features: {len(selected_features)}"
    )

    return selected_features


# ============================================================
# 4. Create selected datasets
# ============================================================

def create_selected_datasets(selected_features):

    required_columns = selected_features + [TARGET]

    summary_rows = []

    for split_name, input_file in INPUT_FILES.items():

        print("\n" + "=" * 65)
        print(f"PROCESSING {split_name.upper()} DATASET")
        print("=" * 65)

        if not input_file.exists():
            raise FileNotFoundError(
                f"Input dataset not found: {input_file}"
            )

        original_df = pd.read_csv(input_file)

        # Check required columns.
        missing_columns = [
            column
            for column in required_columns
            if column not in original_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {split_name}: "
                f"{missing_columns}"
            )

        # Select original features and original target.
        # No imputation, deletion, or label modification.
        selected_df = original_df[
            required_columns
        ].copy()

        # Count missing values without modifying the data.
        missing_feature_values = int(
            selected_df[selected_features]
            .isnull()
            .sum()
            .sum()
        )

        missing_target_values = int(
            selected_df[TARGET].isnull().sum()
        )

        # Save selected dataset exactly as extracted.
        output_file = (
            OUTPUT_DIR / f"{split_name}_selected.csv"
        )

        selected_df.to_csv(
            output_file,
            index=False,
        )

        # Original target distribution.
        class_counts = (
            selected_df[TARGET]
            .value_counts(dropna=False)
        )

        summary_row = {
            "dataset": split_name,
            "records": len(selected_df),
            "number_of_features": len(selected_features),
            "target_column": TARGET,
            "missing_feature_values": missing_feature_values,
            "missing_target_values": missing_target_values,
        }

        for class_name in [
            "LOW",
            "MEDIUM",
            "HIGH",
            "CRITICAL",
        ]:
            summary_row[f"class_{class_name}"] = int(
                class_counts.get(class_name, 0)
            )

        summary_rows.append(summary_row)

        print(f"Original records: {len(original_df)}")
        print(f"Selected records: {len(selected_df)}")
        print(f"Selected features: {len(selected_features)}")
        print(f"Target column: {TARGET}")

        print(
            f"Missing feature values preserved: "
            f"{missing_feature_values}"
        )

        print(
            f"Missing target values: "
            f"{missing_target_values}"
        )

        print(f"Saved to: {output_file}")

        print("\nOriginal target class distribution:")
        print(class_counts.sort_index())

    return summary_rows


# ============================================================
# 5. Create feature justification report
# ============================================================

def create_feature_justification(selected_features):

    rows = []

    for feature in selected_features:

        information = FEATURE_DESCRIPTIONS[feature]

        rows.append({
            "feature": feature,
            "description": information["description"],
            "scientific_justification": (
                information["justification"]
            ),
            "selection_method": "Genetic Algorithm",
        })

    report = pd.DataFrame(rows)

    output_file = (
        OUTPUT_DIR / "selected_feature_justification.csv"
    )

    report.to_csv(
        output_file,
        index=False,
    )

    print(
        f"\nFeature justification saved to: {output_file}"
    )


# ============================================================
# 6. Save dataset summary
# ============================================================

def save_dataset_summary(summary_rows):

    summary = pd.DataFrame(summary_rows)

    output_file = (
        OUTPUT_DIR / "selected_dataset_summary.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
    )

    print(
        f"Dataset summary saved to: {output_file}"
    )


# ============================================================
# 7. Main
# ============================================================

def main():

    print("=" * 65)
    print("TASK 7 - SELECTED DATASET CREATION")
    print("=" * 65)

    selected_features = load_selected_features()

    summary_rows = create_selected_datasets(
        selected_features
    )

    create_feature_justification(
        selected_features
    )

    save_dataset_summary(
        summary_rows
    )

    print("\n" + "=" * 65)
    print("TASK 7 COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(
        f"\nSelected features: {len(selected_features)}"
    )

    print(f"Target column: {TARGET}")

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"- {file.name}")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print(
        "\nOriginal target labels were preserved. "
        "Missing values were not modified. "
        "The test dataset was not used for feature selection."
    )


if __name__ == "__main__":
    main()
