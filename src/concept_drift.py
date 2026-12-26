
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "shift_scenarios" / "concept_drift"

TRAIN_FILE = RESULTS / "train_original.csv"
VALIDATION_FILE = RESULTS / "validation_original.csv"
TEST_FILE = RESULTS / "test_original.csv"

TARGET = "base_severity"

DRIFT_RATES = [0.15, 0.30, 0.45]
RANDOM_STATE = 42

CLASSES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

GROUP_FEATURES = [
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
]


# ============================================================
# Helper functions
# ============================================================

def load_data():
    """Load the original training, validation, and test datasets."""

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    test = pd.read_csv(TEST_FILE)

    required_columns = GROUP_FEATURES + [TARGET]

    for name, data in [
        ("training", train),
        ("validation", validation),
        ("test", test),
    ]:
        missing = set(required_columns) - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {name} dataset: {sorted(missing)}"
            )

    # Reset index to use stable positional row selection.
    train = train.reset_index(drop=True)

    return train, validation, test


def add_group_id(data):
    """
    Group records sharing the same attack characteristics.

    Records with identical values for all GROUP_FEATURES
    belong to the same group.
    """

    result = data.copy()

    group_values = (
        result[GROUP_FEATURES]
        .fillna("MISSING")
        .astype(str)
    )

    result["group_id"] = pd.util.hash_pandas_object(
        group_values,
        index=False,
    ).astype(str)

    return result


def change_label(label):
    """
    Synthetic conditional label transformation.

    LOW      -> MEDIUM
    MEDIUM   -> HIGH
    HIGH     -> CRITICAL
    CRITICAL -> HIGH
    """

    mapping = {
        "LOW": "MEDIUM",
        "MEDIUM": "HIGH",
        "HIGH": "CRITICAL",
        "CRITICAL": "HIGH",
    }

    return mapping[label]


def calculate_distribution(data):
    """Calculate class counts and percentages."""

    counts = (
        data[TARGET]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
    )

    percentages = counts / len(data) * 100

    return counts, percentages


def create_group_order(train):
    """
    Create one deterministic random ordering of groups.

    All records from a group are kept together in the ordering.
    Within each group, records are ordered by CVE ID when available.
    """

    rng = np.random.default_rng(RANDOM_STATE)

    group_ids = train["group_id"].drop_duplicates().to_numpy()
    shuffled_groups = rng.permutation(group_ids)

    ordered_positions = []
    group_order_map = {}

    for order, group_id in enumerate(shuffled_groups, start=1):

        group_positions = np.flatnonzero(
            train["group_id"].to_numpy() == group_id
        )

        # Use CVE ID for deterministic ordering within each group.
        if "cve_id" in train.columns:
            cve_values = (
                train.loc[group_positions, "cve_id"]
                .fillna("")
                .astype(str)
                .to_numpy()
            )

            sorting_order = np.argsort(cve_values, kind="stable")
            group_positions = group_positions[sorting_order]

        ordered_positions.extend(group_positions.tolist())
        group_order_map[group_id] = order

    return np.asarray(ordered_positions, dtype=int), group_order_map


def create_group_report(data, group_order_map):
    """Create a report describing changes inside each attack group."""

    group_report = (
        data.groupby("group_id")
        .agg(
            total_records=("group_id", "size"),
            changed_records=("label_changed", "sum"),
        )
        .reset_index()
    )

    # Add the attack characteristics represented by each group.
    group_features = (
        data[["group_id"] + GROUP_FEATURES]
        .drop_duplicates(subset=["group_id"])
    )

    group_report = group_report.merge(
        group_features,
        on="group_id",
        how="left",
    )

    group_report["changed_percentage"] = (
        group_report["changed_records"]
        / group_report["total_records"]
        * 100
    )

    group_report["group_selected"] = (
        group_report["changed_records"] > 0
    )

    group_report["fully_changed_group"] = (
        group_report["changed_records"]
        == group_report["total_records"]
    )

    group_report["group_selection_order"] = (
        group_report["group_id"].map(group_order_map)
    )

    return group_report.sort_values(
        "group_selection_order"
    )


def create_group_label_comparison(data):
    """
    Compare original and new labels within every attack group.

    This report makes it possible to inspect whether records
    with similar attack characteristics received changed labels.
    """

    comparison = (
        data.groupby(
            ["group_id", "original_label", TARGET],
            dropna=False,
        )
        .size()
        .reset_index(name="record_count")
    )

    comparison = comparison.rename(
        columns={TARGET: "new_label"}
    )

    return comparison


# ============================================================
# Main analysis
# ============================================================

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    train, validation, test = load_data()

    print("=" * 70)
    print("CONCEPT DRIFT ANALYSIS")
    print("=" * 70)

    print("\nOriginal dataset sizes:")
    print(f"Training:   {train.shape}")
    print(f"Validation: {validation.shape}")
    print(f"Test:       {test.shape}")

    # --------------------------------------------------------
    # Step 1: Create groups of similar attack records.
    # --------------------------------------------------------

    train = add_group_id(train)

    # Preserve original labels before introducing drift.
    train["original_label"] = train[TARGET].astype(str)

    if not train[TARGET].isin(CLASSES).all():
        raise ValueError(
            "Training data contains labels outside the expected classes."
        )

    group_sizes = (
        train.groupby(
            ["group_id"] + GROUP_FEATURES,
            dropna=False,
        )
        .size()
        .reset_index(name="record_count")
    )

    group_sizes.to_csv(
        OUTPUT / "attack_group_sizes.csv",
        index=False,
    )

    print("\nSimilar attack groups:")
    print(f"Number of groups: {train['group_id'].nunique()}")

    # --------------------------------------------------------
    # Step 2: Build a common group-based ordering.
    # --------------------------------------------------------

    ordered_positions, group_order_map = create_group_order(train)

    eligible_positions = np.flatnonzero(
        train[TARGET].isin(CLASSES).to_numpy()
    )

    eligible_set = set(eligible_positions.tolist())

    # Keep only eligible records while preserving group ordering.
    ordered_eligible_positions = np.asarray(
        [
            position
            for position in ordered_positions
            if position in eligible_set
        ],
        dtype=int,
    )

    total_eligible = len(ordered_eligible_positions)

    if total_eligible == 0:
        raise ValueError("No eligible training records were found.")

    summary_rows = []
    transition_rows = []

    # --------------------------------------------------------
    # Step 3: Create nested concept drift scenarios.
    # --------------------------------------------------------

    for rate in DRIFT_RATES:

        scenario_name = f"drift_{int(rate * 100)}"
        scenario_dir = OUTPUT / scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)

        drifted_train = train.copy()
        drifted_train["label_changed"] = False

        number_to_change = int(round(total_eligible * rate))

        # Select records in group blocks, not randomly
        # from the complete training dataset.
        selected_positions = ordered_eligible_positions[
            :number_to_change
        ]

        # Apply the transformation only to selected records.
        old_labels = (
            drifted_train.loc[selected_positions, TARGET]
            .astype(str)
        )

        new_labels = old_labels.map(change_label)

        drifted_train.loc[selected_positions, TARGET] = (
            new_labels.to_numpy()
        )

        drifted_train.loc[
            selected_positions, "label_changed"
        ] = True

        # ----------------------------------------------------
        # Step 4: Save scenario datasets.
        # ----------------------------------------------------

        drifted_train.to_csv(
            scenario_dir / "train_with_concept_drift.csv",
            index=False,
        )

        # Validation and test remain unchanged.
        validation.to_csv(
            scenario_dir / "validation_untouched.csv",
            index=False,
        )

        test.to_csv(
            scenario_dir / "test_untouched.csv",
            index=False,
        )

        # ----------------------------------------------------
        # Step 5: Compare class distributions.
        # ----------------------------------------------------

        before_counts, before_percentages = calculate_distribution(
            train
        )

        after_counts, after_percentages = calculate_distribution(
            drifted_train
        )

        for class_name in CLASSES:

            transition_rows.append({
                "scenario": scenario_name,
                "drift_rate": rate,
                "class": class_name,
                "before_count": int(before_counts[class_name]),
                "after_count": int(after_counts[class_name]),
                "before_percentage": before_percentages[class_name],
                "after_percentage": after_percentages[class_name],
                "percentage_change": (
                    after_percentages[class_name]
                    - before_percentages[class_name]
                ),
            })

        # ----------------------------------------------------
        # Step 6: Analyze changes at group level.
        # ----------------------------------------------------

        group_report = create_group_report(
            drifted_train,
            group_order_map,
        )

        group_report.to_csv(
            scenario_dir / "group_drift_report.csv",
            index=False,
        )

        group_comparison = create_group_label_comparison(
            drifted_train
        )

        group_comparison.to_csv(
            scenario_dir / "group_label_comparison.csv",
            index=False,
        )

        # ----------------------------------------------------
        # Step 7: Save label transition counts.
        # ----------------------------------------------------

        transitions = pd.DataFrame({
            "original_label": old_labels.to_numpy(),
            "new_label": new_labels.to_numpy(),
        })

        transition_counts = (
            transitions.groupby(
                ["original_label", "new_label"]
            )
            .size()
            .reset_index(name="record_count")
        )

        transition_counts["drift_rate"] = rate

        transition_counts.to_csv(
            scenario_dir / "label_transitions.csv",
            index=False,
        )

        # ----------------------------------------------------
        # Step 8: Save scenario summary.
        # ----------------------------------------------------

        changed_groups = int(
            (group_report["changed_records"] > 0).sum()
        )

        fully_changed_groups = int(
            group_report["fully_changed_group"].sum()
        )

        summary_rows.append({
            "scenario": scenario_name,
            "requested_drift_rate": rate,
            "total_training_records": len(train),
            "eligible_training_records": total_eligible,
            "changed_records": number_to_change,
            "actual_drift_rate": number_to_change / total_eligible,
            "total_attack_groups": len(group_report),
            "changed_groups": changed_groups,
            "fully_changed_groups": fully_changed_groups,
            "validation_unchanged": True,
            "test_unchanged": True,
        })

        # ----------------------------------------------------
        # Step 9: Display results.
        # ----------------------------------------------------

        print(f"\n{scenario_name.upper()}")
        print("-" * 50)

        print(f"Requested drift rate: {rate:.0%}")
        print(f"Changed records:      {number_to_change}")
        print(
            "Actual drift rate:    "
            f"{number_to_change / total_eligible:.2%}"
        )

        print(f"Changed groups:       {changed_groups}")
        print(f"Fully changed groups: {fully_changed_groups}")

        print("\nClass distribution after drift:")

        print(
            pd.DataFrame({
                "count": after_counts,
                "percentage": after_percentages,
            }).round(3)
        )

    # --------------------------------------------------------
    # Step 10: Save combined reports.
    # --------------------------------------------------------

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT / "concept_drift_summary.csv",
        index=False,
    )

    pd.DataFrame(transition_rows).to_csv(
        OUTPUT / "class_distribution_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("CONCEPT DRIFT SCENARIOS CREATED SUCCESSFULLY")
    print("=" * 70)

    print(f"\nOutput directory:\n{OUTPUT}")

    print("\nGenerated scenarios:")
    for rate in DRIFT_RATES:
        print(f"- drift_{int(rate * 100)}")

    print("\nOriginal source datasets were not modified.")
    print("Validation and test datasets were saved unchanged.")
    print("Label changes were selected using attack-characteristic groups.")


if __name__ == "__main__":
    main()
