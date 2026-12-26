
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "shift_scenarios" / "covariate_shift"

TRAIN_FILE = RESULTS / "train_original.csv"
VALIDATION_FILE = RESULTS / "validation_original.csv"
TEST_FILE = RESULTS / "test_original.csv"

NUMERIC_FEATURES = [
    "epss_score",
    "epss_perc",
]

CATEGORICAL_FEATURES = [
    "cisa_kev",
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact",
]


# ============================================================
# Load data
# ============================================================

def load_data():

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    test = pd.read_csv(TEST_FILE)

    required_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    for name, data in [
        ("training", train),
        ("validation", validation),
        ("test", test),
    ]:

        missing = set(required_features) - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {sorted(missing)}"
            )

    return train, validation, test


# ============================================================
# Numeric feature comparison
# ============================================================

def compare_numeric(old_data, new_data):

    rows = []

    for feature in NUMERIC_FEATURES:

        old_values = pd.to_numeric(
            old_data[feature], errors="coerce"
        ).dropna()

        new_values = pd.to_numeric(
            new_data[feature], errors="coerce"
        ).dropna()

        if len(old_values) == 0 or len(new_values) == 0:
            continue

        statistic, p_value = ks_2samp(
            old_values,
            new_values,
        )

        rows.append({
            "feature": feature,
            "feature_type": "numeric",
            "test": "Kolmogorov-Smirnov",
            "test_statistic": statistic,
            "p_value": p_value,
            "old_mean": old_values.mean(),
            "new_mean": new_values.mean(),
            "old_median": old_values.median(),
            "new_median": new_values.median(),
        })

    return rows


# ============================================================
# Categorical feature comparison
# ============================================================

def compare_categorical(old_data, new_data):

    rows = []

    for feature in CATEGORICAL_FEATURES:

        old_values = old_data[feature].fillna("MISSING").astype(str)
        new_values = new_data[feature].fillna("MISSING").astype(str)

        combined = pd.DataFrame({
            "old": old_values.value_counts(),
            "new": new_values.value_counts(),
        }).fillna(0)

        if len(combined) < 2:
            continue

        contingency_table = pd.crosstab(
            pd.concat([
                pd.Series(["old"] * len(old_values)),
                pd.Series(["new"] * len(new_values)),
            ], ignore_index=True),
            pd.concat([
                old_values.reset_index(drop=True),
                new_values.reset_index(drop=True),
            ], ignore_index=True),
        )

        if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
            continue

        chi2, p_value, degrees_of_freedom, _ = chi2_contingency(
            contingency_table
        )

        total = contingency_table.to_numpy().sum()
        minimum_dimension = min(contingency_table.shape) - 1

        cramers_v = (
            (chi2 / (total * minimum_dimension)) ** 0.5
            if minimum_dimension > 0 and total > 0
            else 0.0
        )

        rows.append({
            "feature": feature,
            "feature_type": "categorical",
            "test": "Chi-square",
            "test_statistic": chi2,
            "p_value": p_value,
            "degrees_of_freedom": degrees_of_freedom,
            "cramers_v": cramers_v,
        })

    return rows


# ============================================================
# Main analysis
# ============================================================

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    train, validation, test = load_data()

    print("=" * 65)
    print("COVARIATE SHIFT ANALYSIS")
    print("=" * 65)

    print("\nDataset sizes:")
    print(f"Old training data: {train.shape}")
    print(f"New validation data: {validation.shape}")
    print(f"Untouched test data: {test.shape}")

    # Compare P(X) between the old and new periods.
    results = []

    results.extend(compare_numeric(train, validation))
    results.extend(compare_categorical(train, validation))

    report = pd.DataFrame(results)

    if report.empty:
        raise ValueError("No feature comparison results were generated.")

    # Bonferroni correction for multiple statistical tests.
    number_of_tests = len(report)

    report["adjusted_p_value"] = (
        report["p_value"] * number_of_tests
    ).clip(upper=1.0)

    report["significant_after_correction"] = (
        report["adjusted_p_value"] < 0.05
    )

    report.to_csv(
        OUTPUT / "feature_distribution_tests.csv",
        index=False,
    )

    # Save the datasets used in the scenario.
    train.to_csv(
        OUTPUT / "old_train.csv",
        index=False,
    )

    validation.to_csv(
        OUTPUT / "new_validation.csv",
        index=False,
    )

    test.to_csv(
        OUTPUT / "untouched_test.csv",
        index=False,
    )

    # Print results.
    print("\nFeature Distribution Test Results:")
    print(
        report[
            [
                "feature",
                "feature_type",
                "test_statistic",
                "p_value",
                "adjusted_p_value",
                "significant_after_correction",
            ]
        ].to_string(index=False)
    )

    significant_count = int(
        report["significant_after_correction"].sum()
    )

    print("\nSummary:")
    print(f"Features tested: {number_of_tests}")
    print(f"Features with significant shift: {significant_count}")

    if significant_count > 0:
        print(
            "Conclusion: Evidence of covariate shift "
            "was detected in some features."
        )
    else:
        print(
            "Conclusion: No statistically significant "
            "covariate shift detected after correction."
        )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nOriginal datasets were not modified.")


if __name__ == "__main__":
    main()
