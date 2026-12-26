
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "shift_scenarios" / "label_shift"

TARGET = "base_severity"
DATE = "published_date"

CLASSES = [
    "LOW",
    "MEDIUM",
    "HIGH",
    "CRITICAL",
]


# ============================================================
# 2. Load and Validate Data
# ============================================================

def load_data(filename):

    path = RESULTS / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    df = pd.read_csv(path)

    if TARGET not in df.columns:
        raise ValueError(
            f"{filename} is missing target column: {TARGET}"
        )

    df[DATE] = pd.to_datetime(
        df[DATE],
        errors="coerce",
    )

    if df[TARGET].isna().any():
        raise ValueError(
            f"{filename} contains missing target labels."
        )

    unexpected = set(df[TARGET].unique()) - set(CLASSES)

    if unexpected:
        raise ValueError(
            f"{filename} contains unexpected classes: {unexpected}"
        )

    return df


# ============================================================
# 3. Load Original Datasets
# ============================================================

train = load_data("train_original.csv")
validation = load_data("validation_original.csv")
test = load_data("test_original.csv")

print("=" * 60)
print("LABEL DISTRIBUTION SHIFT ANALYSIS")
print("=" * 60)

print("\nDataset sizes:")
print("Old training data:", train.shape)
print("New validation data:", validation.shape)
print("Untouched test data:", test.shape)


# ============================================================
# 4. Calculate Class Distributions
# ============================================================

old_counts = (
    train[TARGET]
    .value_counts()
    .reindex(CLASSES, fill_value=0)
)

new_counts = (
    validation[TARGET]
    .value_counts()
    .reindex(CLASSES, fill_value=0)
)

label_report = pd.DataFrame({

    "class": CLASSES,

    "old_count": old_counts.values,

    "new_count": new_counts.values,

})


# Calculate percentages in each period.
label_report["old_percentage"] = (
    label_report["old_count"]
    / len(train)
    * 100
)

label_report["new_percentage"] = (
    label_report["new_count"]
    / len(validation)
    * 100
)


# Calculate percentage-point change.
label_report["percentage_change"] = (
    label_report["new_percentage"]
    - label_report["old_percentage"]
)


# ============================================================
# 5. Chi-Square Test
# ============================================================

contingency = np.array([

    old_counts.values,

    new_counts.values,

])

statistic, p_value, degrees_of_freedom, expected = (
    chi2_contingency(contingency)
)

# Cramer's V measures the strength of association.
total = contingency.sum()

minimum_dimension = min(contingency.shape) - 1

cramers_v = np.sqrt(
    statistic / (total * minimum_dimension)
) if minimum_dimension > 0 and total > 0 else np.nan


# Add statistical results to the report.
label_report["chi_square_statistic"] = statistic

label_report["chi_square_p_value"] = p_value

label_report["degrees_of_freedom"] = degrees_of_freedom

label_report["cramers_v"] = cramers_v


# ============================================================
# 6. Interpret Results
# ============================================================

alpha = 0.05

if p_value < alpha:

    conclusion = (
        "Significant label distribution difference detected."
    )

else:

    conclusion = (
        "No statistically significant label distribution "
        "difference detected."
    )


print("\nClass Distribution Comparison:")

print(
    label_report[
        [
            "class",
            "old_count",
            "new_count",
            "old_percentage",
            "new_percentage",
            "percentage_change",
        ]
    ].to_string(index=False)
)

print("\nStatistical Test Results:")
print("Chi-square statistic:", statistic)
print("P-value:", p_value)
print("Degrees of freedom:", degrees_of_freedom)
print("Cramer's V:", cramers_v)
print("Conclusion:", conclusion)


# ============================================================
# 7. Save Results
# ============================================================

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

label_report.to_csv(
    OUTPUT / "label_distribution_report.csv",
    index=False,
)

# Save the overall statistical test separately.
test_summary = pd.DataFrame([{

    "test": "Chi-square",

    "chi_square_statistic": statistic,

    "p_value": p_value,

    "degrees_of_freedom": degrees_of_freedom,

    "cramers_v": cramers_v,

    "significance_level": alpha,

    "significant": p_value < alpha,

    "conclusion": conclusion,

}])

test_summary.to_csv(
    OUTPUT / "label_shift_test_summary.csv",
    index=False,
)


# Preserve original datasets for reference.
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


# ============================================================
# 8. Final Summary
# ============================================================

print("\n" + "=" * 60)
print("LABEL SHIFT ANALYSIS COMPLETED")
print("=" * 60)

print("\nOutput directory:")
print(OUTPUT.resolve())

print("\nGenerated files:")
print("- label_distribution_report.csv")
print("- label_shift_test_summary.csv")
print("- old_train.csv")
print("- new_validation.csv")
print("- untouched_test.csv")

print("\nOriginal datasets were not modified.")
print("The original test dataset was preserved.")
