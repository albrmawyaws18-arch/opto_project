
from pathlib import Path
from collections import Counter

import pandas as pd
from scipy.stats import chi2_contingency


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "task_11_evaluation" / "datasets"
REPORT_DIR = ROOT / "results" / "task_11_evaluation"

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

TARGET = "base_severity"


# ============================================================
# LOAD DATA
# ============================================================

FILES = {
    "historical": "historical_test.csv",
    "covariate": "covariate_shift_test.csv",
    "label": "label_shift_test.csv",
    "concept": "concept_drift_test.csv",
    "emerging_test": "emerging_class_test.csv",
    "emerging_train": "emerging_class_train.csv",
}

data = {}

for name, filename in FILES.items():
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    data[name] = pd.read_csv(path)

    required = FEATURES.copy()

    if name != "emerging_train":
        required.append(TARGET)

    missing = set(required) - set(data[name].columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {sorted(missing)}"
        )

    print(f"Loaded {name}: {data[name].shape}")


historical = data["historical"]
covariate = data["covariate"]
label = data["label"]
concept = data["concept"]
emerging_test = data["emerging_test"]
emerging_train = data["emerging_train"]


# ============================================================
# HELPERS
# ============================================================

def feature_counter(df):
    """Count feature combinations, ignoring row order."""
    return Counter(
        map(tuple, df[FEATURES].fillna("<MISSING>").astype(str).to_numpy())
    )


def row_counter(df):
    """Count complete feature + target records."""
    columns = FEATURES + [TARGET]

    return Counter(
        map(tuple, df[columns].fillna("<MISSING>").astype(str).to_numpy())
    )


def distribution_test(original, scenario, column):
    """Chi-square comparison of one categorical feature."""
    original_counts = original[column].fillna("<MISSING>").value_counts()
    scenario_counts = scenario[column].fillna("<MISSING>").value_counts()

    categories = sorted(
        set(original_counts.index) | set(scenario_counts.index)
    )

    table = pd.DataFrame({
        "original": original_counts.reindex(categories, fill_value=0),
        "scenario": scenario_counts.reindex(categories, fill_value=0),
    })

    if (table.sum(axis=0) == 0).any():
        return float("nan")

    _, p_value, _, _ = chi2_contingency(table.T)

    return p_value


def print_check(name, passed, details=""):
    status = "PASS" if passed else "CHECK"
    print(f"[{status}] {name}")

    if details:
        print(f"       {details}")


# ============================================================
# 1. COVARIATE SHIFT
# ============================================================

print("\n" + "=" * 65)
print("1. COVARIATE SHIFT ISOLATION")
print("=" * 65)

historical_rows = row_counter(historical)
covariate_rows = row_counter(covariate)

# Every scenario record must exist in historical data with
# the same features AND the same label.
covariate_is_subset = all(
    count <= historical_rows[row]
    for row, count in covariate_rows.items()
)

print_check(
    "Covariate records retain original labels",
    covariate_is_subset,
    "Scenario rows must be sampled from historical rows without relabeling."
)

covariate_tests = []

for feature in FEATURES:
    p = distribution_test(historical, covariate, feature)

    covariate_tests.append({
        "feature": feature,
        "p_value": p,
        "distribution_changed": bool(p < 0.05) if pd.notna(p) else False,
    })

covariate_report = pd.DataFrame(covariate_tests)

print(covariate_report.to_string(index=False))

changed_features = int(
    covariate_report["distribution_changed"].sum()
)

print_check(
    "Covariate distribution changed",
    changed_features > 0,
    f"{changed_features} of {len(FEATURES)} features show a significant difference."
)


# ============================================================
# 2. LABEL SHIFT
# ============================================================

print("\n" + "=" * 65)
print("2. LABEL SHIFT ISOLATION")
print("=" * 65)

historical_label_counts = historical[TARGET].value_counts(normalize=True)
scenario_label_counts = label[TARGET].value_counts(normalize=True)

label_distribution = pd.concat(
    [
        historical_label_counts.rename("historical"),
        scenario_label_counts.rename("scenario"),
    ],
    axis=1,
).fillna(0)

label_distribution["difference"] = (
    label_distribution["scenario"] - label_distribution["historical"]
)

print(label_distribution)

label_records = row_counter(label)

label_is_subset = all(
    count <= historical_rows[row]
    for row, count in label_records.items()
)

print_check(
    "Label-shift records retain original feature-label pairs",
    label_is_subset,
    "No feature-label pair should be invented or relabeled."
)

label_distribution_changed = not (
    historical_label_counts.sort_index().round(6).equals(
        scenario_label_counts.sort_index().round(6)
    )
)

print_check(
    "Class proportions changed",
    label_distribution_changed
)

# Compare feature distributions within each class.
conditional_results = []

for class_name in sorted(historical[TARGET].unique()):
    original_class = historical[
        historical[TARGET] == class_name
    ]

    scenario_class = label[
        label[TARGET] == class_name
    ]

    if len(scenario_class) < 2:
        continue

    for feature in FEATURES:
        p = distribution_test(
            original_class,
            scenario_class,
            feature,
        )

        conditional_results.append({
            "class": class_name,
            "feature": feature,
            "p_value": p,
        })

conditional_report = pd.DataFrame(conditional_results)

print("\nConditional feature-distribution tests:")
print(conditional_report.to_string(index=False))


# ============================================================
# 3. CONCEPT DRIFT
# ============================================================

print("\n" + "=" * 65)
print("3. CONCEPT DRIFT ISOLATION")
print("=" * 65)

historical_features = feature_counter(historical)
concept_features = feature_counter(concept)

same_feature_distribution = (
    historical_features == concept_features
)

print_check(
    "Feature combinations are unchanged",
    same_feature_distribution,
    "The multiset of feature combinations must be identical."
)

original_labels = historical[TARGET].reset_index(drop=True)
concept_labels = concept[TARGET].reset_index(drop=True)

if len(historical) == len(concept):
    changed_labels = int(
        (original_labels != concept_labels).sum()
    )
else:
    changed_labels = -1

print_check(
    "Concept labels changed",
    changed_labels > 0,
    f"Changed labels: {changed_labels}"
)

# Verify the changed labels are consistent within each feature group.
concept_group_check = (
    concept.groupby(FEATURES, dropna=False)[TARGET]
    .nunique()
)

conflicting_groups = int((concept_group_check > 1).sum())

print_check(
    "Each feature combination has one scenario label",
    conflicting_groups == 0,
    f"Conflicting feature combinations: {conflicting_groups}"
)


# ============================================================
# 4. EMERGING CLASS
# ============================================================

print("\n" + "=" * 65)
print("4. EMERGING CLASS ISOLATION")
print("=" * 65)

train_classes = set(emerging_train[TARGET].unique())
test_classes = set(emerging_test[TARGET].unique())

low_absent_from_train = "LOW" not in train_classes
low_present_in_test = "LOW" in test_classes

print_check(
    "LOW absent from emerging training data",
    low_absent_from_train,
    f"Training classes: {sorted(train_classes)}"
)

print_check(
    "LOW present in emerging test data",
    low_present_in_test,
    f"Test classes: {sorted(test_classes)}"
)


# ============================================================
# SAVE REPORTS
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

covariate_report.to_csv(
    REPORT_DIR / "covariate_isolation_report.csv",
    index=False,
)

label_distribution.to_csv(
    REPORT_DIR / "label_shift_distribution_report.csv"
)

conditional_report.to_csv(
    REPORT_DIR / "label_shift_conditional_tests.csv",
    index=False,
)

summary = pd.DataFrame([
    {
        "scenario": "Covariate Shift",
        "check": "Original feature-label pairs retained",
        "passed": covariate_is_subset,
    },
    {
        "scenario": "Covariate Shift",
        "check": "At least one feature distribution changed",
        "passed": changed_features > 0,
    },
    {
        "scenario": "Label Shift",
        "check": "Original feature-label pairs retained",
        "passed": label_is_subset,
    },
    {
        "scenario": "Label Shift",
        "check": "Class proportions changed",
        "passed": label_distribution_changed,
    },
    {
        "scenario": "Concept Drift",
        "check": "Feature combinations unchanged",
        "passed": same_feature_distribution,
    },
    {
        "scenario": "Concept Drift",
        "check": "At least one label changed",
        "passed": changed_labels > 0,
    },
    {
        "scenario": "Emerging Class",
        "check": "LOW absent from training",
        "passed": low_absent_from_train,
    },
    {
        "scenario": "Emerging Class",
        "check": "LOW present in test",
        "passed": low_present_in_test,
    },
])

summary.to_csv(
    REPORT_DIR / "scenario_isolation_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("FINAL ISOLATION SUMMARY")
print("=" * 65)
print(summary.to_string(index=False))

print(
    "\nSaved reports in:",
    REPORT_DIR,
)
