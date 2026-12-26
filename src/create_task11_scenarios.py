
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
EMERGING_DIR = ROOT / "results" / "shift_scenarios" / "emerging_class"

OUTPUT_DIR = ROOT / "results" / "task_11_evaluation" / "datasets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
RANDOM_STATE = 42

# Label Shift target counts.
# Available historical counts:
# HIGH=2635, MEDIUM=2450, CRITICAL=666, LOW=249

LABEL_SHIFT_COUNTS = {
    "HIGH": 2100,
    "MEDIUM": 2160,
    "CRITICAL": 600,
    "LOW": 240,
}

# Covariate Shift counts.
# These counts are within the available records.
COVARIATE_COUNTS = {
    "NETWORK": 3600,
    "LOCAL": 1216,
    "ADJACENT_NETWORK": 158,
    "PHYSICAL": 22,
}


# ============================================================
# 2. LOAD HISTORICAL TEST
# ============================================================

test_path = DATA_DIR / "test_selected.csv"

test = pd.read_csv(test_path)

required_columns = FEATURES + [TARGET]

if not set(required_columns).issubset(test.columns):
    raise ValueError("Historical test is missing required columns.")

if test[required_columns].isna().any().any():
    raise ValueError("Unexpected missing values in historical test.")

historical = test[required_columns].copy()

historical.to_csv(
    OUTPUT_DIR / "historical_test.csv",
    index=False,
)

print("Historical test saved:", historical.shape)


# ============================================================
# 3. COVARIATE SHIFT
# ============================================================

covariate_parts = []

for category, count in COVARIATE_COUNTS.items():

    category_data = historical[
        historical["attack_vector"] == category
    ]

    if count > len(category_data):
        raise ValueError(
            f"Not enough records for {category}."
        )

    sampled = category_data.sample(
        n=count,
        replace=False,
        random_state=RANDOM_STATE,
    )

    covariate_parts.append(sampled)

covariate_test = pd.concat(
    covariate_parts,
    ignore_index=True,
)

covariate_test = covariate_test.sample(
    frac=1,
    random_state=RANDOM_STATE,
).reset_index(drop=True)

covariate_test.to_csv(
    OUTPUT_DIR / "covariate_shift_test.csv",
    index=False,
)

print("Covariate Shift saved:", covariate_test.shape)


# ============================================================
# 4. LABEL SHIFT
# ============================================================

label_parts = []

for label, count in LABEL_SHIFT_COUNTS.items():

    class_data = historical[
        historical[TARGET] == label
    ]

    if count > len(class_data):
        raise ValueError(
            f"Not enough records for class {label}."
        )

    sampled = class_data.sample(
        n=count,
        replace=False,
        random_state=RANDOM_STATE,
    )

    label_parts.append(sampled)

label_shift_test = pd.concat(
    label_parts,
    ignore_index=True,
)

label_shift_test = label_shift_test.sample(
    frac=1,
    random_state=RANDOM_STATE,
).reset_index(drop=True)

label_shift_test.to_csv(
    OUTPUT_DIR / "label_shift_test.csv",
    index=False,
)

print("Label Shift saved:", label_shift_test.shape)


# ============================================================
# 5. CONCEPT DRIFT
# ============================================================

concept_drift_test = historical.copy()

label_transition = {
    "LOW": "MEDIUM",
    "MEDIUM": "HIGH",
    "HIGH": "CRITICAL",
    "CRITICAL": "HIGH",
}

combination_sizes = (
    historical.groupby(FEATURES, dropna=False)
    .size()
    .reset_index(name="records")
)

combination_sizes = combination_sizes.sample(
    frac=1,
    random_state=RANDOM_STATE,
).reset_index(drop=True)

target_records = int(round(len(historical) * 0.15))

selected_combinations = []
selected_records = 0

for _, row in combination_sizes.iterrows():

    selected_combinations.append(
        row[FEATURES].to_dict()
    )

    selected_records += int(row["records"])

    if selected_records >= target_records:
        break

selected_combinations_df = pd.DataFrame(
    selected_combinations,
    columns=FEATURES,
)

selected_index = pd.MultiIndex.from_frame(
    selected_combinations_df
)

test_index = pd.MultiIndex.from_frame(
    concept_drift_test[FEATURES]
)

changed_mask = test_index.isin(selected_index)

concept_drift_test["original_label"] = (
    concept_drift_test[TARGET]
)

concept_drift_test.loc[changed_mask, TARGET] = (
    concept_drift_test.loc[changed_mask, TARGET]
    .map(label_transition)
)

concept_drift_test["label_changed"] = changed_mask

concept_drift_test[FEATURES + [TARGET]].to_csv(
    OUTPUT_DIR / "concept_drift_test.csv",
    index=False,
)

concept_drift_test[
    FEATURES + ["original_label", TARGET, "label_changed"]
].to_csv(
    OUTPUT_DIR / "concept_drift_audit.csv",
    index=False,
)

print(
    "Concept Drift saved:",
    concept_drift_test.shape,
)

print(
    "Concept Drift changed records:",
    int(changed_mask.sum()),
)


# ============================================================
# 6. EMERGING CLASS
# ============================================================

emerging_source = pd.read_csv(
    EMERGING_DIR / "test_with_emerging_class.csv"
)

emerging_test = emerging_source[
    FEATURES + [TARGET]
].copy()

emerging_test.to_csv(
    OUTPUT_DIR / "emerging_class_test.csv",
    index=False,
)

train = pd.read_csv(
    DATA_DIR / "train_selected.csv"
)

emerging_train = train[
    train[TARGET] != "LOW"
][FEATURES + [TARGET]].copy()

emerging_train.to_csv(
    OUTPUT_DIR / "emerging_class_train.csv",
    index=False,
)

print("Emerging Class test saved:", emerging_test.shape)
print("Emerging Class train saved:", emerging_train.shape)


# ============================================================
# 7. PRINT ALL SCENARIO RESULTS
# ============================================================

datasets = {
    "Historical": historical,
    "Covariate Shift": covariate_test,
    "Label Shift": label_shift_test,
    "Concept Drift": concept_drift_test[FEATURES + [TARGET]],
    "Emerging Class": emerging_test,
}

summary_rows = []

for name, frame in datasets.items():

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    print("Rows:", len(frame))
    print(
        "Unique feature combinations:",
        frame[FEATURES].drop_duplicates().shape[0],
    )

    print("\nClass counts:")
    print(frame[TARGET].value_counts().to_string())

    print("\nClass proportions:")
    print(
        frame[TARGET]
        .value_counts(normalize=True)
        .round(4)
        .to_string()
    )

    summary_rows.append({
        "scenario": name,
        "rows": len(frame),
        "unique_combinations": (
            frame[FEATURES].drop_duplicates().shape[0]
        ),
        **{
            f"count_{label}": int(
                (frame[TARGET] == label).sum()
            )
            for label in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        },
    })


# ============================================================
# 8. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_DIR / "task11_dataset_summary.csv",
    index=False,
)


# ============================================================
# 9. FINAL FILE LIST
# ============================================================

print("\n" + "=" * 65)
print("TASK 11 DATASETS CREATED")
print("=" * 65)

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(path.name, "->", pd.read_csv(path).shape)

print("\nOutput directory:")
print(OUTPUT_DIR)
