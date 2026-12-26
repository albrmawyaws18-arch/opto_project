
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"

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

train = pd.read_csv(DATA_DIR / "train_selected.csv")
validation = pd.read_csv(DATA_DIR / "validation_selected.csv")

# Emerging-class training excludes LOW.
known_train = train[train[TARGET] != "LOW"].copy()

def make_keys(df):
    return list(
        map(
            tuple,
            df[FEATURES]
            .fillna("Unknown")
            .astype(str)
            .to_numpy(),
        )
    )

known_combinations = set(make_keys(known_train))
validation_keys = make_keys(validation)

seen = pd.Series(
    [key in known_combinations for key in validation_keys],
    index=validation.index,
)

# A new combination is rejected as UNKNOWN.
predicted_unknown = ~seen

actual_unknown = validation[TARGET].eq("LOW")

print("=" * 60)
print("COMBINATION-BASED UNKNOWN REJECTION")
print("=" * 60)

print("\nActual classes:")
print(validation[TARGET].value_counts())

print("\nCombination familiarity by class:")
print(
    pd.DataFrame({
        "true_class": validation[TARGET],
        "seen": seen,
    })
    .groupby("true_class")["seen"]
    .agg(["count", "sum", "mean"])
)

tp = int((predicted_unknown & actual_unknown).sum())
fp = int((predicted_unknown & ~actual_unknown).sum())
fn = int((~predicted_unknown & actual_unknown).sum())
tn = int((~predicted_unknown & ~actual_unknown).sum())

recall = tp / (tp + fn) if tp + fn else 0
false_rejection = fp / (fp + tn) if fp + tn else 0

print("\nUnknown detection results:")
print("True Unknown detected:", tp)
print("Known records incorrectly rejected:", fp)
print("Unknown records missed:", fn)
print("Known records accepted:", tn)

print(f"\nUnknown Recall: {recall:.6f}")
print(f"False Rejection Rate: {false_rejection:.6f}")
