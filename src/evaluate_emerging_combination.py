
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "task_11_evaluation" / "datasets"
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

train = pd.read_csv(DATA_DIR / "emerging_class_train.csv")
test = pd.read_csv(DATA_DIR / "emerging_class_test.csv")

def make_keys(df):
    return list(
        map(
            tuple,
            df[FEATURES].fillna("Unknown").astype(str).to_numpy()
        )
    )

# Build known combinations using training data only.
known_combinations = set(make_keys(train))
test_keys = make_keys(test)

# Unseen combinations are classified as UNKNOWN.
predictions = [
    "UNKNOWN" if key not in known_combinations else actual
    for key, actual in zip(test_keys, test[TARGET])
]

# Evaluate UNKNOWN detection separately.
actual_unknown = test[TARGET].eq("LOW")
predicted_unknown = pd.Series(
    [prediction == "UNKNOWN" for prediction in predictions]
)

tp = int((actual_unknown & predicted_unknown).sum())
fp = int((~actual_unknown & predicted_unknown).sum())
fn = int((actual_unknown & ~predicted_unknown).sum())
tn = int((~actual_unknown & ~predicted_unknown).sum())

unknown_recall = tp / (tp + fn) if tp + fn else 0
false_rejection = fp / (fp + tn) if fp + tn else 0

print("=" * 60)
print("TASK 11 - EMERGING CLASS FINAL TEST")
print("=" * 60)

print("\nConfusion matrix (LOW vs Known):")
print(confusion_matrix(actual_unknown, predicted_unknown))

print("\nUnknown detection:")
print("True LOW detected:", tp)
print("Known incorrectly rejected:", fp)
print("LOW missed:", fn)
print("Known accepted:", tn)
print(f"Unknown Recall: {unknown_recall:.6f}")
print(f"False Rejection Rate: {false_rejection:.6f}")

# Compare known-class classification only.
known_mask = ~predicted_unknown
known_actual = test.loc[known_mask, TARGET]
known_predictions = pd.Series(predictions, index=test.index)[known_mask]

print("\nKnown-class classification report:")
print(
    classification_report(
        known_actual,
        known_predictions,
        labels=["CRITICAL", "HIGH", "MEDIUM"],
        zero_division=0
    )
)

# Save record-level predictions and summary.
output_dir = ROOT / "results" / "task_11_evaluation" / "evaluation"
output_dir.mkdir(parents=True, exist_ok=True)

result = test.copy()
result["combination_prediction"] = predictions
result["is_unseen_combination"] = ~pd.Series(
    [key in known_combinations for key in test_keys],
    index=test.index
)

result.to_csv(
    output_dir / "emerging_class_combination_predictions.csv",
    index=False
)

summary = pd.DataFrame([{
    "method": "Combination-Based Rejection",
    "test_rows": len(test),
    "true_low_detected": tp,
    "known_incorrectly_rejected": fp,
    "low_missed": fn,
    "known_accepted": tn,
    "unknown_recall": unknown_recall,
    "false_rejection_rate": false_rejection,
}])

summary.to_csv(
    output_dir / "emerging_class_combination_summary.csv",
    index=False
)

print("\nSaved:")
print(output_dir / "emerging_class_combination_predictions.csv")
print(output_dir / "emerging_class_combination_summary.csv")
