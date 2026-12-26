
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SELECTED_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
MODEL_DIR = ROOT / "results" / "hyperparameter_optimization"
DATA_DIR = ROOT / "results" / "task_11_evaluation" / "datasets"

OUTPUT_DIR = ROOT / "results" / "task_11_evaluation" / "evaluation"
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

PSO_MODEL_PATH = MODEL_DIR / "best_optimized_mlp.joblib"

# Same best PSO hyperparameters
PSO_PARAMS = {
    "hidden_layer_sizes": (64, 32, 16),
    "activation": "tanh",
    "learning_rate_init": 0.0078422479411037,
    "alpha": 0.0016859011759260006,
    "batch_size": 64,
    "solver": "adam",
    "max_iter": 300,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
    "random_state": 42,
}


# ============================================================
# 2. LOAD DATA
# ============================================================

train = pd.read_csv(SELECTED_DIR / "train_selected.csv")
validation = pd.read_csv(SELECTED_DIR / "validation_selected.csv")

scenario_files = {
    "historical": "historical_test.csv",
    "covariate_shift": "covariate_shift_test.csv",
    "label_shift": "label_shift_test.csv",
    "concept_drift": "concept_drift_test.csv",
}

scenarios = {}

for name, filename in scenario_files.items():
    scenarios[name] = pd.read_csv(DATA_DIR / filename)

for name, df in scenarios.items():
    missing = set(FEATURES + [TARGET]) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing)}"
        )

print("=" * 65)
print("TASK 11 - DATA LOADING")
print("=" * 65)

print("Training:", train.shape)
print("Validation:", validation.shape)

for name, df in scenarios.items():
    print(f"{name}: {df.shape}")


# ============================================================
# 3. LOAD THE OPTIMIZED PSO MODEL
# ============================================================

if not PSO_MODEL_PATH.exists():
    raise FileNotFoundError(PSO_MODEL_PATH)

optimized_model = joblib.load(PSO_MODEL_PATH)

print("\n" + "=" * 65)
print("OPTIMIZED PSO MODEL")
print("=" * 65)

print(optimized_model)


# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, df, scenario_name, labels):
    X = df[FEATURES]
    y_true = df[TARGET]

    predictions = model.predict(X)

    accuracy = accuracy_score(y_true, predictions)

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    print("\n" + "-" * 65)
    print(f"SCENARIO: {scenario_name}")
    print("-" * 65)

    print(f"Rows: {len(df)}")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Macro-F1: {macro_f1:.6f}")

    for class_name in labels:
        class_metrics = report[class_name]

        print(
            f"{class_name:10s} "
            f"Precision: {class_metrics['precision']:.6f} | "
            f"Recall: {class_metrics['recall']:.6f} | "
            f"F1: {class_metrics['f1-score']:.6f}"
        )

    # Save predictions
    predictions_df = pd.DataFrame({
        "true_label": y_true.to_numpy(),
        "predicted_label": predictions,
    })

    predictions_df.to_csv(
        OUTPUT_DIR / f"{scenario_name}_predictions.csv",
        index=False,
    )

    # Save detailed classification report
    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{scenario_name}_classification_report.csv"
    )

    return {
        "scenario": scenario_name,
        "rows": len(df),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


# ============================================================
# 5. HISTORICAL AND THREE SHIFT SCENARIOS
# ============================================================

print("\n" + "=" * 65)
print("HISTORICAL AND DISTRIBUTION SHIFT EVALUATION")
print("=" * 65)

known_labels = sorted(train[TARGET].unique())

results = []

for scenario_name, df in scenarios.items():
    result = evaluate_model(
        model=optimized_model,
        df=df,
        scenario_name=scenario_name,
        labels=known_labels,
    )

    results.append(result)


# ============================================================
# 6. TRAIN EMERGING-CLASS MODEL WITHOUT LOW
# ============================================================

print("\n" + "=" * 65)
print("EMERGING CLASS MODEL TRAINING")
print("=" * 65)

emerging_train = train[
    train[TARGET] != "LOW"
].copy()

emerging_validation = validation[
    validation[TARGET] != "LOW"
].copy()

print("Emerging training shape:", emerging_train.shape)
print("Emerging validation shape:", emerging_validation.shape)

print(
    "Training classes:",
    sorted(emerging_train[TARGET].unique())
)

# Build a separate pipeline with the same PSO parameters.
emerging_model = Pipeline([
    (
        "preprocessor",
        Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]),
    ),
    (
        "classifier",
        MLPClassifier(**PSO_PARAMS),
    ),
])

emerging_model.fit(
    emerging_train[FEATURES],
    emerging_train[TARGET],
)

joblib.dump(
    emerging_model,
    OUTPUT_DIR / "emerging_class_model.joblib",
)

print("Emerging model trained and saved.")


# ============================================================
# 7. SELECT UNKNOWN REJECTION THRESHOLD USING VALIDATION
# ============================================================

validation_probabilities = emerging_model.predict_proba(
    emerging_validation[FEATURES]
)

validation_predictions = emerging_model.predict(
    emerging_validation[FEATURES]
)

validation_confidence = validation_probabilities.max(axis=1)

# Use correctly classified known validation records only.
correct_mask = (
    validation_predictions
    == emerging_validation[TARGET].to_numpy()
)

correct_confidence = validation_confidence[correct_mask]

if len(correct_confidence) == 0:
    raise ValueError(
        "No correctly classified known validation records. "
        "Cannot determine rejection threshold."
    )

# Retain approximately 95% of correctly classified known
# validation records above the confidence threshold.
UNKNOWN_THRESHOLD = float(
    np.quantile(correct_confidence, 0.05)
)

print("\nUnknown rejection threshold:", UNKNOWN_THRESHOLD)

with open(
    OUTPUT_DIR / "emerging_class_threshold.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        {
            "threshold": UNKNOWN_THRESHOLD,
            "method": (
                "5th percentile of maximum predicted probability "
                "among correctly classified known validation records"
            ),
            "validation_records": len(emerging_validation),
            "correct_validation_records": int(correct_mask.sum()),
        },
        f,
        indent=4,
    )


# ============================================================
# 8. EMERGING CLASS TEST
# ============================================================

emerging_test = pd.read_csv(
    DATA_DIR / "emerging_class_test.csv"
)

X_emerging_test = emerging_test[FEATURES]
y_emerging_test = emerging_test[TARGET].to_numpy()

test_probabilities = emerging_model.predict_proba(
    X_emerging_test
)

test_predictions = emerging_model.predict(
    X_emerging_test
)

test_confidence = test_probabilities.max(axis=1)

# Rejected predictions are marked UNKNOWN.
final_predictions = np.where(
    test_confidence < UNKNOWN_THRESHOLD,
    "UNKNOWN",
    test_predictions,
)

# For open-set evaluation, the unseen LOW class is the
# ground-truth UNKNOWN class.
emerging_true_labels = np.where(
    y_emerging_test == "LOW",
    "UNKNOWN",
    y_emerging_test,
)

emerging_labels = sorted(
    set(emerging_true_labels) | {"UNKNOWN"}
)

emerging_report = classification_report(
    emerging_true_labels,
    final_predictions,
    labels=emerging_labels,
    output_dict=True,
    zero_division=0,
)

emerging_accuracy = accuracy_score(
    emerging_true_labels,
    final_predictions,
)

emerging_macro_f1 = f1_score(
    emerging_true_labels,
    final_predictions,
    labels=emerging_labels,
    average="macro",
    zero_division=0,
)

known_mask = y_emerging_test != "LOW"
rejected_mask = final_predictions == "UNKNOWN"

false_rejection_rate = float(
    rejected_mask[known_mask].mean()
)

unknown_recall = float(
    (
        (final_predictions == "UNKNOWN")
        & (y_emerging_test == "LOW")
    ).sum()
    / max((y_emerging_test == "LOW").sum(), 1)
)

print("\n" + "=" * 65)
print("EMERGING CLASS EVALUATION")
print("=" * 65)

print(f"Accuracy: {emerging_accuracy:.6f}")
print(f"Macro-F1: {emerging_macro_f1:.6f}")
print(f"Unknown detection recall for LOW: {unknown_recall:.6f}")
print(f"False rejection rate on known classes: {false_rejection_rate:.6f}")

for class_name in emerging_labels:
    metrics = emerging_report[class_name]

    print(
        f"{class_name:10s} "
        f"Precision: {metrics['precision']:.6f} | "
        f"Recall: {metrics['recall']:.6f} | "
        f"F1: {metrics['f1-score']:.6f}"
    )

pd.DataFrame(emerging_report).transpose().to_csv(
    OUTPUT_DIR / "emerging_class_classification_report.csv"
)

pd.DataFrame({
    "true_label": y_emerging_test,
    "evaluation_label": emerging_true_labels,
    "predicted_label": final_predictions,
    "confidence": test_confidence,
}).to_csv(
    OUTPUT_DIR / "emerging_class_predictions.csv",
    index=False,
)

results.append({
    "scenario": "emerging_class",
    "rows": len(emerging_test),
    "accuracy": emerging_accuracy,
    "macro_f1": emerging_macro_f1,
    "unknown_detection_recall": unknown_recall,
    "false_rejection_rate": false_rejection_rate,
})


# ============================================================
# 9. SAVE FINAL SUMMARY
# ============================================================

summary = pd.DataFrame(results)

summary.to_csv(
    OUTPUT_DIR / "task11_evaluation_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("TASK 11 FINAL SUMMARY")
print("=" * 65)

print(summary.to_string(index=False))

print("\nAll evaluation files saved in:")
print(OUTPUT_DIR)
