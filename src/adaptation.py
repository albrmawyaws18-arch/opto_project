"""Adaptation to concept drift: retrain the model using a small amount of new labelled data."""
 
from pathlib import Path
 
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
 
ROOT = Path(__file__).resolve().parents[1]
SELECTED_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
DRIFT_FILE = ROOT / "results" / "task_11_evaluation" / "datasets" / "concept_drift_test.csv"
MODEL_PATH = ROOT / "results" / "hyperparameter_optimization" / "best_optimized_mlp.joblib"
OUTPUT_DIR = ROOT / "results" / "adaptation"
 
FEATURES = [
    "attack_vector", "attack_complexity", "privileges_required", "user_interaction",
    "scope", "confidentiality_impact", "integrity_impact", "availability_impact",
]
TARGET = "base_severity"
SEED = 42
# Share of the drifted data whose new labels we assume are available
ADAPT_SIZES = [0.1, 0.3, 0.5]
# The same records are used for every comparison and never used for training
EVAL_SIZE = 0.5
 
 
def evaluate(model, data):
    predictions = model.predict(data[FEATURES])
    return {
        "accuracy": accuracy_score(data[TARGET], predictions),
        "macro_f1": f1_score(data[TARGET], predictions, average="macro"),
    }
 
 
def main():
    train = pd.read_csv(SELECTED_DIR / "train_selected.csv")[FEATURES + [TARGET]]
    drift = pd.read_csv(DRIFT_FILE)[FEATURES + [TARGET]]
    old_model = joblib.load(MODEL_PATH)
 
    pool, evaluation = train_test_split(
        drift, test_size=EVAL_SIZE, random_state=SEED, stratify=drift[TARGET]
    )
 
    rows = [{"method": "No adaptation", "new_records": 0, **evaluate(old_model, evaluation)}]
 
    for size in ADAPT_SIZES:
        new_data = pool.sample(n=int(round(len(drift) * size)), random_state=SEED)
 
        # Method 1: add the new records to the old training data
        combined = pd.concat([train, new_data], ignore_index=True)
 
        # Method 2: also drop old records whose feature combination appears
        # in the new data, because their labels may be outdated
        outdated = pd.MultiIndex.from_frame(train[FEATURES]).isin(
            pd.MultiIndex.from_frame(new_data[FEATURES])
        )
        replaced = pd.concat([train[~outdated], new_data], ignore_index=True)
 
        for name, data in [("Retrain (append)", combined), ("Retrain (replace outdated)", replaced)]:
            model = clone(old_model).fit(data[FEATURES], data[TARGET])
            rows.append({"method": name, "new_records": len(new_data), **evaluate(model, evaluation)})
 
    results = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "concept_drift_adaptation.csv", index=False)
    print(results.to_string(index=False))
 
 
if __name__ == "__main__":
    main()