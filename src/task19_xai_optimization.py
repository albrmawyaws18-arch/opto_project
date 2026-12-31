import json
from pathlib import Path
 
import joblib
import numpy as np
import pandas as pd
import pyswarms as ps
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "results" / "task_18_xai_classifier"
OUTPUT_DIR = ROOT / "results" / "task_19_xai_optimization"
TARGET = "base_severity"
SEED = 42
 
# Same search space and PSO settings as the original classifier
ARCHITECTURES = [(32,), (64, 32), (128, 64), (64, 32, 16), (128, 64, 32)]
ACTIVATIONS = ["relu", "tanh"]
BATCH_SIZES = [32, 64, 128]
LOWER = np.array([0, 0, -4, -4, 0], dtype=float)
UPPER = np.array([4, 1, -2, -2, 2], dtype=float)
 
 
def decode(position):
    return {
        "hidden_layer_sizes": ARCHITECTURES[int(np.rint(position[0]))],
        "activation": ACTIVATIONS[int(np.rint(position[1]))],
        "learning_rate_init": float(10 ** position[2]),
        "alpha": float(10 ** position[3]),
        "batch_size": BATCH_SIZES[int(np.rint(position[4]))],
    }
 
 
def build(params):
    model = MLPClassifier(
        **params, max_iter=300, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=20, random_state=SEED,
    )
    return make_pipeline(StandardScaler(), model)
 
 
def main():
    train = pd.read_csv(DATA_DIR / "train_shap.csv")
    validation = pd.read_csv(DATA_DIR / "validation_shap.csv")
    X_train, y_train = train.drop(columns=TARGET), train[TARGET]
    X_val, y_val = validation.drop(columns=TARGET), validation[TARGET]
    history = []
 
    def objective(particles):
        costs = []
        for particle in particles:
            params = decode(particle)
            predictions = build(params).fit(X_train, y_train).predict(X_val)
            score = f1_score(y_val, predictions, average="macro")
            history.append({**params, "validation_macro_f1": score})
            print(f"Evaluation {len(history):02d}/80 | macro F1 = {score:.6f}")
            costs.append(1 - score)
        return np.array(costs)
 
    np.random.seed(SEED)
    optimizer = ps.single.GlobalBestPSO(
        n_particles=8, dimensions=5,
        options={"c1": 1.5, "c2": 1.5, "w": 0.7}, bounds=(LOWER, UPPER),
    )
    _, best_position = optimizer.optimize(objective, iters=10, verbose=False)
 
    best_params = decode(best_position)
    best_model = build(best_params).fit(X_train, y_train)
    predictions = best_model.predict(X_val)
    summary = pd.DataFrame([{
        "model": "XAI classifier - PSO optimized",
        "validation_accuracy": accuracy_score(y_val, predictions),
        "validation_macro_f1": f1_score(y_val, predictions, average="macro"),
    }])
 
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "optimization_summary.csv", index=False)
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "pso_history.csv", index=False)
    (OUTPUT_DIR / "best_hyperparameters.json").write_text(json.dumps(best_params, indent=4))
    joblib.dump(best_model, OUTPUT_DIR / "best_xai_classifier.joblib")
    print(summary.to_string(index=False))
    print(best_params)
 
 
if __name__ == "__main__":
    main()