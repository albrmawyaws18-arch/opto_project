"""LIME explanations for the PSO-optimized MLP, compared with the SHAP results."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

ROOT = Path(__file__).resolve().parents[1]
SELECTED_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
MODEL_PATH = ROOT / "results" / "hyperparameter_optimization" / "best_optimized_mlp.joblib"
SHAP_FILE = ROOT / "results" / "xai_datasets" / "global_feature_importance.csv"
OUTPUT_DIR = ROOT / "results" / "lime"

FEATURES = [
    "attack_vector", "attack_complexity", "privileges_required", "user_interaction",
    "scope", "confidentiality_impact", "integrity_impact", "availability_impact",
]
TARGET = "base_severity"
MISSING = "MISSING"
SEED = 42
N_EXPLAINED = 200  # number of test records used for the global importance


def main():
    model = joblib.load(MODEL_PATH)
    train = pd.read_csv(SELECTED_DIR / "train_selected.csv")[FEATURES].fillna(MISSING)
    test = pd.read_csv(SELECTED_DIR / "test_selected.csv")
    X_test = test[FEATURES].fillna(MISSING)

    # LIME needs numbers, so each category is replaced with its index
    both = pd.concat([train, X_test])
    categories = [sorted(both[f].astype(str).unique()) for f in FEATURES]

    def encode(df):
        return np.column_stack(
            [pd.Categorical(df[f].astype(str), categories=c).codes for f, c in zip(FEATURES, categories)]
        ).astype(float)

    def predict_proba(codes):
        decoded = pd.DataFrame(
            {f: np.array(c, dtype=object)[codes[:, i].astype(int)]
             for i, (f, c) in enumerate(zip(FEATURES, categories))}
        )
        return model.predict_proba(decoded.replace(MISSING, np.nan))

    explainer = LimeTabularExplainer(
        encode(train),
        feature_names=FEATURES,
        class_names=list(model.classes_),
        categorical_features=list(range(len(FEATURES))),
        categorical_names=dict(enumerate(categories)),
        mode="classification",
        random_state=SEED,
    )

    codes = encode(X_test)
    predictions = model.predict(X_test.replace(MISSING, np.nan))
    sample = np.random.default_rng(SEED).choice(len(test), size=N_EXPLAINED, replace=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weights = np.zeros((N_EXPLAINED, len(FEATURES)))

    for row, index in enumerate(sample):
        label = int(np.where(model.classes_ == predictions[index])[0][0])
        explanation = explainer.explain_instance(
            codes[index], predict_proba, labels=[label], num_features=len(FEATURES)
        )
        for feature, weight in explanation.as_map()[label]:
            weights[row, feature] = weight

        if row == 0:  # one individual example
            figure = explanation.as_pyplot_figure(label=label)
            figure.set_size_inches(10, 6)
            figure.savefig(OUTPUT_DIR / "lime_individual_explanation.png", dpi=200, bbox_inches="tight")
            plt.close(figure)

    importance = pd.DataFrame(
        {"feature": FEATURES, "mean_absolute_lime": np.abs(weights).mean(axis=0)}
    )
    shap_importance = pd.read_csv(SHAP_FILE)
    comparison = importance.merge(shap_importance, on="feature")
    comparison["lime_rank"] = comparison["mean_absolute_lime"].rank(ascending=False).astype(int)
    comparison["shap_rank"] = comparison["mean_absolute_shap"].rank(ascending=False).astype(int)
    comparison = comparison.sort_values("lime_rank")
    comparison.to_csv(OUTPUT_DIR / "lime_vs_shap.csv", index=False)

    ordered = importance.sort_values("mean_absolute_lime")
    plt.figure(figsize=(10, 6))
    plt.barh(ordered["feature"], ordered["mean_absolute_lime"])
    plt.xlabel("Mean absolute LIME weight")
    plt.title("Global LIME feature importance")
    plt.savefig(OUTPUT_DIR / "lime_feature_importance.png", dpi=200, bbox_inches="tight")
    plt.close()

    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
