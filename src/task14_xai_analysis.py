
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SELECTED_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"

MODEL_PATH = (
    ROOT
    / "results"
    / "hyperparameter_optimization"
    / "best_optimized_mlp.joblib"
)

OUTPUT_DIR = ROOT / "results" / "xai_datasets"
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
BACKGROUND_SIZE = 100

# 85 evaluations = approximately 5 permutations
MAX_EVALS = 85


# ============================================================
# 2. LOAD MODEL AND DATA
# ============================================================

print("=" * 70)
print("PART 4 - XAI BASED FEATURE ANALYSIS")
print("=" * 70)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

model = joblib.load(MODEL_PATH)

train = pd.read_csv(SELECTED_DIR / "train_selected.csv")
test = pd.read_csv(SELECTED_DIR / "test_selected.csv")

for name, df in [("train", train), ("test", test)]:
    missing = set(FEATURES + [TARGET]) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: {sorted(missing)}"
        )

X_train = train[FEATURES].copy()
X_test = test[FEATURES].copy()
y_test = test[TARGET].copy()

print("\nLoaded model:")
print(model)

print("\nTraining data:", X_train.shape)
print("Test data:", X_test.shape)


# ============================================================
# 3. MODEL PREDICTIONS
# ============================================================

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

classes = model.classes_

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\nModel performance on test data:")
print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)



# ============================================================
# 4. ENCODE CATEGORICAL FEATURES FOR SHAP
# ============================================================

print("\nPreparing categorical features for SHAP...")

# Replace missing values with the same value used by the imputer
MISSING_TOKEN = "__SHAP_MISSING__"

X_train_shap = X_train.astype(object).where(
    X_train.notna(),
    MISSING_TOKEN
)

X_test_shap = X_test.astype(object).where(
    X_test.notna(),
    MISSING_TOKEN
)

# Create category mappings for each original feature
category_values = {}
category_mappings = {}

for feature in FEATURES:

    categories = pd.unique(
        pd.concat(
            [
                X_train_shap[feature],
                X_test_shap[feature]
            ],
            ignore_index=True
        )
    ).tolist()

    category_values[feature] = categories

    category_mappings[feature] = {
        value: index
        for index, value in enumerate(categories)
    }


def encode_for_shap(df):

    encoded = pd.DataFrame(index=df.index)

    for feature in FEATURES:

        encoded[feature] = (
            df[feature]
            .map(category_mappings[feature])
            .astype(float)
        )

    return encoded


X_train_encoded = encode_for_shap(X_train_shap)
X_test_encoded = encode_for_shap(X_test_shap)


# Decode numerical category codes back to original values
def predict_proba_from_codes(codes):

    codes = np.asarray(codes)

    if codes.ndim == 1:
        codes = codes.reshape(1, -1)

    decoded = {}

    for j, feature in enumerate(FEATURES):

        values = category_values[feature]

        indices = np.rint(codes[:, j]).astype(int)

        indices = np.clip(
            indices,
            0,
            len(values) - 1
        )

        decoded[feature] = [
            values[index]
            for index in indices
        ]

    decoded_df = pd.DataFrame(decoded, columns=FEATURES)

    decoded_df = decoded_df.replace(
        MISSING_TOKEN,
        np.nan
    )

    return model.predict_proba(decoded_df)


# ============================================================
# 5. APPLY SHAP PERMUTATION EXPLAINER
# ============================================================

background = X_train_encoded.sample(
    n=min(BACKGROUND_SIZE, len(X_train_encoded)),
    random_state=RANDOM_STATE
)

print("Background samples:", len(background))

print("\nCreating SHAP explainer...")

masker = shap.maskers.Independent(
    background.to_numpy()
)

explainer = shap.Explainer(
    predict_proba_from_codes,
    masker,
    algorithm="permutation",
    feature_names=FEATURES
)

print("Calculating SHAP values...")
print("This may take some time.")

shap_values = explainer(
    X_test_encoded.to_numpy(),
    max_evals=MAX_EVALS,
    batch_size=256
)

values = np.asarray(shap_values.values)

print("\nSHAP values shape:", values.shape)



# ============================================================
# 6. EXTRACT CONTRIBUTIONS FOR EACH RECORD
#    Explain the probability of the predicted class.
# ============================================================

if values.ndim != 3:
    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )

if values.shape[1] != len(FEATURES):
    raise ValueError(
        "SHAP feature dimension does not match original features."
    )

predicted_class_indices = np.array([
    np.where(classes == prediction)[0][0]
    for prediction in predictions
])

row_indices = np.arange(len(X_test))

# One attribution per original feature and record
individual_attributions = values[
    row_indices,
    :,
    predicted_class_indices
]

print(
    "Individual attribution shape:",
    individual_attributions.shape
)

# Save SHAP values for reuse without recalculation
np.save(
    OUTPUT_DIR / "shap_values_all_classes.npy",
    values
)

np.save(
    OUTPUT_DIR / "shap_individual_attributions.npy",
    individual_attributions
)


# ============================================================
# 7. CREATE XAI DATASET
# ============================================================

xai_df = pd.DataFrame(
    individual_attributions,
    columns=[f"SHAP_{feature}" for feature in FEATURES],
    index=X_test.index
)

# Original target label
xai_df[TARGET] = y_test.values

# Predicted label for additional analysis
xai_df["predicted_severity"] = predictions

# Keep the original record index
xai_df.insert(
    0,
    "record_id",
    np.arange(len(xai_df))
)

output_dataset = OUTPUT_DIR / "xai_attributions.csv"

xai_df.to_csv(
    output_dataset,
    index=False
)

print("\nXAI dataset saved:")
print(output_dataset)


# ============================================================
# 8. GLOBAL FEATURE IMPORTANCE
# ============================================================

importance = np.mean(
    np.abs(individual_attributions),
    axis=0
)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": importance
})

importance_df = importance_df.sort_values(
    by="mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

importance_path = OUTPUT_DIR / "global_feature_importance.csv"

importance_df.to_csv(
    importance_path,
    index=False
)

print("\nGlobal feature importance:")
print(importance_df.to_string(index=False))


# ============================================================
# 9. FEATURE IMPORTANCE VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["feature"],
    importance_df["mean_absolute_shap"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Original Feature")
plt.title("Global SHAP Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

importance_plot = OUTPUT_DIR / "shap_feature_importance.png"

plt.savefig(
    importance_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. SAVE ANALYSIS SUMMARY
# ============================================================

summary = {
    "method": "SHAP Permutation Explainer",
    "model": "PSO Optimized MLPClassifier",
    "model_path": str(MODEL_PATH),
    "explained_dataset": "test_selected.csv",
    "number_of_records": int(len(X_test)),
    "number_of_original_features": len(FEATURES),
    "background_size": int(len(background)),
    "max_evaluations": MAX_EVALS,
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "classes": [str(c) for c in classes],
    "most_influential_feature": str(
        importance_df.iloc[0]["feature"]
    ),
    "feature_importance": {
        str(row["feature"]): float(row["mean_absolute_shap"])
        for _, row in importance_df.iterrows()
    }
}

summary_path = OUTPUT_DIR / "xai_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 10.5 SHAP SUMMARY AND INDIVIDUAL EXPLANATIONS
# ============================================================

print("\nGenerating additional SHAP visualizations...")

# ------------------------------------------------------------
# A. SHAP SUMMARY PLOT
# ------------------------------------------------------------

# Explain the predicted class for each record
summary_explanation = shap.Explanation(
    values=individual_attributions,
    data=X_test_encoded.to_numpy(),
    feature_names=FEATURES
)

plt.figure(figsize=(11, 7))

shap.summary_plot(
    individual_attributions,
    X_test_encoded,
    feature_names=FEATURES,
    show=False
)

plt.title("SHAP Summary Plot - Predicted Class")
plt.tight_layout()

summary_plot_path = (
    OUTPUT_DIR / "shap_summary_plot.png"
)

plt.savefig(
    summary_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", summary_plot_path)


# ------------------------------------------------------------
# B. INDIVIDUAL SHAP EXPLANATION
# ------------------------------------------------------------

# Select one correctly predicted test record if available
correct_indices = np.where(
    predictions == y_test.values
)[0]

if len(correct_indices) > 0:
    selected_index = int(correct_indices[0])
else:
    selected_index = 0

selected_class = predictions[selected_index]

selected_explanation = shap.Explanation(
    values=individual_attributions[selected_index],
    base_values=shap_values.base_values[
        selected_index,
        predicted_class_indices[selected_index]
    ],
    data=X_test.iloc[selected_index].astype(str).values,
    feature_names=FEATURES
)

print("\nIndividual explanation:")
print("Record index:", selected_index)
print("Actual severity:", y_test.iloc[selected_index])
print("Predicted severity:", selected_class)

plt.figure(figsize=(11, 7))

shap.plots.waterfall(
    selected_explanation,
    max_display=8,
    show=False
)

plt.title(
    f"Individual SHAP Explanation - "
    f"Predicted: {selected_class}"
)

plt.tight_layout()

individual_plot_path = (
    OUTPUT_DIR / "individual_shap_explanation.png"
)

plt.savefig(
    individual_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", individual_plot_path)


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("XAI ANALYSIS COMPLETED")
print("=" * 70)

print("Explained records:", len(xai_df))
print("Original features:", len(FEATURES))

print("\nGenerated files:")
print("- xai_attributions.csv")
print("- global_feature_importance.csv")
print("- shap_feature_importance.png")
print("- xai_summary.json")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nTop influential features:")

for _, row in importance_df.head(5).iterrows():
    print(
        f"{row['feature']}: "
        f"{row['mean_absolute_shap']:.6f}"
    )

print("\nAll tasks completed successfully.")
