
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
OUTPUT_DIR = ROOT / "results" / "missing_values_comparison"

TRAIN_FILE = DATA_DIR / "train_selected.csv"
VALIDATION_FILE = DATA_DIR / "validation_selected.csv"

TARGET = "base_severity"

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

RANDOM_STATE = 42


# ============================================================
# 2. Load data
# ============================================================

def load_data():
    print("=" * 70)
    print("MISSING VALUES HANDLING COMPARISON")
    print("=" * 70)

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    required_columns = FEATURES + [TARGET]

    for name, df in [
        ("Training", train),
        ("Validation", validation),
    ]:
        missing_columns = set(required_columns) - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"{name} dataset is missing columns: {missing_columns}"
            )

    X_train = train[FEATURES].copy()
    y_train = train[TARGET].copy()

    X_validation = validation[FEATURES].copy()
    y_validation = validation[TARGET].copy()

    if y_train.isna().any() or y_validation.isna().any():
        raise ValueError("Target contains missing values.")

    print(f"\nTraining shape: {X_train.shape}")
    print(f"Validation shape: {X_validation.shape}")

    print("\nTraining missing values:")
    print(X_train.isna().sum())

    print("\nValidation missing values:")
    print(X_validation.isna().sum())

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    return X_train, y_train, X_validation, y_validation


# ============================================================
# 3. Preprocessing strategy A: Unknown category
# ============================================================

def build_unknown_preprocessor():

    categorical_pipeline = Pipeline(
        steps=[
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
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, FEATURES),
        ],
        remainder="drop",
    )


# ============================================================
# 4. Preprocessing strategy B:
#    Most Frequent + Missing Indicator
# ============================================================

def build_indicator_preprocessor():

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, FEATURES),
            (
                "missing_flags",
                MissingIndicator(features="missing-only"),
                FEATURES,
            ),
        ],
        remainder="drop",
    )


# ============================================================
# 5. Classification models
# ============================================================

def build_models():

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            max_iter=10000,
            random_state=RANDOM_STATE,
        ),

        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=RANDOM_STATE,
        ),
    }


# ============================================================
# 6. Evaluation
# ============================================================

def evaluate_model(
    strategy_name,
    model_name,
    pipeline,
    X_validation,
    y_validation,
    output_dir,
):

    predictions = pipeline.predict(X_validation)

    metrics = {
        "preprocessing_strategy": strategy_name,
        "model": model_name,
        "accuracy": accuracy_score(y_validation, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_validation, predictions
        ),
        "macro_precision": precision_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_f1": f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "weighted_precision": precision_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0,
        ),
        "weighted_recall": recall_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0,
        ),
    }

    strategy_folder = (
        output_dir
        / strategy_name.lower().replace(" ", "_").replace("+", "plus")
    )

    strategy_folder.mkdir(parents=True, exist_ok=True)

    safe_model_name = model_name.lower().replace(" ", "_")

    # Save validation predictions
    prediction_df = pd.DataFrame(
        {
            "true_label": y_validation.to_numpy(),
            "predicted_label": predictions,
        }
    )

    prediction_df.to_csv(
        strategy_folder / f"{safe_model_name}_predictions.csv",
        index=False,
    )

    # Save classification report
    report = classification_report(
        y_validation,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        strategy_folder / f"{safe_model_name}_classification_report.csv"
    )

    # Save confusion matrix
    labels = sorted(y_validation.unique())

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(
        strategy_folder / f"{safe_model_name}_confusion_matrix.csv"
    )

    # Save fitted pipeline
    joblib.dump(
        pipeline,
        strategy_folder / f"{safe_model_name}_pipeline.joblib",
    )

    return metrics


# ============================================================
# 7. Main experiment
# ============================================================

def main():

    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = load_data()

    strategies = {
        "Unknown": build_unknown_preprocessor,
        "Most Frequent + Missing Indicator": (
            build_indicator_preprocessor
        ),
    }

    results = []

    best_score = -1
    best_pipeline = None
    best_information = None

    for strategy_name, preprocessor_function in strategies.items():

        print("\n" + "=" * 70)
        print(f"PREPROCESSING STRATEGY: {strategy_name}")
        print("=" * 70)

        for model_name, model in build_models().items():

            print(f"\nTraining: {model_name}")

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor_function()),
                    ("classifier", model),
                ]
            )

            # Fit using training data only
            pipeline.fit(X_train, y_train)

            # Evaluate using validation data
            metrics = evaluate_model(
                strategy_name,
                model_name,
                pipeline,
                X_validation,
                y_validation,
                OUTPUT_DIR,
            )

            results.append(metrics)

            print(
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"Macro F1: {metrics['macro_f1']:.4f}"
            )

            # Select based on macro F1
            if (
                metrics["macro_f1"] > best_score
                or (
                    np.isclose(metrics["macro_f1"], best_score)
                    and best_information is not None
                    and metrics["accuracy"] > best_information["accuracy"]
                )
            ):
                best_score = metrics["macro_f1"]
                best_pipeline = pipeline
                best_information = metrics.copy()

    # ========================================================
    # 8. Save comparison results
    # ========================================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["macro_f1", "accuracy"],
        ascending=False,
    )

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison_results.csv",
        index=False,
    )

    # ========================================================
    # 9. Save best model
    # ========================================================

    best_model_path = OUTPUT_DIR / "best_model.joblib"

    joblib.dump(best_pipeline, best_model_path)

    with open(
        OUTPUT_DIR / "best_model_information.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            best_information,
            file,
            indent=4,
        )

    # ========================================================
    # 10. Display final results
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df[
            [
                "preprocessing_strategy",
                "model",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print("Preprocessing:", best_information["preprocessing_strategy"])
    print("Classifier:", best_information["model"])
    print(f"Accuracy: {best_information['accuracy']:.4f}")
    print(f"Macro F1: {best_information['macro_f1']:.4f}")

    print("\nResults saved in:")
    print(OUTPUT_DIR)

    print("\nBest model saved in:")
    print(best_model_path)


if __name__ == "__main__":
    main()
