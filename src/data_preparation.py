
# ============================================================
# PROJECT: Adaptation to Data Distribution Shifts and
# Emerging Classes Using Optimization Algorithms and XAI
# ============================================================

import os
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PROJECT SETUP AND DATA LOADING
# ============================================================

print("My ML project is ready!")

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "datasets" / "cve_cisa_epss_enriched_dataset.csv"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

os.chdir(PROJECT_DIR)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Project directory:", PROJECT_DIR)

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nDataset size in memory:")
print(round(df.memory_usage(deep=True).sum() / (1024**2), 2), "MB")


# ============================================================
# 2. DATA UNDERSTANDING
# ============================================================

print("\nInitial class distribution:")
print(df["base_severity"].value_counts())

print("\nFirst 10 published dates:")
print(df["published_date"].head(10))

print("\nOriginal date data type:")
print(df["published_date"].dtype)

df["published_date"] = pd.to_datetime(
    df["published_date"],
    format="mixed"
)

print("\nEarliest date:", df["published_date"].min())
print("Latest date:", df["published_date"].max())
print("Date data type:", df["published_date"].dtype)

print("\nMissing values:")
print(df.isnull().sum())

print("\nRows with all three privilege-related fields missing:")
print(
    df[["privileges_required", "user_interaction", "scope"]]
    .isnull()
    .all(axis=1)
    .sum()
)

print("\nPrivileges required:")
print(df["privileges_required"].value_counts(dropna=False))

print("\nUser interaction:")
print(df["user_interaction"].value_counts(dropna=False))

print("\nScope:")
print(df["scope"].value_counts(dropna=False))

print("\nMissing EPSS scores:")
print(df[["epss_score", "epss_perc"]].isnull().sum())

print("\nEPSS score statistics:")
print(df[["epss_score", "epss_perc"]].describe())

print("\nTotal rows:", len(df))
print("Unique CVE IDs:", df["cve_id"].nunique())
print("Duplicate CVE IDs:", df["cve_id"].duplicated().sum())


# ============================================================
# 3. TEMPORAL DATA ANALYSIS
# ============================================================

df["year"] = df["published_date"].dt.year

print("\nRecords per year:")
print(df["year"].value_counts().sort_index())

year_severity = pd.crosstab(
    df["year"],
    df["base_severity"]
)

print("\nSeverity distribution per year:")
print(year_severity.tail(10))

year_severity_percent = pd.crosstab(
    df["year"],
    df["base_severity"],
    normalize="index"
) * 100

print("\nSeverity percentages per year:")
print(year_severity_percent.tail(10).round(2))

print("\nNONE class records per year:")
print(
    df[df["base_severity"] == "NONE"]["year"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 4. DATA CLEANING AND PREPARATION
# ============================================================

df_model = df[df["base_severity"] != "NONE"].copy()

print("\nOriginal dataset:", len(df))
print("Model dataset:", len(df_model))

print("\nClass distribution after removing NONE:")
print(df_model["base_severity"].value_counts())

# Sort records chronologically
df_model = df_model.sort_values(
    "published_date"
).reset_index(drop=True)

print(
    "\nIs data sorted by date:",
    df_model["published_date"].is_monotonic_increasing
)

print("\nFirst 5 dates:")
print(df_model["published_date"].head())

print("\nLast 5 dates:")
print(df_model["published_date"].tail())

print("\nRecords per year:")
print(df_model["year"].value_counts().sort_index().tail(10))

year_counts = df_model["year"].value_counts().sort_index()

print("\nCumulative records by year:")
print(year_counts.cumsum())


# ============================================================
# 5. TEMPORAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

n = len(df_model)

train_end = int(n * 0.60)
val_end = int(n * 0.80)

train_period = df_model.iloc[:train_end].copy()
val_period = df_model.iloc[train_end:val_end].copy()
test_period = df_model.iloc[val_end:].copy()

print("\nTRAIN PERIOD")
print(
    train_period["published_date"].min(),
    "to",
    train_period["published_date"].max()
)
print(train_period["base_severity"].value_counts())

print("\nVALIDATION PERIOD")
print(
    val_period["published_date"].min(),
    "to",
    val_period["published_date"].max()
)
print(val_period["base_severity"].value_counts())

print("\nTEST PERIOD")
print(
    test_period["published_date"].min(),
    "to",
    test_period["published_date"].max()
)
print(test_period["base_severity"].value_counts())

print("\nTRAIN years:")
print(train_period["year"].value_counts().sort_index().tail(10))

print("\nVALIDATION years:")
print(val_period["year"].value_counts().sort_index())

print("\nTEST years:")
print(test_period["year"].value_counts().sort_index())


# ============================================================
# 6. SAMPLING
# ============================================================

train_sample = train_period.sample(
    n=18000,
    random_state=42
).copy()

val_sample = val_period.sample(
    n=6000,
    random_state=42
).copy()

test_sample = test_period.sample(
    n=6000,
    random_state=42
).copy()

print("\nTraining:", len(train_sample))
print("Validation:", len(val_sample))
print("Test:", len(test_sample))

print(
    "\nTotal:",
    len(train_sample) + len(val_sample) + len(test_sample)
)

print("\nTRAINING CLASS DISTRIBUTION")
print(train_sample["base_severity"].value_counts())

print("\nVALIDATION CLASS DISTRIBUTION")
print(val_sample["base_severity"].value_counts())

print("\nTEST CLASS DISTRIBUTION")
print(test_sample["base_severity"].value_counts())


# ============================================================
# 7. FEATURE SELECTION - INITIAL FEATURES
# ============================================================

target = "base_severity"

excluded_columns = [
    "base_severity",
    "base_score",
    "impact_score",
    "exploitability_score",
    "cve_id",
    "published_date",
    "year"
]

features = [
    col
    for col in train_sample.columns
    if col not in excluded_columns
]

print("\nSelected Features:")
print(features)

print("\nNumber of Features:", len(features))


# ============================================================
# 8. SPLIT FEATURES AND TARGET
# ============================================================

X_train = train_sample[features].copy()
y_train = train_sample[target].copy()

X_val = val_sample[features].copy()
y_val = val_sample[target].copy()

X_test = test_sample[features].copy()
y_test = test_sample[target].copy()

print("\nTraining:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nFeature data types:")
print(X_train.dtypes)


# ============================================================
# 9. PREPROCESSING PIPELINE
# ============================================================

numeric_features = [
    "epss_score",
    "epss_perc"
]

categorical_features = [
    "cisa_kev",
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact"
]

print("\nNumeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\nPreprocessing pipeline created successfully!")


# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test without fitting
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("\nTraining processed shape:", X_train_processed.shape)
print("Validation processed shape:", X_val_processed.shape)
print("Test processed shape:", X_test_processed.shape)


# ============================================================
# 10. TASK 5 - DISTRIBUTION SHIFT PREPARATION
# ============================================================

train_original = train_sample.copy()
val_original = val_sample.copy()
test_original = test_sample.copy()

print("\nOriginal datasets preserved successfully!")

print("\nTRAIN DISTRIBUTION")
print(
    train_original["base_severity"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nVALIDATION DISTRIBUTION")
print(
    val_original["base_severity"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nTEST DISTRIBUTION")
print(
    test_original["base_severity"]
    .value_counts(normalize=True)
    .round(3)
)

for name, data in [
    ("Train", train_original),
    ("Validation", val_original),
    ("Test", test_original)
]:
    print(f"\n{name} period:")
    print("Start:", data["published_date"].min())
    print("End:", data["published_date"].max())


# ============================================================
# 11. SAVE ORIGINAL DATASETS
# ============================================================

print("\nSaving original datasets...")

train_original.to_csv(
    RESULTS_DIR / "train_original.csv",
    index=False
)

val_original.to_csv(
    RESULTS_DIR / "validation_original.csv",
    index=False
)

test_original.to_csv(
    RESULTS_DIR / "test_original.csv",
    index=False
)


# ============================================================
# 12. SAVE PREPROCESSED DATASETS
# ============================================================

print("\nSaving preprocessed datasets...")

joblib.dump(
    X_train_processed,
    RESULTS_DIR / "X_train_processed.joblib"
)

joblib.dump(
    X_val_processed,
    RESULTS_DIR / "X_validation_processed.joblib"
)

joblib.dump(
    X_test_processed,
    RESULTS_DIR / "X_test_processed.joblib"
)

joblib.dump(
    y_train,
    RESULTS_DIR / "y_train.joblib"
)

joblib.dump(
    y_val,
    RESULTS_DIR / "y_validation.joblib"
)

joblib.dump(
    y_test,
    RESULTS_DIR / "y_test.joblib"
)


# ============================================================
# 13. SAVE PREPROCESSOR AND FEATURE NAMES
# ============================================================

print("\nSaving preprocessing model...")

joblib.dump(
    preprocessor,
    MODELS_DIR / "preprocessor.joblib"
)

feature_names = preprocessor.get_feature_names_out().tolist()

joblib.dump(
    feature_names,
    RESULTS_DIR / "feature_names.joblib"
)


# ============================================================
# 14. SAVE FEATURE LIST
# ============================================================

joblib.dump(
    features,
    RESULTS_DIR / "initial_features.joblib"
)


# ============================================================
# 15. FINAL VERIFICATION
# ============================================================

print("\n" + "=" * 55)
print("DATA PREPARATION COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nSaved files in results:")
for file in sorted(RESULTS_DIR.iterdir()):
    if file.is_file():
        print(f"{file.name} - {file.stat().st_size / 1024:.2f} KB")

print("\nSaved files in models:")
for file in sorted(MODELS_DIR.iterdir()):
    if file.is_file():
        print(f"{file.name} - {file.stat().st_size / 1024:.2f} KB")

print("\nAll datasets and preprocessing files saved successfully!")
