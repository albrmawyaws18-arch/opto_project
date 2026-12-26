
# ============================================================
# TASK 12: DEEP LEARNING OPTIMIZER COMPARISON
# Compare SGD, Adam, and RMSprop using the same MLP architecture
# ============================================================

import copy
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    ROOT / "results/feature_selection/selected_dataset/train_selected.csv"
)
VAL_PATH = (
    ROOT / "results/feature_selection/selected_dataset/validation_selected.csv"
)

OUTPUT_DIR = ROOT / "results/task_12_optimizer_comparison"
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

CLASSES = ["CRITICAL", "HIGH", "LOW", "MEDIUM"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(CLASSES)}

SEED = 42
BATCH_SIZE = 64
EPOCHS = 50

HIDDEN_LAYERS = (64, 32, 16)
LEARNING_RATES = {
    "SGD": 0.01,
    "Adam": 0.001,
    "RMSprop": 0.001,
}

torch.set_num_threads(4)
DEVICE = torch.device("cpu")

np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

X_train = train_df[FEATURES].copy()
X_val = val_df[FEATURES].copy()

y_train = train_df[TARGET].map(LABEL_TO_ID).to_numpy()
y_val = val_df[TARGET].map(LABEL_TO_ID).to_numpy()

if pd.isna(y_train).any() or pd.isna(y_val).any():
    raise ValueError("Unknown target labels found.")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# ============================================================
# 3. PREPROCESSING
# ============================================================

print("\nPreprocessing categorical features...")

imputer = SimpleImputer(
    strategy="constant",
    fill_value="Unknown"
)

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_imputed = imputer.fit_transform(X_train)
X_val_imputed = imputer.transform(X_val)

X_train_encoded = encoder.fit_transform(X_train_imputed)
X_val_encoded = encoder.transform(X_val_imputed)

X_train_tensor = torch.tensor(
    X_train_encoded,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_encoded,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.long
)

print("Encoded training shape:", X_train_tensor.shape)
print("Encoded validation shape:", X_val_tensor.shape)


# ============================================================
# 4. DEFINE THE SAME MLP FOR ALL OPTIMIZERS
# ============================================================

class MLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),

            nn.Linear(64, 32),
            nn.Tanh(),

            nn.Linear(32, 16),
            nn.Tanh(),

            nn.Linear(16, len(CLASSES))
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 5. TRAINING AND EVALUATION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * len(labels)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(all_labels, all_predictions)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASSES))),
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


def train_optimizer(name, learning_rate):

    print("\n" + "=" * 65)
    print("Training with:", name)
    print("=" * 65)

    # Identical initial weights for each optimizer
    torch.manual_seed(SEED)

    model = MLP(X_train_tensor.shape[1]).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    if name == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )

    elif name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

    elif name == "RMSprop":
        optimizer = torch.optim.RMSprop(
            model.parameters(),
            lr=learning_rate
        )

    else:
        raise ValueError("Unsupported optimizer")

    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    # Same shuffled batch order for each optimizer
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        TensorDataset(X_val_tensor, y_val_tensor),
        batch_size=512,
        shuffle=False
    )

    history = []

    best_f1 = -1
    best_epoch = 0
    best_state = None

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_train_loss = 0.0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(features)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * len(labels)

        train_loss = total_train_loss / len(train_dataset)

        val_loss, val_accuracy, val_f1 = evaluate(
            model,
            val_loader,
            criterion
        )

        history.append({
            "optimizer": name,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "validation_macro_f1": val_f1,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Val Macro-F1: {val_f1:.6f}"
            )

    elapsed_time = time.time() - start_time

    # Restore the best validation Macro-F1 model
    model.load_state_dict(best_state)

    final_val_loss, final_accuracy, final_f1 = evaluate(
        model,
        val_loader,
        criterion
    )

    torch.save(
        best_state,
        OUTPUT_DIR / f"best_{name.lower()}_model.pth"
    )

    summary = {
        "optimizer": name,
        "learning_rate": learning_rate,
        "momentum": 0.9 if name == "SGD" else None,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "validation_accuracy": final_accuracy,
        "validation_macro_f1": final_f1,
        "best_validation_loss": final_val_loss,
        "training_time_seconds": elapsed_time,
    }

    print("\nBest result for", name)
    print("Best epoch:", best_epoch)
    print("Validation Accuracy:", round(final_accuracy, 6))
    print("Validation Macro-F1:", round(final_f1, 6))
    print("Training time:", round(elapsed_time, 2), "seconds")

    return summary, history


# ============================================================
# 6. RUN ALL OPTIMIZERS
# ============================================================

summaries = []
all_histories = []

for optimizer_name, lr in LEARNING_RATES.items():

    summary, history = train_optimizer(
        optimizer_name,
        lr
    )

    summaries.append(summary)
    all_histories.extend(history)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(summaries)
history_df = pd.DataFrame(all_histories)

summary_df = summary_df.sort_values(
    "validation_macro_f1",
    ascending=False
)

summary_df.to_csv(
    OUTPUT_DIR / "optimizer_comparison_summary.csv",
    index=False
)

history_df.to_csv(
    OUTPUT_DIR / "optimizer_training_history.csv",
    index=False
)

joblib.dump(
    {
        "imputer": imputer,
        "encoder": encoder,
        "features": FEATURES,
        "classes": CLASSES,
    },
    OUTPUT_DIR / "preprocessing.joblib"
)

with open(
    OUTPUT_DIR / "experiment_configuration.json",
    "w"
) as file:

    json.dump(
        {
            "architecture": HIDDEN_LAYERS,
            "activation": "tanh",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "seed": SEED,
            "device": str(DEVICE),
            "learning_rates": LEARNING_RATES,
        },
        file,
        indent=4
    )


# ============================================================
# 8. DISPLAY FINAL COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("FINAL OPTIMIZER COMPARISON")
print("=" * 65)

print(
    summary_df[
        [
            "optimizer",
            "best_epoch",
            "validation_accuracy",
            "validation_macro_f1",
            "training_time_seconds",
        ]
    ].to_string(index=False)
)

print("\nResults saved in:")
print(OUTPUT_DIR)
