"""
Breast cancer prediction (malignant vs benign) with TensorFlow / Keras.

Dataset: Breast Cancer Wisconsin (Kaggle, uciml/breast-cancer-wisconsin-data)
30 numeric features -> binary classification (1 = malignant, 0 = benign)

Pipeline: load -> validate -> split -> scale -> build -> train -> evaluate -> save

Usage:
    python breast_cancer_keras.py --data breast_cancer_data.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no GUI window: figures are saved to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

# ---------------------------------------------------------------------------
# Constants and configuration
# ---------------------------------------------------------------------------

TARGET = "diagnosis"
DROP_COLUMNS = ["id", "Unnamed: 32"]
LABEL_MAP = {"B": 0, "M": 1}
CLASS_NAMES = ["benign", "malignant"]


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("breast_cancer_data.csv")
    output_dir: Path = Path("artifacts")
    seed: int = 42
    test_size: float = 0.2   # 20% of the full dataset is held out for testing
    val_size: float = 0.25   # 25% of the remaining 80% => 20% of the full dataset
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    patience: int = 10
    threshold: float = 0.5
    log_every: int = 10


@dataclass(frozen=True)
class Splits:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> pd.DataFrame:
    """Read the CSV, drop useless columns and encode the target as 0/1."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    # "id" has no predictive value and "Unnamed: 32" is empty in the original CSV
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in the dataset")

    # fail fast if an unknown label shows up
    unknown = set(df[TARGET].unique()) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Unexpected labels in '{TARGET}': {unknown}")

    if df.isna().any().any():
        columns = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Missing values in columns: {columns}")

    df[TARGET] = df[TARGET].map(LABEL_MAP).astype(int)
    return df


def explore(df: pd.DataFrame) -> None:
    """Quick summary: shape, target distribution and basic stats."""
    print(f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns")

    counts = df[TARGET].value_counts()
    percentages = df[TARGET].value_counts(normalize=True) * 100
    for value, name in enumerate(CLASS_NAMES):
        print(f"  {name:<10} {counts[value]:>4}  ({percentages[value]:.1f}%)")

    columns = ["radius_mean", "area_mean", "smoothness_mean"]
    if all(c in df.columns for c in columns):
        print(df[columns].describe().round(4))


def split_data(df: pd.DataFrame, cfg: Config) -> tuple[Splits, StandardScaler]:
    """Split into train/validation/test (stratified) and scale the features."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # 1st: peel off the test set
    X_full, X_test, y_full, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )
    # 2nd: split the rest into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=cfg.val_size, stratify=y_full, random_state=cfg.seed
    )

    # the three sets must never overlap
    assert not set(X_train.index) & set(X_val.index), "Train/validation overlap"
    assert not set(X_train.index) & set(X_test.index), "Train/test overlap"
    assert not set(X_val.index) & set(X_test.index), "Validation/test overlap"

    # The scaler learns from the train set ONLY. Fitting it before the split
    # would leak the test set's mean/std into training (data leakage).
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)    # transform, never fit_transform
    X_test_s = scaler.transform(X_test)

    print(f"Train: {X_train_s.shape} | Val: {X_val_s.shape} | Test: {X_test_s.shape}")

    splits = Splits(X_train_s, X_val_s, X_test_s, y_train, y_val, y_test)
    return splits, scaler


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(n_features: int, learning_rate: float) -> keras.Model:
    """Small dense network: ReLU in the hidden layers, sigmoid on the output."""
    model = keras.Sequential(
        [
            keras.Input(shape=(n_features,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
            # 1 neuron with sigmoid = probability of being malignant
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


class LogEveryN(keras.callbacks.Callback):
    """Print metrics every N epochs (training itself runs silently)."""

    def __init__(self, every: int) -> None:
        super().__init__()
        self.every = every

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        if (epoch + 1) % self.every == 0:
            print(
                f"epoch {epoch + 1:3d}  "
                f"loss {logs['loss']:.4f}  acc {logs['accuracy']:.4f}  "
                f"val_loss {logs['val_loss']:.4f}  val_acc {logs['val_accuracy']:.4f}"
            )


def train_model(model: keras.Model, data: Splits, cfg: Config) -> keras.callbacks.History:
    # Early stopping: halts when val_loss stops improving and restores the best weights
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=cfg.patience, restore_best_weights=True
    )

    history = model.fit(
        data.X_train,
        data.y_train,
        validation_data=(data.X_val, data.y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=[early_stop, LogEveryN(cfg.log_every)],
        verbose=0,
    )
    print(f"Training finished after {len(history.history['loss'])} epochs")
    return history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def plot_learning_curves(history: keras.callbacks.History, out: Path) -> None:
    hist = history.history
    plt.figure(figsize=(11, 4))

    plt.subplot(1, 2, 1)
    plt.plot(hist["loss"], label="train")
    plt.plot(hist["val_loss"], label="val")
    plt.title("Loss")
    plt.xlabel("epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(hist["accuracy"], label="train")
    plt.plot(hist["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.xlabel("epoch")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, out: Path) -> None:
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], CLASS_NAMES)
    plt.yticks([0, 1], CLASS_NAMES)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=13)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc: float, out: Path) -> None:
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def evaluate(model: keras.Model, data: Splits, cfg: Config) -> dict[str, float]:
    """Evaluate on the test set. This is the first and only time we touch it."""
    test_loss, test_acc = model.evaluate(data.X_test, data.y_test, verbose=0)
    print(f"Test loss: {test_loss:.3f}")
    print(f"Test accuracy: {test_acc:.3f}")

    y_prob = model.predict(data.X_test, verbose=0).ravel()
    y_pred = (y_prob >= cfg.threshold).astype(int)

    print("First 5 probabilities:", y_prob[:5].round(3))
    print("First 5 predictions:  ", y_pred[:5])

    cm = confusion_matrix(data.y_test, y_pred)
    print("\n", classification_report(data.y_test, y_pred, target_names=CLASS_NAMES))

    auc = roc_auc_score(data.y_test, y_prob)
    fpr, tpr, _ = roc_curve(data.y_test, y_prob)
    print(f"AUC: {auc:.3f}")

    plot_confusion_matrix(cm, cfg.output_dir / "confusion_matrix.png")
    plot_roc_curve(fpr, tpr, auc, cfg.output_dir / "roc_curve.png")

    return {"test_loss": float(test_loss), "test_accuracy": float(test_acc), "auc": float(auc)}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_artifacts(model: keras.Model, scaler: StandardScaler, out_dir: Path) -> None:
    """Save the model and the scaler. They must always be deployed together."""
    model_path = out_dir / "breast_cancer_model.keras"
    scaler_path = out_dir / "scaler.joblib"

    model.save(model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Saved: {model_path}, {scaler_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Breast cancer classifier (Keras)")
    parser.add_argument("--data", type=Path, default=Config.data_path)
    parser.add_argument("--out", type=Path, default=Config.output_dir)
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()
    return Config(data_path=args.data, output_dir=args.out, seed=args.seed)


def main() -> None:
    cfg = parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # reproducible results (Python, NumPy and TensorFlow)
    keras.utils.set_random_seed(cfg.seed)
    np.set_printoptions(suppress=True)
    pd.set_option("display.max_columns", None)

    df = load_dataset(cfg.data_path)
    explore(df)

    data, scaler = split_data(df, cfg)

    model = build_model(data.X_train.shape[1], cfg.learning_rate)
    model.summary()

    history = train_model(model, data, cfg)
    plot_learning_curves(history, cfg.output_dir / "learning_curves.png")

    evaluate(model, data, cfg)
    save_artifacts(model, scaler, cfg.output_dir)


if __name__ == "__main__":
    main()
