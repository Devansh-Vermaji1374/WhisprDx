import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from biomarker_schema import (
    BIOMARKER_FEATURES,
    CLASS_NAMES,
    NUM_CLASSES,
    REFERENCE_VALUES,
    fill_biomarker_frame,
    standardize_dataframe,
)
from simulate_sensor import process_batch_to_signals


SEQ_LENGTH = 500
RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "raw data"
PROCESSED_PATH = ROOT_DIR / "data" / "processed.pkl"
METADATA_PATH = ROOT_DIR / "data" / "preprocess_metadata.pkl"


def _read_csv(relative_path):
    path = RAW_DATA_DIR / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    print(f"Loading {path}")
    return pd.read_csv(path, low_memory=False)


def _binary_label(series, positive_label):
    as_text = series.astype(str).str.strip().str.lower()
    positive = as_text.isin({"1", "true", "yes", "positive", "disease", "sepsis"})
    numeric = pd.to_numeric(series, errors="coerce")
    positive = positive | (numeric.fillna(0) == 1)
    return np.where(positive.to_numpy(), positive_label, 0).astype(int)


def load_leukemia():
    df = _read_csv(Path("blood_cancer") / "blood_cancer.csv")
    X = standardize_dataframe(df)
    y = _binary_label(df["Leukemia_Status"], positive_label=1)
    print(f"Leukemia rows={len(X)} positives={(y == 1).sum()} biomarkers={list(X.columns)}")
    return X, y


def load_diabetes():
    df = _read_csv(Path("diabetes_raw") / "diabetes.csv")
    X = standardize_dataframe(df)
    y = _binary_label(df["Outcome"], positive_label=2)
    print(f"Diabetes rows={len(X)} positives={(y == 2).sum()} biomarkers={list(X.columns)}")
    return X, y


def load_heart():
    df = _read_csv(Path("heart") / "heart.csv")
    X = standardize_dataframe(df)
    y = _binary_label(df["target"], positive_label=3)
    print(f"Heart rows={len(X)} positives={(y == 3).sum()} biomarkers={list(X.columns)}")
    return X, y


def load_sepsis():
    df = _read_csv(Path("sepsis_raw") / "sepsis_dataset_2k_rows.csv")
    X = standardize_dataframe(df)
    y = _binary_label(df["SepsisLabel"], positive_label=4)
    print(f"Sepsis rows={len(X)} positives={(y == 4).sum()} biomarkers={list(X.columns)}")
    return X, y

def generate_healthy_samples(n=3000):

    rng = np.random.default_rng(RANDOM_STATE)

    healthy = pd.DataFrame({
        "glucose": rng.normal(92, 8, n),
        "wbc": rng.normal(7.0, 0.8, n),
        "rbc": rng.normal(4.8, 0.3, n),
        "hemoglobin": rng.normal(14.2, 0.8, n),
        "platelets": rng.normal(250, 25, n),
        "lactate": rng.normal(1.1, 0.2, n),
        "cholesterol": rng.normal(180, 18, n),
        "hr": rng.normal(72, 6, n),
        "o2sat": rng.normal(98, 1, n),
        "bp_systolic": rng.normal(118, 8, n),
        "bp_diastolic": rng.normal(78, 5, n),
        "creatinine": rng.normal(0.95, 0.12, n),
        "temperature": rng.normal(36.8, 0.3, n),
        "respiration_rate": rng.normal(16, 2, n),
        "insulin": rng.normal(85, 18, n),
    })

    labels = np.zeros(n, dtype=int)

    print(f"Healthy rows={len(healthy)}")

    return healthy, labels
def _imputer_values(X_df):
    values = dict(REFERENCE_VALUES)
    medians = X_df[BIOMARKER_FEATURES].median(numeric_only=True).to_dict()
    for feature, median in medians.items():
        if np.isfinite(median):
            values[feature] = float(median)
    return values


def preprocess_features(X_df, scaler=None, imputer_values=None):
    aligned = fill_biomarker_frame(X_df, imputer_values)
    raw = aligned.to_numpy(dtype=np.float32)
    if scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(raw)
    else:
        scaled = scaler.transform(raw)
    scaled = np.nan_to_num(scaled).astype(np.float32)
    print("DEBUG normalized biomarkers:")
    for idx, feature in enumerate(BIOMARKER_FEATURES):
        print(
            f"  {feature}: raw_mean={raw[:, idx].mean():.3f}, "
            f"scaled_mean={scaled[:, idx].mean():.3f}, scaled_std={scaled[:, idx].std():.3f}"
        )
    return scaled, raw, scaler


def _balance_classes(X_df, y):
    unique_classes, counts = np.unique(y, return_counts=True)
    max_count = int(counts.max())
    balanced_X, balanced_y = [], []
    print(f"Balancing classes to {max_count} rows per class via deterministic oversampling")
    for cls in range(NUM_CLASSES):
        X_cls = X_df[y == cls]
        y_cls = y[y == cls]
        if len(X_cls) == 0:
            print(f"WARNING: class {CLASS_NAMES[cls]} absent before balancing")
            continue
        X_res, y_res = resample(
            X_cls,
            y_cls,
            replace=True,
            n_samples=max_count,
            random_state=RANDOM_STATE + cls,
        )
        balanced_X.append(X_res)
        balanced_y.append(y_res)
    return pd.concat(balanced_X, ignore_index=True), np.concatenate(balanced_y).astype(int)


def main():
    loaders = [generate_healthy_samples,load_leukemia, load_diabetes, load_heart, load_sepsis]
    X_parts, y_parts = [], []
    for loader in loaders:
        X, y = loader()
        X_parts.append(X)
        y_parts.append(y)

    X_all = pd.concat(X_parts, ignore_index=True)
    y_all = np.concatenate(y_parts).astype(int)
    X_all = fill_biomarker_frame(X_all, REFERENCE_VALUES)

    counts = {CLASS_NAMES[i]: int((y_all == i).sum()) for i in range(NUM_CLASSES)}
    print(f"Class distribution before balancing: {counts}")

    X_balanced, y_balanced = _balance_classes(X_all, y_all)
    imputer = _imputer_values(X_balanced)
    X_scaled, X_raw, scaler = preprocess_features(X_balanced, imputer_values=imputer)

    print("Generating deterministic biomarker-driven waveforms...")
    X_signals = process_batch_to_signals(
        X_scaled,
        labels=None,
        seq_length=SEQ_LENGTH,
        seed=RANDOM_STATE,
        raw_features=X_raw,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_signals,
        y_balanced,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_balanced,
    )

    os.makedirs(PROCESSED_PATH.parent, exist_ok=True)
    with open(PROCESSED_PATH, "wb") as f:
        pickle.dump((X_train, X_test, y_train, y_test), f)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(
            {
                "class_names": CLASS_NAMES,
                "num_classes": NUM_CLASSES,
                "seq_length": SEQ_LENGTH,
                "biomarker_features": BIOMARKER_FEATURES,
                "reference_values": REFERENCE_VALUES,
                "imputer_values": imputer,
                "scaler": scaler,
            },
            f,
        )

    balanced_counts = {CLASS_NAMES[i]: int((y_balanced == i).sum()) for i in range(NUM_CLASSES)}
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Class distribution after balancing: {balanced_counts}")
    print(f"Saved processed tensors to {PROCESSED_PATH}")
    print(f"Saved preprocessing metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
