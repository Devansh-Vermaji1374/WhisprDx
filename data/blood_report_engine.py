import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from biomarker_schema import (
    BIOMARKER_FEATURES,
    CLASS_NAMES,
    REFERENCE_VALUES,
    biomarker_score_from_raw,
    hybrid_probabilities,
    row_to_raw_vector,
    waveform_score_from_stats,
    waveform_statistics,
)


class BloodReportEngine:
    def __init__(self):
        self.scaler = None
        self.imputer_values = dict(REFERENCE_VALUES)
        self.features = list(BIOMARKER_FEATURES)
        self.load_metadata()

    def load_metadata(self):
        meta_path = Path(__file__).resolve().parent / "preprocess_metadata.pkl"
        if not meta_path.exists():
            print(f"DEBUG: metadata not found at {meta_path}; using reference biomarker values")
            return
        try:
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            scaler = meta.get("scaler")
            expected = len(BIOMARKER_FEATURES)
            if scaler is not None and getattr(scaler, "n_features_in_", expected) == expected:
                self.scaler = scaler
            else:
                print("DEBUG: ignoring stale scaler metadata; run data/preprocess.py to refresh it")
            self.imputer_values.update(meta.get("imputer_values", {}))
            features = meta.get("biomarker_features", self.features)
            if list(features) == BIOMARKER_FEATURES:
                self.features = features
            print(f"DEBUG: loaded scaler and biomarker metadata from {meta_path}")
        except Exception as exc:
            print(f"DEBUG: error loading preprocessing metadata: {exc}")

    def validate_csv(self, df: pd.DataFrame):
        if df.empty:
            return False, "CSV has no rows."
        raw = self.extract_raw_vector(df.iloc[0])
        finite_count = int(np.isfinite(raw).sum())
        if finite_count < 4:
            return False, "CSV must contain at least four recognizable blood biomarkers."
        return True, ""

    def extract_raw_vector(self, df_row):
        return row_to_raw_vector(df_row, defaults=self.imputer_values)

    def normalize_vector(self, raw_vector):
        raw_vector = np.asarray(raw_vector, dtype=np.float32).reshape(1, -1)
        if self.scaler is None:
            ref = np.asarray([REFERENCE_VALUES[f] for f in BIOMARKER_FEATURES], dtype=np.float32)
            scaled = (raw_vector - ref) / np.maximum(np.abs(ref) * 0.18, 1.0)
            return scaled.flatten().astype(np.float32)
        return self.scaler.transform(raw_vector).flatten().astype(np.float32)

    def row_to_model_inputs(self, df_row):
        raw = self.extract_raw_vector(df_row)
        scaled = self.normalize_vector(raw)
        biomarker_score = biomarker_score_from_raw(raw)
        return raw, scaled, biomarker_score

    def generate_waveform(self, df_row, simulate_fn, label=None):
        raw, scaled, biomarker_score = self.row_to_model_inputs(df_row)
        print("DEBUG normalized biomarker values:")
        for name, raw_value, scaled_value in zip(BIOMARKER_FEATURES, raw, scaled):
            print(f"  {name}: raw={raw_value:.3f}, normalized={scaled_value:.3f}")
        print(
            "DEBUG biomarker probabilities: "
            + str({CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(biomarker_score.probabilities)})
        )
        waveform = simulate_fn(scaled, seq_length=500, label=None, raw_features=raw)
        stats = waveform_statistics(waveform)
        print(f"DEBUG waveform statistics: {stats}")
        return waveform

    def hybrid_prediction(self, df_row, simulate_fn, cnn_probs=None):

        raw = self.extract_raw_vector(df_row)

        print("========== ENGINE RAW ==========")
        print(raw)

        scaled = self.normalize_vector(raw)

        biomarker_score = biomarker_score_from_raw(raw)

        print("========== BIOMARKER PROBS ==========")
        print(biomarker_score.probabilities)

        waveform = simulate_fn(
            scaled,
            seq_length=500,
            label=None,
            raw_features=raw,
        )

        stats = waveform_statistics(waveform)

        waveform_probs = waveform_score_from_stats(stats)

        print("========== WAVEFORM PROBS ==========")
        print(waveform_probs)

    # Strongly favor biomarkers
        final_probs = (
        0.92 * biomarker_score.probabilities
        + 0.08 * waveform_probs
    )

        disease_idx = int(np.argmax(final_probs[1:]) + 1)

        if final_probs[disease_idx] > final_probs[0]:
            final_probs[disease_idx] *= 1.35
            final_probs[0] *= 0.50

        final_probs = final_probs / final_probs.sum()

        print("========== FINAL ==========")
        print(final_probs)

        return {
            "raw": raw,
            "normalized": scaled,
            "waveform": waveform,
        "waveform_stats": stats,
        "biomarker_probs": biomarker_score.probabilities,
        "biomarker_contributions": biomarker_score.contributions,
        "waveform_probs": waveform_probs,
        "final_probs": final_probs,
    }