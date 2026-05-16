from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd


CLASS_NAMES = ["Healthy", "Leukemia", "Diabetes", "Heart Disease", "Sepsis"]
NUM_CLASSES = len(CLASS_NAMES)

BIOMARKER_FEATURES = [
    "glucose",
    "wbc",
    "rbc",
    "hemoglobin",
    "platelets",
    "lactate",
    "cholesterol",
    "hr",
    "o2sat",
    "bp_systolic",
    "bp_diastolic",
    "creatinine",
    "temperature",
    "respiration_rate",
    "insulin",
]

REFERENCE_VALUES = {
    "glucose": 95.0,
    "wbc": 7.0,
    "rbc": 4.8,
    "hemoglobin": 14.0,
    "platelets": 250.0,
    "lactate": 1.2,
    "cholesterol": 180.0,
    "hr": 72.0,
    "o2sat": 98.0,
    "bp_systolic": 120.0,
    "bp_diastolic": 80.0,
    "creatinine": 1.0,
    "temperature": 36.8,
    "respiration_rate": 16.0,
    "insulin": 80.0,
}

ALIASES = {
    "glucose": {"glucose", "glu", "blood_glucose"},
    "wbc": {"wbc", "wbc_count", "white_blood_cells", "whitebloodcells"},
    "rbc": {"rbc", "rbc_count", "red_blood_cells", "redbloodcells"},
    "hemoglobin": {"hemoglobin", "haemoglobin", "hemoglobin_level", "hgb", "hb"},
    "platelets": {"platelets", "platelet_count", "plt"},
    "lactate": {"lactate", "lactic_acid"},
    "cholesterol": {"cholesterol", "chol", "serum_cholesterol"},
    "hr": {"hr", "heart_rate", "heartrate", "thalach"},
    "o2sat": {"o2sat", "spo2", "oxygen_saturation", "oxygen_saturation_percent"},
    "bp_systolic": {"bp_systolic", "bp_sys", "sbp", "trestbps", "systolic_bp"},
    "bp_diastolic": {"bp_diastolic", "bp_dia", "dbp", "diastolic_bp", "bloodpressure"},
    "creatinine": {"creatinine", "serum_creatinine"},
    "temperature": {"temperature", "temp", "body_temperature"},
    "respiration_rate": {"respiration_rate", "resp", "respiratory_rate"},
    "insulin": {"insulin", "serum_insulin"},
}


@dataclass(frozen=True)
class BiomarkerScore:
    probabilities: np.ndarray
    contributions: Dict[str, Dict[str, float]]


def canonicalize_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("%", "percent")
    )


def safe_float(value, default=np.nan) -> float:
    try:
        if pd.isna(value):
            return float(default)
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return float(default)


def standardize_dataframe(
    df: pd.DataFrame,
    defaults: Mapping[str, float] | None = None,
    include_only: Iterable[str] | None = None,
) -> pd.DataFrame:
    defaults = dict(defaults or REFERENCE_VALUES)
    include = list(include_only or BIOMARKER_FEATURES)
    standardized = pd.DataFrame(index=df.index)
    source_map = {canonicalize_name(col): col for col in df.columns}

    for feature in include:
        values = None
        for alias in ALIASES.get(feature, {feature}):
            source = source_map.get(canonicalize_name(alias))
            if source is not None:
                values = pd.to_numeric(df[source], errors="coerce")
                break
        standardized[feature] = np.nan if values is None else values

    if "wbc" in standardized and standardized["wbc"].median(skipna=True) > 100:
        standardized["wbc"] = standardized["wbc"] / 1000.0
    if "platelets" in standardized and standardized["platelets"].median(skipna=True) > 2000:
        standardized["platelets"] = standardized["platelets"] / 1000.0
    if "temperature" in standardized and standardized["temperature"].median(skipna=True) > 80:
        standardized["temperature"] = (standardized["temperature"] - 32.0) * 5.0 / 9.0

    return standardized.fillna(defaults)


def row_to_raw_vector(
    row: Mapping[str, object],
    defaults: Mapping[str, float] | None = None,
) -> np.ndarray:

    defaults = dict(defaults or REFERENCE_VALUES)

    normalized_row = {
        canonicalize_name(k): v
        for k, v in dict(row).items()
    }

    vector = []

    for feature in BIOMARKER_FEATURES:

        value = None

        for alias in ALIASES.get(feature, {feature}):

            key = canonicalize_name(alias)

            if key in normalized_row:
                value = normalized_row[key]
                break

        vector.append(safe_float(value, defaults[feature]))

    # Normalize hospital-scale WBC
    wbc_idx = BIOMARKER_FEATURES.index("wbc")

    if vector[wbc_idx] > 100:
        vector[wbc_idx] = vector[wbc_idx] / 1000.0

    # Normalize hospital-scale platelets
    platelet_idx = BIOMARKER_FEATURES.index("platelets")

    if vector[platelet_idx] > 2000:
        vector[platelet_idx] = vector[platelet_idx] / 1000.0

    return np.asarray(vector, dtype=np.float32)


def fill_biomarker_frame(df: pd.DataFrame, imputer_values: Mapping[str, float] | None = None) -> pd.DataFrame:
    values = dict(REFERENCE_VALUES)
    if imputer_values:
        values.update({k: float(v) for k, v in imputer_values.items()})
    aligned = df.reindex(columns=BIOMARKER_FEATURES)
    return aligned.apply(pd.to_numeric, errors="coerce").fillna(values)


def _high(value: float, threshold: float, span: float) -> float:
    return float(np.clip((value - threshold) / span, 0.0, 1.0))


def _low(value: float, threshold: float, span: float) -> float:
    return float(np.clip((threshold - value) / span, 0.0, 1.0))

def biomarker_score_from_raw(raw_vector: np.ndarray) -> BiomarkerScore:

    raw = dict(
        zip(
            BIOMARKER_FEATURES,
            np.nan_to_num(raw_vector.astype(float))
        )
    )

    print("========== RAW BIOMARKERS ==========")

    for k, v in raw.items():
        print(k, "=", v)

    leukemia_parts = {
        "high_wbc": _high(raw["wbc"], 15.0, 40.0),
        "platelet_abnormality": max(
            _low(raw["platelets"], 150.0, 90.0),
            _high(raw["platelets"], 450.0, 350.0),
        ),
        "low_hemoglobin": _low(raw["hemoglobin"], 10.5, 3.5),
        "rbc_abnormality": _low(raw["rbc"], 3.5, 1.0),
    }

    diabetes_parts = {
        "high_glucose": _high(raw["glucose"], 126.0, 170.0),
        "high_insulin": _high(raw["insulin"], 160.0, 300.0),
        "bp_metabolic_stress": _high(raw["bp_systolic"], 135.0, 55.0),
    }

    heart_parts = {
        "high_cholesterol": _high(raw["cholesterol"], 240.0, 140.0),
        "high_systolic_bp": _high(raw["bp_systolic"], 145.0, 55.0),
        "high_diastolic_bp": _high(raw["bp_diastolic"], 95.0, 30.0),
        "tachycardia": _high(raw["hr"], 100.0, 45.0),
    }

    sepsis_parts = {
        "high_lactate": _high(raw["lactate"], 3.5, 4.0),
        "tachycardia": _high(raw["hr"], 100.0, 45.0),
        "low_o2sat": _low(raw["o2sat"], 93.0, 10.0),
        "high_respiration": _high(raw["respiration_rate"], 22.0, 18.0),
        "fever": _high(raw["temperature"], 38.0, 3.0),
        "high_wbc": _high(raw["wbc"], 12.0, 28.0),
    }

    leukemia_score = (
        0.38 * leukemia_parts["high_wbc"]
        + 0.25 * leukemia_parts["platelet_abnormality"]
        + 0.22 * leukemia_parts["low_hemoglobin"]
        + 0.15 * leukemia_parts["rbc_abnormality"]
    )

    if raw["wbc"] < 15:
        leukemia_score *= 0.2

    diabetes_score = (
        0.88 * diabetes_parts["high_glucose"]
        + 0.16 * diabetes_parts["high_insulin"]
        + 0.10 * diabetes_parts["bp_metabolic_stress"]
    )

    if raw["glucose"] < 140:
        diabetes_score *= 0.25

    heart_score = (
        0.40 * heart_parts["high_cholesterol"]
        + 0.30 * heart_parts["high_systolic_bp"]
        + 0.15 * heart_parts["high_diastolic_bp"]
        + 0.15 * heart_parts["tachycardia"]
    )

    if raw["cholesterol"] < 240:
        heart_score *= 0.35

    if raw["bp_systolic"] < 145:
        heart_score *= 0.5

    sepsis_score = (
        0.45 * sepsis_parts["high_lactate"]
        + 0.25 * sepsis_parts["low_o2sat"]
        + 0.20 * sepsis_parts["tachycardia"]
        + 0.10 * sepsis_parts["high_wbc"]
    )

    if raw["lactate"] < 3.5:
        sepsis_score *= 0.2

    if raw["o2sat"] > 93:
        sepsis_score *= 0.4

    disease_scores = np.array(
        [
            0.0,
            leukemia_score,
            diabetes_score,
            heart_score,
            sepsis_score,
        ],
        dtype=np.float64,
    )

    abnormality = float(
        np.clip(np.max(disease_scores[1:]), 0.0, 1.0)
    )

    healthy_penalty = (
    sepsis_score
    + leukemia_score
    + diabetes_score
    + heart_score
)

    disease_scores[0] = max(
    0.01,
    0.15 - 0.9 * healthy_penalty,
)

    logits = np.array(
        [0.6, 3.0, 3.0, 3.0, 4.2]
    ) * disease_scores

    logits -= logits.max()

    probs = np.exp(logits)
    probs = probs / probs.sum()

    print("========== DISEASE SCORES ==========")
    print("Leukemia:", leukemia_score)
    print("Diabetes:", diabetes_score)
    print("Heart:", heart_score)
    print("Sepsis:", sepsis_score)
    print("Healthy:", disease_scores[0])

    print("========== FINAL PROBS ==========")

    for i, p in enumerate(probs):
        print(CLASS_NAMES[i], "=", float(p))

    return BiomarkerScore(
        probabilities=probs.astype(np.float32),
        contributions={
            "Leukemia": leukemia_parts,
            "Diabetes": diabetes_parts,
            "Heart Disease": heart_parts,
            "Sepsis": sepsis_parts,
        },
    )
def waveform_statistics(signal: np.ndarray) -> Dict[str, float]:

    signal = np.asarray(signal, dtype=float).reshape(-1)

    z = (signal - signal.mean()) / (signal.std() + 1e-6)

    diff = np.diff(z, prepend=z[0])

    fft = np.abs(np.fft.rfft(z))
    freqs = np.fft.rfftfreq(z.size, d=1 / z.size)

    def band(lo, hi):
        mask = (freqs >= lo) & (freqs <= hi)
        return float(fft[mask].mean()) if np.any(mask) else 0.0

    return {
        "mean": float(signal.mean()),
        "std": float(signal.std()),
        "min": float(signal.min()),
        "max": float(signal.max()),
        "volatility": float(np.std(diff)),
        "burstiness": float(np.percentile(np.abs(z), 97)),
        "plateau": float(max(z[145:245].mean(), z[315:395].mean())),
        "low_band_energy": band(1, 4),
        "cardiac_band_energy": band(4, 8),
        "chaos_band_energy": band(8, 22),
    }


def waveform_score_from_stats(stats: Mapping[str, float]) -> np.ndarray:

    total_band = (
        stats["low_band_energy"]
        + stats["cardiac_band_energy"]
        + stats["chaos_band_energy"]
        + 1e-6
    )

    low_rel = stats["low_band_energy"] / total_band
    cardiac_rel = stats["cardiac_band_energy"] / total_band
    chaos_rel = stats["chaos_band_energy"] / total_band

    plateau = max(stats["plateau"], 0.0)

    healthy = max(
        0.10,
        2.4
        - 0.12 * stats["burstiness"]
        - 0.25 * stats["volatility"]
        - 0.10 * plateau
    )

    leukemia = max(
        0.0,
        0.08 * stats["burstiness"]
        + 0.06 * low_rel
    )

    diabetes = max(
        0.0,
        1.35 * plateau
        + 0.08 * low_rel
    )

    heart = max(
        0.0,
        1.10 * cardiac_rel
        + 0.05 * stats["burstiness"]
    )

    sepsis = max(
        0.0,
        1.35 * stats["volatility"]
        + 1.10 * chaos_rel
    )

    scores = np.asarray(
        [healthy, leukemia, diabetes, heart, sepsis],
        dtype=np.float64,
    )

    scores = np.clip(scores, 0.0, None)

    temperature = 0.42

    exp = np.exp(scores / temperature)

    return (exp / (exp.sum() + 1e-9)).astype(np.float32)


def hybrid_probabilities(
    biomarker_probs: np.ndarray,
    waveform_probs: np.ndarray,
    cnn_probs: np.ndarray | None = None,
    weights=(0.92, 0.08, 0.0),
) -> np.ndarray:

    biomarker_probs = np.asarray(
        biomarker_probs,
        dtype=np.float32,
    )

    waveform_probs = np.asarray(
        waveform_probs,
        dtype=np.float32,
    )

    combined = (
        weights[0] * biomarker_probs
        + weights[1] * waveform_probs
    )

    disease_idx = int(np.argmax(combined[1:]) + 1)

    if combined[disease_idx] > combined[0]:
        combined[disease_idx] *= 1.35
        combined[0] *= 0.55

    combined = np.clip(combined, 1e-8, None)

    return (combined / combined.sum()).astype(np.float32)