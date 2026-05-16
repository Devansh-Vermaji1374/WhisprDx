"""
Deterministic biomarker-to-waveform engine for WhisperDx.

The signal is a reproducible representation of abnormal blood-report patterns.
It intentionally avoids label forcing during inference: disease-like regions are
created from biomarker severity, not from an injected diagnosis.
"""

import numpy as np

from biomarker_schema import BIOMARKER_FEATURES, CLASS_NAMES, REFERENCE_VALUES, biomarker_score_from_raw


FEATURE_INDEX = {name: i for i, name in enumerate(BIOMARKER_FEATURES)}


def _seed_from_values(values):
    vec = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    quantized = np.round(vec * 1000).astype(np.int64)
    weights = np.arange(17, 17 + len(quantized), dtype=np.int64)
    return int(np.abs(np.sum(quantized * weights)) % (2**31 - 1))


def _pulse(t, center, width, amplitude):
    return amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)


def _smooth_step(t, start, end):
    left = 1.0 / (1.0 + np.exp(-(t - start) * 80))
    right = 1.0 / (1.0 + np.exp((t - end) * 80))
    return left * right


def _score_value(contributions, disease, key):
    return float(contributions.get(disease, {}).get(key, 0.0))


def _base_waveform(scaled, t):
    signal = 0.045 * np.sin(2 * np.pi * 1.05 * t)
    signal += 0.020 * np.sin(2 * np.pi * 2.4 * t + 0.35)
    for i, value in enumerate(scaled[: len(BIOMARKER_FEATURES)]):
        amplitude = 0.012 * np.tanh(value)
        frequency = 0.45 + (i % 6) * 0.34
        phase = (i % 7) * np.pi / 9
        signal += amplitude * np.sin(2 * np.pi * frequency * t + phase)
    return signal


def simulate_nano_sensor_signal(
    tabular_features,
    seq_length=500,
    label=None,
    rng=None,
    raw_features=None,
):

    scaled = np.nan_to_num(
        np.asarray(tabular_features, dtype=float),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if raw_features is None:
        ref = np.asarray(
            [REFERENCE_VALUES[f] for f in BIOMARKER_FEATURES],
            dtype=float,
        )

        raw = ref + scaled[: len(ref)] * np.maximum(
            np.abs(ref) * 0.18,
            1.0,
        )
    else:
        raw = np.nan_to_num(
            np.asarray(raw_features, dtype=float),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    seed = _seed_from_values(raw)
    local_rng = np.random.default_rng(seed)

    t = np.linspace(0, 1, seq_length, dtype=np.float64)

    signal = 0.018 * np.sin(2 * np.pi * 0.9 * t)
    signal += 0.010 * np.sin(2 * np.pi * 1.8 * t + 0.25)

    score = biomarker_score_from_raw(raw)
    c = score.contributions

    glucose = _score_value(c, "Diabetes", "high_glucose")
    insulin = _score_value(c, "Diabetes", "high_insulin")

    diabetes_strength = max(
        glucose,
        0.45 * glucose + 0.25 * insulin,
    )

    signal += diabetes_strength * (
        0.08 * _smooth_step(t, 0.32, 0.50)
        + 0.06 * _smooth_step(t, 0.68, 0.82)
    )

    wbc = _score_value(c, "Leukemia", "high_wbc")
    platelet = _score_value(c, "Leukemia", "platelet_abnormality")
    low_hgb = _score_value(c, "Leukemia", "low_hemoglobin")

    leukemia_strength = 0.0

    if wbc > 0.60:
        leukemia_strength += wbc

    if platelet > 0.55:
        leukemia_strength += platelet

    if low_hgb > 0.55:
        leukemia_strength += low_hgb

    leukemia_strength = min(leukemia_strength, 1.2)

    spike_count = 2 if leukemia_strength < 0.7 else 5

    spike_centers = np.linspace(0.20, 0.80, spike_count)

    for idx, center in enumerate(spike_centers):

        jitter = local_rng.uniform(-0.008, 0.008)

        amp = leukemia_strength * (
            0.012 + 0.010 * ((idx % 2) + 1)
        )

        signal += _pulse(
            t,
            center + jitter,
            0.006,
            amp,
        )

    lactate = _score_value(c, "Sepsis", "high_lactate")
    low_o2 = _score_value(c, "Sepsis", "low_o2sat")

    sepsis_strength = max(lactate, low_o2)

    chaotic = (
    0.11 * np.sin(2 * np.pi * 7.0 * t + 0.4)
    + 0.09 * np.sin(2 * np.pi * 13.0 * t + 1.1)
    + 0.05 * np.sin(2 * np.pi * 21.0 * t + 0.7)
)

    signal += sepsis_strength * chaotic

    cholesterol = _score_value(c, "Heart Disease", "high_cholesterol")
    sys_bp = _score_value(c, "Heart Disease", "high_systolic_bp")

    heart_strength = max(cholesterol, sys_bp)

    signal += heart_strength * (
        0.035 * np.sin(2 * np.pi * 4.5 * t)
    )

    abnormality = 1.0 - float(score.probabilities[0])

# Keep healthy signals calm
    if abnormality < 0.20:
        signal *= 0.08

# Stronger disease amplification
    if abnormality > 0.45:
        signal *= (1.0 + 2.2 * abnormality)

# Stronger pathological noise
    noise_scale = (
        0.002
        + 0.025 * abnormality
)

# Extra chaos for sepsis
    if sepsis_strength > 0.45:
        noise_scale += 0.03 * sepsis_strength

    signal += local_rng.normal(
        0.0,
        noise_scale,
        seq_length,
    )

    max_abs = np.max(np.abs(signal))

    if max_abs > 1e-6:
        signal = signal / max_abs

    return np.clip(signal, -1.0, 1.0).astype(np.float32)




def process_batch_to_signals(X_tabular, labels=None, seq_length=500, seed=42, raw_features=None):
    X_tabular = np.asarray(X_tabular, dtype=float)
    raw_features = X_tabular if raw_features is None else np.asarray(raw_features, dtype=float)
    X_signals = np.zeros((X_tabular.shape[0], 1, seq_length), dtype=np.float32)
    for i, row in enumerate(X_tabular):
        X_signals[i, 0, :] = simulate_nano_sensor_signal(
            row,
            seq_length=seq_length,
            label=None,
            rng=None,
            raw_features=raw_features[i],
        )

    print(
        "DEBUG batch: "
        f"shape={X_signals.shape}, mean={X_signals.mean():.4f}, std={X_signals.std():.4f}, "
        f"min={X_signals.min():.4f}, max={X_signals.max():.4f}"
    )
    return X_signals


def simulate_demo_signal(label=0, seq_length=500, seed=7):
    raw = np.asarray([REFERENCE_VALUES[f] for f in BIOMARKER_FEATURES], dtype=np.float32)
    if label == 1:
        raw[FEATURE_INDEX["wbc"]] = 42.0
        raw[FEATURE_INDEX["platelets"]] = 85.0
        raw[FEATURE_INDEX["hemoglobin"]] = 9.2
        raw[FEATURE_INDEX["rbc"]] = 3.4
    elif label == 2:
        raw[FEATURE_INDEX["glucose"]] = 235.0
        raw[FEATURE_INDEX["insulin"]] = 210.0
        raw[FEATURE_INDEX["bp_systolic"]] = 142.0
    elif label == 3:
        raw[FEATURE_INDEX["cholesterol"]] = 285.0
        raw[FEATURE_INDEX["bp_systolic"]] = 165.0
        raw[FEATURE_INDEX["bp_diastolic"]] = 98.0
        raw[FEATURE_INDEX["hr"]] = 96.0
    elif label == 4:
        raw[FEATURE_INDEX["lactate"]] = 4.8
        raw[FEATURE_INDEX["hr"]] = 124.0
        raw[FEATURE_INDEX["o2sat"]] = 88.0
        raw[FEATURE_INDEX["temperature"]] = 39.1
        raw[FEATURE_INDEX["respiration_rate"]] = 30.0
        raw[FEATURE_INDEX["wbc"]] = 18.0

    ref = np.asarray([REFERENCE_VALUES[f] for f in BIOMARKER_FEATURES], dtype=np.float32)
    scaled = (raw - ref) / np.maximum(np.abs(ref) * 0.18, 1.0)
    scaled += (seed % 13) * 0.0001
    return simulate_nano_sensor_signal(scaled, seq_length=seq_length, raw_features=raw)
