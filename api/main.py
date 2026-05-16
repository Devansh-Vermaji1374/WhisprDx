import os
import sys

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
DATA_DIR = os.path.join(ROOT_DIR, "data")
for path in (MODEL_DIR, DATA_DIR):
    if path not in sys.path:
        sys.path.append(path)

from data.biomarker_schema import (
    CLASS_NAMES,
    NUM_CLASSES,
    hybrid_probabilities,
    waveform_score_from_stats,
    waveform_statistics,
)
from data.blood_report_engine import BloodReportEngine
from model.config import MODEL_PATH, SEQ_LENGTH
from model.model import WhisperDxModel
from data.simulate_sensor import simulate_nano_sensor_signal


app = FastAPI(title="WhisperDx API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WhisperDxModel(num_classes=NUM_CLASSES, seq_length=SEQ_LENGTH).to(device)
MODEL_LOADED = False
report_engine = BloodReportEngine()

if MODEL_PATH.exists():
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        MODEL_LOADED = True
    except RuntimeError as exc:
        print("Warning: existing model is incompatible with the current five-class setup. Retrain with model/train.py.")
        print(exc)
else:
    print("Warning: model not found at", MODEL_PATH)


class SensorData(BaseModel):
    signal: list[float]


class BloodReportData(BaseModel):
    biomarkers: dict[str, float | int | str]


def _signal_array(signal):
    if len(signal) != SEQ_LENGTH:
        raise HTTPException(status_code=400, detail=f"Signal must be exactly {SEQ_LENGTH} points long")
    arr = np.asarray(signal, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise HTTPException(status_code=400, detail="Signal contains non-finite values")
    return arr


def _cnn_probs(signal):
    if not MODEL_LOADED:
        return None
    input_tensor = torch.tensor(signal, dtype=torch.float32).reshape(1, 1, SEQ_LENGTH).to(device)
    print(f"DEBUG tensor shape: {tuple(input_tensor.shape)}")
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1).squeeze().cpu().numpy()
    print(f"DEBUG CNN probabilities: {dict(zip(CLASS_NAMES, [round(float(p), 4) for p in probs]))}")
    return probs.astype(np.float32)


def _predict_signal_only(signal):
    stats = waveform_statistics(signal)
    waveform_probs = waveform_score_from_stats(stats)
    cnn_probs = _cnn_probs(signal)
    if cnn_probs is None:
        final = waveform_probs
        mode = "waveform-only"
    else:
        neutral_biomarkers = np.ones(NUM_CLASSES, dtype=np.float32) / NUM_CLASSES
        final = hybrid_probabilities(neutral_biomarkers, waveform_probs, cnn_probs, weights=(0.0, 0.6, 0.4))
        mode = "cnn-lstm + waveform"
    print(f"DEBUG waveform statistics: {stats}")
    print(f"DEBUG final probabilities: {dict(zip(CLASS_NAMES, [round(float(p), 4) for p in final]))}")
    return final, mode, stats


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": MODEL_LOADED,
        "classes": CLASS_NAMES,
        "mode": "hybrid-cnn-lstm" if MODEL_LOADED else "hybrid-rules",
    }


@app.post("/predict")
def predict(data: SensorData):
    signal = _signal_array(data.signal)
    probs, mode, _ = _predict_signal_only(signal)
    pred_idx = int(np.argmax(probs))
    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "mode": mode,
        "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
    }


@app.post("/risk-score")
def risk_score(data: SensorData):
    signal = _signal_array(data.signal)
    probs, _, _ = _predict_signal_only(signal)
    return {CLASS_NAMES[i]: float(probs[i] * 100) for i in range(NUM_CLASSES)}


@app.post("/predict-blood-report")
def predict_blood_report(data: BloodReportData):
    df = pd.DataFrame([data.biomarkers])
    is_valid, error = report_engine.validate_csv(df)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)
    result = report_engine.hybrid_prediction(df.iloc[0], simulate_nano_sensor_signal)
    cnn_probs = _cnn_probs(result["waveform"])
    final_probs = hybrid_probabilities(result["biomarker_probs"], result["waveform_probs"], cnn_probs)
    pred_idx = int(np.argmax(final_probs))
    print(f"DEBUG biomarker contributions: {result['biomarker_contributions']}")
    print(f"DEBUG final probabilities: {dict(zip(CLASS_NAMES, [round(float(p), 4) for p in final_probs]))}")
    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(final_probs[pred_idx]),
        "mode": "0.5 biomarker + 0.3 waveform + 0.2 cnn" if cnn_probs is not None else "0.625 biomarker + 0.375 waveform",
        "probabilities": {CLASS_NAMES[i]: float(final_probs[i]) for i in range(NUM_CLASSES)},
        "biomarker_probabilities": {CLASS_NAMES[i]: float(result["biomarker_probs"][i]) for i in range(NUM_CLASSES)},
        "waveform_probabilities": {CLASS_NAMES[i]: float(result["waveform_probs"][i]) for i in range(NUM_CLASSES)},
        "waveform_statistics": result["waveform_stats"],
        "biomarker_contributions": result["biomarker_contributions"],
        "normalized_biomarkers": {
            name: float(value) for name, value in zip(report_engine.features, result["normalized"])
        },
    }
