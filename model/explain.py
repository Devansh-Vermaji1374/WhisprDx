import pickle

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from config import CLASS_NAMES, MODEL_PATH, NUM_CLASSES, PROCESSED_DATA_PATH, SEQ_LENGTH, SHAP_IMAGE_PATH
from model import WhisperDxModel


def _select_shap_values(shap_values, sample_idx, pred_class):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[pred_class][sample_idx, 0, :], dtype=float)
    values = np.asarray(shap_values)
    if values.ndim == 4:
        return values[sample_idx, 0, :, pred_class].astype(float)
    if values.ndim == 3:
        return values[sample_idx, 0, :].astype(float)
    return values.reshape(-1).astype(float)[:SEQ_LENGTH]


def _gradient_attribution(model, sample):
    sample = sample.clone().detach().requires_grad_(True)
    output = model(sample)
    pred_class = int(torch.argmax(output, dim=1).item())
    score = output[0, pred_class]
    model.zero_grad(set_to_none=True)
    score.backward()
    attribution = (sample.grad.detach().cpu().numpy()[0, 0, :] * sample.detach().cpu().numpy()[0, 0, :])
    return attribution, pred_class


def _plot_explanation(signal, attribution, pred_class, method):
    attribution = np.nan_to_num(np.asarray(attribution, dtype=float))
    vmax = max(abs(float(np.min(attribution))), abs(float(np.max(attribution))), 1e-6)
    norm = plt.Normalize(-vmax, vmax)
    colors = plt.cm.coolwarm(norm(attribution))

    plt.figure(figsize=(11, 4.5))
    plt.plot(signal, label="Biomarker-driven waveform", color="#2563eb", linewidth=1.5)
    plt.scatter(range(len(signal)), signal, color=colors, zorder=5, s=10)
    plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="coolwarm"), label="Attribution impact", ax=plt.gca())
    plt.title(f"{method} Signal Explanation: {CLASS_NAMES[pred_class]}")
    plt.xlabel("Sensor time step")
    plt.ylabel("Normalized amplitude")
    plt.tight_layout()
    plt.savefig(SHAP_IMAGE_PATH, dpi=150)
    plt.close()
    print(f"Saved {SHAP_IMAGE_PATH}")


def explain_model():
    print("Loading data for SHAP/explainability...")
    with open(PROCESSED_DATA_PATH, "rb") as f:
        X_train, X_test, _, _ = pickle.load(f)

    # CPU avoids the cuDNN LSTM backward limitation that breaks SHAP DeepExplainer on CUDA.
    device = torch.device("cpu")
    model = WhisperDxModel(num_classes=NUM_CLASSES, seq_length=SEQ_LENGTH).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    background = torch.tensor(X_train[:24], dtype=torch.float32, device=device)
    test_samples = torch.tensor(X_test[:3], dtype=torch.float32, device=device)
    sample_idx = 0
    test_sample_np = X_test[sample_idx, 0, :]

    with torch.no_grad():
        output = model(test_samples[sample_idx : sample_idx + 1])
        pred_class = int(torch.argmax(output, dim=1).item())

    method = "SHAP"
    try:
        print("Running SHAP DeepExplainer on CPU...")
        explainer = shap.DeepExplainer(model, background)
        shap_values = explainer.shap_values(test_samples, check_additivity=False)
        attribution = _select_shap_values(shap_values, sample_idx, pred_class)
    except Exception as exc:
        method = "Gradient fallback"
        print(f"SHAP failed, using gradient attribution fallback: {exc}")
        attribution, pred_class = _gradient_attribution(model, test_samples[sample_idx : sample_idx + 1])

    print(f"Sample predicted as {CLASS_NAMES[pred_class]}")
    _plot_explanation(test_sample_np, attribution, pred_class, method)


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    explain_model()
