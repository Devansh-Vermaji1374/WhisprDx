from datetime import datetime

import numpy as np


DISEASE_INSIGHTS = {
    "Healthy": [
        "Blood biomarkers remain near reference values with a smooth low-volatility waveform.",
        "Hybrid scoring found no dominant metabolic, inflammatory, cardiac, or hematologic signal.",
        "Clinical recommendation: Routine monitoring only in this prototype simulation.",
    ],
    "Leukemia": [
        "CBC-linked abnormalities create inflammatory spike clusters and weakened amplitude windows.",
        "White blood cell, platelet, hemoglobin, and RBC patterns dominate the simulated signal.",
        "Clinical recommendation: Confirm with CBC differential, smear, and hematology review.",
    ],
    "Diabetes": [
        "Elevated metabolic plateau detected with secondary inflammatory stabilization motifs.",
        "Simulated sensor data correlates with high-amplitude glucose-linked signal variations.",
        "Clinical recommendation: Immediate metabolic panel and glycemic stability assessment recommended.",
    ],
    "Heart Disease": [
        "Cardiac oscillatory abnormalities align with cholesterol and blood-pressure stress markers.",
        "CNN-LSTM and waveform statistics detected recurring rhythm-like motifs.",
        "Clinical recommendation: Cardiovascular risk assessment and ECG/lipid follow-up recommended.",
    ],
    "Sepsis": [
        "Extreme volatility and chaotic inflammatory fluctuations observed in the biosensor stream.",
        "High-frequency unstable signal peaks detected across multiple sensor timesteps.",
        "Clinical recommendation: Critical alert; acute inflammatory response protocol verification needed.",
    ],
}


def risk_level(confidence):
    if confidence >= 0.75:
        return "High Risk", "HIGH", "#ef4444"
    if confidence >= 0.45:
        return "Moderate Risk", "MOD", "#f59e0b"
    return "Low Risk", "LOW", "#22c55e"


def _normalize(values):
    values = np.asarray(values, dtype=float)
    values = np.nan_to_num(values)
    span = values.max() - values.min()
    if span < 1e-8:
        return np.zeros_like(values)
    return (values - values.min()) / span


def _rolling_mean(values, window):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def influence_profile(signal, prediction):
    signal = np.asarray(signal, dtype=float)
    z_signal = (signal - signal.mean()) / (signal.std() + 1e-6)
    gradient = np.abs(np.gradient(z_signal))
    amplitude = np.abs(z_signal)
    influence = 0.45 * _normalize(amplitude) + 0.55 * _normalize(gradient)

    if prediction == "Diabetes":
        plateau = np.zeros_like(signal)
        plateau[145:245] = 1.0
        plateau[315:395] = 0.9
        influence += 0.45 * plateau
    elif prediction == "Leukemia":
        influence += 0.55 * (amplitude >= np.percentile(amplitude, 93))
    elif prediction == "Sepsis":
        influence += 0.45 * _normalize(_rolling_mean(gradient, 9))
    elif prediction == "Heart Disease":
        influence += 0.35 * _normalize(_rolling_mean(np.abs(np.diff(z_signal, prepend=z_signal[0])), 7))

    influence = _rolling_mean(influence, 11)
    return _normalize(influence)


def top_influence_regions(profile, count=3, window=36):
    profile = np.asarray(profile, dtype=float)
    candidates = []
    occupied = np.zeros(len(profile), dtype=bool)

    for _ in range(count):
        masked = np.where(occupied, -1, profile)
        center = int(np.argmax(masked))
        if masked[center] < 0:
            break

        start = max(0, center - window // 2)
        end = min(len(profile), center + window // 2)
        occupied[max(0, start - window) : min(len(profile), end + window)] = True
        candidates.append({"start": start, "end": end, "impact": float(profile[start:end].mean())})

    return candidates


def clinical_insights(prediction, confidence, regions, biomarkers=None):
    lines = DISEASE_INSIGHTS.get(prediction, DISEASE_INSIGHTS["Healthy"]).copy()
    if biomarkers:
        lower = {str(k).lower(): v for k, v in biomarkers.items()}
        if prediction == "Diabetes" and "glucose" in lower:
            lines.insert(0, f"Detected metabolic correlation: Glucose level {lower['glucose']} mg/dL linked to plateau volatility.")
        elif prediction == "Sepsis" and "lactate" in lower:
            lines.insert(0, f"Inflammatory alert: Lactate concentration {lower['lactate']} mmol/L correlates with signal chaos.")
        elif prediction == "Leukemia" and "wbc" in lower:
            lines.insert(0, f"Hematology correlation: WBC value {lower['wbc']} aligns with inflammatory spike regions.")

    if regions:
        region_text = ", ".join(f"{item['start']}-{item['end']}" for item in regions[:2])
        lines.insert(1, f"Most influential waveform windows: {region_text}.")
    if confidence < 0.45:
        lines[-1] = "Signal evidence is low-confidence; treat this as a monitoring prompt, not a diagnosis."
    return lines


def realtime_confidence_curve(final_confidence, steps=24):
    x = np.linspace(-3.0, 3.0, steps)
    curve = 1 / (1 + np.exp(-x))
    start = min(0.18, final_confidence * 0.45)
    return start + (final_confidence - start) * curve


def waveform_fingerprint(signal, width=92):
    signal = np.asarray(signal, dtype=float)
    if len(signal) == 0:
        return ""
    indices = np.linspace(0, len(signal) - 1, width).astype(int)
    sampled = _normalize(signal[indices])
    chars = " .:-=+*#%@"
    return "".join(chars[min(int(value * (len(chars) - 1)), len(chars) - 1)] for value in sampled)


def _pdf_escape(text):
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_text_line(text, x, y, size=11, font="F1"):
    return f"BT /{font} {size} Tf {x} {y} Td ({_pdf_escape(text)}) Tj ET"


def build_report_pdf(prediction, confidence, risk_label, insight_lines, signal, risk_scores, generated_at=None, biomarkers=None):
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        _pdf_text_line("WhisperDx Diagnostic Simulation Report", 50, 780, 18),
        _pdf_text_line("Biomarker-Driven CNN-LSTM Prototype", 50, 756, 10),
        _pdf_text_line(f"Generated: {generated_at}", 50, 730, 10),
        _pdf_text_line(f"Prediction: {prediction}", 50, 700, 14),
        _pdf_text_line(f"Confidence: {confidence:.1%}", 50, 680, 12),
        _pdf_text_line(f"Risk Level: {risk_label}", 50, 662, 12),
    ]

    y = 640
    if biomarkers:
        lines.append(_pdf_text_line("Biomarker Summary", 50, y, 13))
        y -= 20
        for key, val in list(biomarkers.items())[:8]:
            lines.append(_pdf_text_line(f"{key}: {val}", 62, y, 10))
            y -= 15
        y -= 10

    lines.append(_pdf_text_line("Clinical AI Insights", 50, y, 13))
    y -= 18
    for insight in insight_lines[:4]:
        lines.append(_pdf_text_line(f"- {insight}", 62, y, 9))
        y -= 14

    lines.append(_pdf_text_line("Risk Profile", 50, y - 10, 13))
    y -= 30
    for label, score in sorted(risk_scores.items(), key=lambda item: item[1], reverse=True):
        lines.append(_pdf_text_line(f"{label}: {float(score):.1f}%", 62, y, 10))
        y -= 15

    lines.append(_pdf_text_line("Waveform Snapshot", 50, y - 10, 13))
    y -= 32
    lines.append(_pdf_text_line(waveform_fingerprint(signal), 50, y, 9, font="F2"))

    content = "\n".join(lines).encode("latin-1", errors="replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF".encode("ascii")
    )
    return bytes(pdf)
