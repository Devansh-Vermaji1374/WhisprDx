import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODEL_DIR = os.path.join(ROOT_DIR, "model")
if DATA_DIR not in sys.path:
    sys.path.append(DATA_DIR)
if MODEL_DIR not in sys.path:
    sys.path.append(MODEL_DIR)

from model.config  import CLASS_NAMES, SEQ_LENGTH, SHAP_IMAGE_PATH
from data.biomarker_schema import (
    BIOMARKER_FEATURES,
    REFERENCE_VALUES,
    biomarker_score_from_raw,
    hybrid_probabilities,
    row_to_raw_vector,
    waveform_score_from_stats,
    waveform_statistics,
)
from data.blood_report_engine import BloodReportEngine
from premium_features import (
    build_report_pdf,
    clinical_insights,
    influence_profile,
    realtime_confidence_curve,
    risk_level,
    top_influence_regions,
)
from data.simulate_sensor import simulate_demo_signal, simulate_nano_sensor_signal

report_engine = BloodReportEngine()


API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="WhisperDx", layout="wide")

st.markdown(
    """
<style>
    .stApp {
        background:
            linear-gradient(135deg, #070b12 0%, #111827 45%, #101418 100%);
        color: #f8fafc;
    }
    h1, h2, h3 { letter-spacing: 0; }
    .hero {
        padding: 18px 0 8px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
        margin-bottom: 18px;
    }
    .eyebrow {
        color: #67e8f9;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .result-panel {
        border: 1px solid rgba(148, 163, 184, 0.26);
        background: rgba(15, 23, 42, 0.72);
        border-radius: 8px;
        padding: 18px;
        box-shadow: 0 0 24px rgba(103, 232, 249, 0.08);
    }
    .metric-label { color: #94a3b8; font-size: 0.8rem; }
    .metric-value { color: #f8fafc; font-size: 1.8rem; font-weight: 800; }
    .risk-badge {
        border: 1px solid;
        border-radius: 999px;
        display: inline-flex;
        gap: 8px;
        align-items: center;
        padding: 8px 14px;
        font-weight: 800;
        margin: 12px 0 4px 0;
        background: rgba(15, 23, 42, 0.72);
    }
    .insight-box {
        border-left: 3px solid #67e8f9;
        background: rgba(15, 23, 42, 0.58);
        padding: 12px 14px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .arch-step {
        border: 1px solid rgba(103, 232, 249, 0.3);
        border-radius: 8px;
        padding: 10px;
        margin: 8px 0;
        background: rgba(2, 6, 23, 0.45);
    }
    .status-ok { color: #4ade80; font-weight: 700; }
    .status-warn { color: #fbbf24; font-weight: 700; }
    .stButton>button {
        border-radius: 8px;
        min-height: 46px;
        font-weight: 800;
    }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
</style>
""",
    unsafe_allow_html=True,
)


def get_api_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=1.5).json()
    except requests.exceptions.RequestException:
        return {"status": "offline", "model_loaded": False, "mode": "local-demo"}


def local_demo_risk(signal):
    probs = waveform_score_from_stats(waveform_statistics(signal))
    return {CLASS_NAMES[i]: float(probs[i] * 100) for i in range(len(CLASS_NAMES))}


def calibrated_demo_risk(model_risk, signal):
    demo_risk = local_demo_risk(signal)
    if not model_risk:
        return demo_risk

    calibrated = {}
    for label in CLASS_NAMES:
        model_value = float(model_risk.get(label, 0))
        demo_value = float(demo_risk.get(label, 0))
        calibrated[label] = 0.5 * model_value + 0.5 * demo_value

    total = sum(calibrated.values()) or 1.0
    return {label: value / total * 100 for label, value in calibrated.items()}


def local_blood_report_diagnostics(biomarkers):
    row = pd.Series(biomarkers)
    if hasattr(report_engine, "hybrid_prediction"):
        result = report_engine.hybrid_prediction(row, simulate_nano_sensor_signal)
        probs = result["final_probs"]
    else:
        raw = row_to_raw_vector(row, defaults=getattr(report_engine, "imputer_values", REFERENCE_VALUES))
        if hasattr(report_engine, "normalize_vector"):
            scaled = report_engine.normalize_vector(raw)
        else:
            ref = np.asarray([REFERENCE_VALUES[f] for f in BIOMARKER_FEATURES], dtype=np.float32)
            scaled = (raw - ref) / np.maximum(np.abs(ref) * 0.18, 1.0)
        biomarker_score = biomarker_score_from_raw(raw)
        waveform = simulate_nano_sensor_signal(scaled, seq_length=SEQ_LENGTH, raw_features=raw)
        waveform_probs = waveform_score_from_stats(waveform_statistics(waveform))
        probs = hybrid_probabilities(biomarker_score.probabilities, waveform_probs)
    pred_idx = int(np.argmax(probs))
    risk_res = {CLASS_NAMES[i]: float(probs[i] * 100) for i in range(len(CLASS_NAMES))}
    return (
        {
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": float(probs[pred_idx]),
            "mode": "local hybrid biomarker + waveform",
        },
        risk_res,
    )


def request_diagnostics(signal, demo_generated, biomarkers=None):
    try:
        if biomarkers:
            response = requests.post(
                f"{API_URL}/predict-blood-report",
                json={"biomarkers": biomarkers},
                timeout=5,
            )
            response.raise_for_status()
            hybrid_res = response.json()
            if "prediction" not in hybrid_res or "probabilities" not in hybrid_res:
                raise ValueError(f"Unexpected API response: {hybrid_res}")
            pred_res = {
                "prediction": hybrid_res["prediction"],
                "confidence": hybrid_res["confidence"],
                "mode": hybrid_res["mode"],
            }
            risk_res = {label: value * 100 for label, value in hybrid_res["probabilities"].items()}
        else:
            pred_response = requests.post(f"{API_URL}/predict", json={"signal": signal}, timeout=5)
            risk_response = requests.post(f"{API_URL}/risk-score", json={"signal": signal}, timeout=5)
            pred_response.raise_for_status()
            risk_response.raise_for_status()
            pred_res = pred_response.json()
            risk_res = risk_response.json()
            if "prediction" not in pred_res:
                raise ValueError(f"Unexpected API response: {pred_res}")
        if demo_generated and not biomarkers:
            risk_res = calibrated_demo_risk(risk_res, signal)
            prediction = max(risk_res, key=risk_res.get)
            pred_res = {
                "prediction": prediction,
                "confidence": risk_res[prediction] / 100,
                "mode": f"{pred_res.get('mode', 'cnn-lstm')} + signal calibration",
            }
        return pred_res, risk_res
    except (requests.exceptions.RequestException, ValueError, KeyError) as exc:
        if biomarkers:
            st.warning(f"API hybrid inference unavailable; using local hybrid engine. Details: {exc}")
            return local_blood_report_diagnostics(biomarkers)
        risk_res = local_demo_risk(signal)
        prediction = max(risk_res, key=risk_res.get)
        return (
            {
                "prediction": prediction,
                "confidence": risk_res[prediction] / 100,
                "mode": "local-demo",
            },
            risk_res,
        )


def waveform_chart(signal, title="Live biosignal stream", influence=None, regions=None, comparison_signal=None, cursor=None):
    x_values = np.arange(len(signal))
    fig = go.Figure()

    if regions:
        for region in regions:
            fig.add_vrect(
                x0=region["start"],
                x1=region["end"],
                fillcolor="rgba(244, 114, 182, 0.18)",
                line_width=0,
                layer="below",
            )

    if comparison_signal is not None:
        fig.add_trace(
            go.Scatter(
                y=comparison_signal[: len(signal)],
                mode="lines",
                line=dict(color="rgba(74, 222, 128, 0.55)", width=1.6, dash="dot"),
                name="Healthy baseline",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=signal,
            mode="lines",
            line=dict(color="rgba(103, 232, 249, 0.22)", width=8),
            hoverinfo="skip",
            name="Glow",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=signal,
            mode="lines",
            line=dict(color="#67e8f9", width=2),
            fill="tozeroy",
            fillcolor="rgba(103, 232, 249, 0.08)",
            name="Signal",
        )
    )

    if influence is not None:
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=signal,
                mode="markers",
                marker=dict(
                    size=4,
                    color=influence[: len(signal)],
                    colorscale="Turbo",
                    opacity=0.75,
                    colorbar=dict(title="Influence"),
                ),
                name="Attribution",
            )
        )

    if cursor is not None:
        fig.add_vline(x=cursor, line=dict(color="rgba(255, 255, 255, 0.65)", width=1, dash="dash"))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=330,
        margin=dict(l=10, r=10, t=46, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(2,6,23,0.35)",
        xaxis_title="Sensor timestep",
        yaxis_title="Normalized amplitude",
    )
    return fig


def animate_signal(signal, final_confidence=0.72, is_conversion=False):
    stages = [
        "Processing biosensor stream...",
        "Analyzing biomarkers...",
        "Running CNN + LSTM inference...",
        "Generating explainability map...",
    ]
    if is_conversion:
        stages = [
            "Extracting biomarkers from blood report...",
            "Mapping features to sensor space...",
            "Synthesizing biosensor waveform...",
            "Finalizing signal simulation...",
        ]
        
    placeholder = st.empty()
    status_box = st.empty()
    progress = st.progress(0)
    live_metric = st.empty()
    confidence_curve = realtime_confidence_curve(final_confidence, steps=20)
    scan_steps = list(range(30, len(signal) + 1, 25))

    for index, end in enumerate(scan_steps):
        percent = min(100, int(end / len(signal) * 100))
        status_box.info(stages[min(index * len(stages) // max(len(scan_steps), 1), len(stages) - 1)])
        progress.progress(percent)
        confidence = confidence_curve[min(index * len(confidence_curve) // max(len(scan_steps), 1), len(confidence_curve) - 1)]
        if not is_conversion:
            live_metric.metric("Live confidence", f"{confidence:.1%}")
        else:
            live_metric.metric("Simulation progress", f"{percent}%")
        placeholder.plotly_chart(waveform_chart(signal[:end], cursor=end), use_container_width=True, key=f"anim_{is_conversion}_{index}")
        time.sleep(0.025)
    
    if is_conversion:
        status_box.success("Biomarker conversion complete. Waveform generated.")
    else:
        status_box.success("Scan complete. Explainability map ready.")
        
    progress.progress(100)
    if not is_conversion:
        live_metric.metric("Live confidence", f"{final_confidence:.1%}")
    else:
        live_metric.metric("Simulation progress", "100%")
    placeholder.plotly_chart(waveform_chart(signal), use_container_width=True, key=f"final_{is_conversion}")


health = get_api_health()
api_mode = health.get("mode", "unknown")
model_loaded = bool(health.get("model_loaded"))

st.markdown(
    """
<div class="hero">
  <div class="eyebrow">WhisperDx</div>
  <h1>Early Disease Risk Simulation</h1>
  <p>AI-powered biosignal diagnostics for a software prototype. Not medical advice.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("System")
    if health.get("status") == "ok":
        st.markdown(
            f"<span class='status-ok'>API online</span><br>Mode: <b>{api_mode}</b>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<span class='status-warn'>API offline</span><br>Mode: <b>local-demo</b>", unsafe_allow_html=True)

    st.divider()
    selected_class = st.selectbox("Simulation target profile", CLASS_NAMES, index=2)
    sensitivity = st.slider("Scan sensitivity", 0.25, 1.0, 0.70, 0.05)
    comparison_mode = st.toggle("Compare with healthy baseline", value=True)
    uploaded_file = st.file_uploader("Upload blood report CSV", type=["csv"])

    with st.popover("AI architecture"):
        st.markdown(
            """
<div class="arch-step"><b>Dataset</b><br>Only blood cancer, diabetes, heart disease, sepsis, and healthy rows are used.</div>
<div class="arch-step"><b>Signal Simulation</b><br>Waveforms are deterministic and driven by biomarker abnormalities.</div>
<div class="arch-step"><b>CNN + LSTM</b><br>Convolutions detect local motifs; LSTM reads temporal context.</div>
<div class="arch-step"><b>Prediction</b><br>Hybrid scoring combines biomarkers, waveform statistics, and CNN probabilities.</div>
""",
            unsafe_allow_html=True,
        )

    st.divider()
    show_debug = st.toggle("System Debug Mode", value=False)
    st.caption("Prototype simulation only. Outputs are for demo storytelling, not diagnosis.")

left, right = st.columns([1.45, 0.9])

with left:
    st.subheader("Diagnostic Scan")
    start_scan = st.button("Start Diagnostic Scan", type="primary", use_container_width=True)

    if uploaded_file is not None:
        target_label = 0
        uploaded_df = pd.read_csv(uploaded_file)
        is_valid, error = report_engine.validate_csv(uploaded_df)
        if is_valid:
            # For the demo, we take the first row
            row = uploaded_df.iloc[0]
            signal_data = report_engine.generate_waveform(row, simulate_nano_sensor_signal, label=None)
            st.session_state["uploaded_biomarkers"] = row.to_dict()
            st.success("Blood report validated. Ready for conversion.")
        else:
            st.error(f"Invalid blood report format: {error}")
            signal_data = None
            target_label = CLASS_NAMES.index(selected_class)
    else:
        target_label = CLASS_NAMES.index(selected_class)
        signal_data = simulate_demo_signal(label=target_label, seq_length=SEQ_LENGTH, seed=int(sensitivity * 100))

    healthy_baseline = simulate_demo_signal(label=0, seq_length=SEQ_LENGTH, seed=int(sensitivity * 100) + 11)

    if start_scan and signal_data is not None:
        if uploaded_file is not None:
            with st.status("Converting biomarkers into biosensor signal...", expanded=True) as status:
                animate_signal(signal_data, is_conversion=True)
                status.update(label="Conversion complete!", state="complete")
        
        with st.spinner("Analyzing simulated biomarker waveform..."):
            demo_generated = uploaded_file is None
            biomarkers = st.session_state.get("uploaded_biomarkers")
            pred_res, risk_res = request_diagnostics(signal_data.tolist(), demo_generated, biomarkers=biomarkers)
            animate_signal(signal_data, final_confidence=float(pred_res.get("confidence", 0.72)))

        pred_label = pred_res.get("prediction", selected_class)
        influence = influence_profile(signal_data, pred_label)
        regions = top_influence_regions(influence)
        st.session_state["prediction"] = pred_res
        st.session_state["risk"] = risk_res
        st.session_state["signal"] = signal_data
        st.session_state["influence"] = influence
        st.session_state["regions"] = regions
        st.session_state["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if uploaded_file is None:
            st.session_state["uploaded_biomarkers"] = None
    elif signal_data is not None:
        st.plotly_chart(
            waveform_chart(
                signal_data,
                comparison_signal=healthy_baseline if comparison_mode and target_label != 0 and uploaded_file is None else None,
            ),
            use_container_width=True,
        )

    if comparison_mode and signal_data is not None and target_label != 0 and uploaded_file is None:
        st.caption("Comparison mode: cyan is selected profile; green dotted trace is healthy baseline.")

with right:
    st.subheader("AI Output")
    prediction = st.session_state.get("prediction")
    risk = st.session_state.get("risk")

    if prediction and risk:
        pred_label = prediction.get("prediction", "Unknown")
        confidence = float(prediction.get("confidence", 0))
        mode = prediction.get("mode", api_mode)
        risk_label, risk_icon, risk_color = risk_level(confidence)
        regions = st.session_state.get("regions", [])
        signal_for_report = st.session_state.get("signal", signal_data)
        biomarkers = st.session_state.get("uploaded_biomarkers")
        insight_lines = clinical_insights(pred_label, confidence, regions, biomarkers=biomarkers)

        st.markdown(
            f"""
<div class="result-panel">
  <div class="metric-label">Predicted class</div>
  <div class="metric-value">{pred_label}</div>
  <div class="metric-label">Confidence</div>
  <div class="metric-value">{confidence:.1%}</div>
  <div class="risk-badge" style="border-color:{risk_color}; color:{risk_color};">{risk_icon} {risk_label}</div>
  <div class="metric-label">Inference mode</div>
  <div>{mode}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='insight-box'><b>Clinical insight generator</b><br>" + "<br>".join(insight_lines) + "</div>", unsafe_allow_html=True)

        risk_df = pd.DataFrame({"Class": list(risk.keys()), "Risk": list(risk.values())}).sort_values("Risk")
        colors = ["#4ade80" if cls == "Healthy" else "#67e8f9" for cls in risk_df["Class"]]
        risk_fig = go.Figure(go.Bar(x=risk_df["Risk"], y=risk_df["Class"], orientation="h", marker_color=colors))
        risk_fig.update_layout(
            template="plotly_dark",
            height=330,
            margin=dict(l=10, r=10, t=24, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(2,6,23,0.25)",
            xaxis_title="Risk score",
            yaxis_title="",
        )
        st.plotly_chart(risk_fig, use_container_width=True)

        confidence_curve = realtime_confidence_curve(confidence, steps=24)
        confidence_fig = go.Figure(
            go.Scatter(
                y=confidence_curve,
                mode="lines+markers",
                line=dict(color="#f472b6", width=3),
                marker=dict(size=5, color="#67e8f9"),
                name="Confidence",
            )
        )
        confidence_fig.update_layout(
            title="Real-time confidence evolution",
            template="plotly_dark",
            height=220,
            margin=dict(l=10, r=10, t=42, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(2,6,23,0.25)",
            xaxis_title="Scan phase",
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1],
        )
        st.plotly_chart(confidence_fig, use_container_width=True)

        if show_debug:
            with st.expander("Diagnostic Telemetry", expanded=True):
                st.write("Raw Biomarkers:", biomarkers)
                st.write("Inference Mode:", mode)
                st.write("Raw Probabilities:", risk)

        pdf_bytes = build_report_pdf(
            prediction=pred_label,
            confidence=confidence,
            risk_label=risk_label,
            insight_lines=insight_lines,
            signal=signal_for_report,
            risk_scores=risk,
            generated_at=st.session_state.get("generated_at"),
            biomarkers=biomarkers,
        )
        report_slug = pred_label.lower().replace(" ", "_").replace("'", "")
        st.download_button(
            "Download diagnostic report PDF",
            data=pdf_bytes,
            file_name=f"whisperdx_{report_slug}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.info("Run a scan to generate the risk profile.")

st.subheader("Dynamic Explainability")
if st.session_state.get("prediction") and st.session_state.get("signal") is not None:
    signal = st.session_state["signal"]
    influence = st.session_state.get("influence")
    regions = st.session_state.get("regions", [])
    st.plotly_chart(
        waveform_chart(
            signal,
            title="Dynamic SHAP-style influence map",
            influence=influence,
            regions=regions,
        ),
        use_container_width=True,
    )
    if regions:
        region_df = pd.DataFrame(regions)
        region_df["impact"] = (region_df["impact"] * 100).round(1)
        st.dataframe(region_df.rename(columns={"start": "Start", "end": "End", "impact": "Influence (%)"}), use_container_width=True)
    st.caption("The colored overlay highlights waveform regions most responsible for the current simulated diagnosis.")

st.subheader("Model SHAP Reference")
try:
    shap_img = Image.open(SHAP_IMAGE_PATH)
    st.image(shap_img, use_container_width=True)
except FileNotFoundError:
    st.info("Run model/explain.py after training to generate the SHAP signal explanation.")
