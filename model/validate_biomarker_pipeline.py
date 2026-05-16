import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from biomarker_schema import CLASS_NAMES
from blood_report_engine import BloodReportEngine
from simulate_sensor import simulate_nano_sensor_signal


REPORTS = {
    "healthy": {
        "glucose": 95,
        "WBC": 7.0,
        "RBC": 4.8,
        "hemoglobin": 14.2,
        "platelets": 250,
        "lactate": 1.1,
        "cholesterol": 180,
        "HR": 72,
        "O2Sat": 98,
        "BP_sys": 120,
        "BP_dia": 80,
        "temperature": 36.8,
        "creatinine": 1.0,
        "respiration_rate": 16,
        "insulin": 80,
    },
    "leukemia": {
        "glucose": 92,
        "WBC": 42.0,
        "RBC": 3.3,
        "hemoglobin": 9.1,
        "platelets": 85,
        "lactate": 1.3,
        "cholesterol": 175,
        "HR": 88,
        "O2Sat": 97,
        "BP_sys": 118,
        "BP_dia": 78,
        "temperature": 37.0,
        "creatinine": 1.0,
        "respiration_rate": 18,
        "insulin": 85,
    },
    "diabetes": {
        "glucose": 240,
        "WBC": 8.0,
        "RBC": 4.7,
        "hemoglobin": 13.8,
        "platelets": 245,
        "lactate": 1.4,
        "cholesterol": 205,
        "HR": 86,
        "O2Sat": 97,
        "BP_sys": 145,
        "BP_dia": 92,
        "temperature": 37.1,
        "creatinine": 1.1,
        "respiration_rate": 18,
        "insulin": 220,
    },
    "heart": {
        "glucose": 118,
        "WBC": 8.4,
        "RBC": 4.9,
        "hemoglobin": 14.0,
        "platelets": 240,
        "lactate": 1.5,
        "cholesterol": 295,
        "HR": 96,
        "O2Sat": 96,
        "BP_sys": 166,
        "BP_dia": 102,
        "temperature": 36.9,
        "creatinine": 1.1,
        "respiration_rate": 19,
        "insulin": 95,
    },
    "sepsis": {
        "glucose": 145,
        "WBC": 19.0,
        "RBC": 4.4,
        "hemoglobin": 12.4,
        "platelets": 130,
        "lactate": 5.2,
        "cholesterol": 190,
        "HR": 126,
        "O2Sat": 88,
        "BP_sys": 105,
        "BP_dia": 64,
        "temperature": 39.1,
        "creatinine": 1.8,
        "respiration_rate": 31,
        "insulin": 100,
    },
}


def main():
    engine = BloodReportEngine()
    print("Validating deterministic biomarker pipeline")
    for name, report in REPORTS.items():
        row = pd.Series(report)
        result = engine.hybrid_prediction(row, simulate_nano_sensor_signal)
        repeat = engine.hybrid_prediction(row, simulate_nano_sensor_signal)
        same_waveform = bool(np.allclose(result["waveform"], repeat["waveform"]))
        pred_idx = int(np.argmax(result["final_probs"]))
        probs = {CLASS_NAMES[i]: round(float(result["final_probs"][i]), 4) for i in range(len(CLASS_NAMES))}
        print(f"\n{name.upper()}")
        print(f"  predicted={CLASS_NAMES[pred_idx]} confidence={float(result['final_probs'][pred_idx]):.4f}")
        print(f"  deterministic_waveform={same_waveform}")
        print(f"  probabilities={probs}")
        print(f"  waveform_stats={ {k: round(v, 4) for k, v in result['waveform_stats'].items()} }")
        print(f"  biomarker_contributions={result['biomarker_contributions']}")


if __name__ == "__main__":
    main()
