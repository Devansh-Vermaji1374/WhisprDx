import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "model"

if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from data.biomarker_schema import BIOMARKER_FEATURES, CLASS_NAMES, NUM_CLASSES


SEQ_LENGTH = 500

BIOMARKER_WEIGHT = 0.5
WAVEFORM_WEIGHT = 0.3
CNN_WEIGHT = 0.2

PROCESSED_DATA_PATH = DATA_DIR / "processed.pkl"
METADATA_PATH = DATA_DIR / "preprocess_metadata.pkl"
MODEL_PATH = MODEL_DIR / "whisperdx.pt"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"
SHAP_IMAGE_PATH = MODEL_DIR / "shap_waterfall.png"
