"""Centralized paths and constants using pathlib (OS-agnostic)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
METRICS_DIR = ASSETS_DIR / "metrics"
EXPLAIN_DIR = ASSETS_DIR / "explainability"

DESKTOP_CSV = RAW_DATA_DIR / "Dyt-desktop.csv"
TABLET_CSV = RAW_DATA_DIR / "Dyt-tablet.csv"

MODEL_PATH = MODELS_DIR / "dyslexia_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
METRICS_JSON_PATH = METRICS_DIR / "metrics.json"
SAMPLE_CSV_PATH = SAMPLE_DATA_DIR / "sample_inputs.csv"

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
NUM_ROUNDS = 32

CATEGORICAL_COLS = ["Gender", "Nativelang", "Otherlang", "Device"]
TARGET_COL = "Dyslexia"
CLASS_NAMES = ["No Dyslexia", "Dyslexia"]
