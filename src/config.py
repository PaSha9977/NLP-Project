"""
config.py
---------
Central place for all file paths and project-wide settings.
Every other script imports from here, so paths are defined only once.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folder paths (all relative to the project root folder)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Raw dataset sources
# ---------------------------------------------------------------------------
# English + Urdu sentences: "papluca/language-identification" (Hugging Face)
PAPLUCA_BASE_URL = (
    "https://huggingface.co/datasets/papluca/language-identification/resolve/main/"
)
PAPLUCA_SPLITS = ["train", "valid", "test"]

# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------
DATASET_FILE = PROCESSED_DATA_DIR / "language_dataset.csv"
MODEL_FILE = MODELS_DIR / "language_detector.joblib"

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------
LABELS = ["English", "Urdu"]                 # the two classes we detect
SAMPLES_PER_CLASS = 4500                     # balanced dataset size per class
MIN_WORDS_PER_SENTENCE = 3                   # drop very short / empty rows
TEST_SIZE = 0.2                              # 80% train, 20% test
RANDOM_STATE = 42                            # makes results reproducible

# All three ML models get the same test score. We use SVM for predictions because
# it did best on Urdu sentences that also contain English words.
FINAL_MODEL = "SVM"
