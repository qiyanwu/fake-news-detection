"""Central configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
CACHE_DIR = RESULTS_DIR / "cache"

SEED = 42
LABEL_FAKE = 1
LABEL_REAL = 0
LABEL_NAMES = {LABEL_REAL: "Real", LABEL_FAKE: "Fake"}

TEST_SIZE = 0.15
VAL_SIZE = 0.15
QUICK_N = 3000

# Optional: truncate documents before char n-gram vectorisation (speed/memory).
CHAR_TRUNCATE = False
CHAR_TRUNCATE_LEN = 5000

DOC_MODE = "title+text"  # "text" or "title+text"
