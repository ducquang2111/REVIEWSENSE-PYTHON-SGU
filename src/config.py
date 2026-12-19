"""Cấu hình dùng chung: mọi đường dẫn và siêu tham số đều lấy từ đây (đọc từ .env nếu có)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv là tuỳ chọn
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")


def _path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


DATA_DIR = _path("DATA_DIR", ROOT / "data")
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
LEXICON_DIR = DATA_DIR / "lexicon"
REPORT_DIR = _path("REPORT_DIR", ROOT / "reports")

RAW_FILE = RAW_DIR / "raw_reviews.csv"
CLEAN_FILE = INTERIM_DIR / "clean_reviews.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "val.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"

TEENCODE_FILE = LEXICON_DIR / "teencode.json"
EMOJI_FILE = LEXICON_DIR / "emoji_vi.json"
DIACRITIC_FILE = LEXICON_DIR / "diacritic_model.json"

MODEL_DIR = _path("MODEL_DIR", ROOT / "models" / "phobert_sentiment_final")
BASELINE_FILE = _path("BASELINE_FILE", ROOT / "models" / "baseline_tfidf.pkl")
BASE_MODEL = os.getenv("PHOBERT_MODEL_NAME", "vinai/phobert-base")

DATASET_URL = os.getenv(
    "DATASET_URL",
    "https://raw.githubusercontent.com/LuongPhan/UIT-ViSFD/main/UIT-ViSFD.zip",
)

MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", 256))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", 2e-5))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", 3))
WARMUP_RATIO = float(os.getenv("WARMUP_RATIO", 0.1))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", 0.01))
SEED = int(os.getenv("SEED", 42))
MIN_WORDS = int(os.getenv("MIN_WORDS", 2))

PREDICTOR = os.getenv("REVIEWSENSE_PREDICTOR", "phobert")  # "phobert" hoặc "baseline"
API_URL = os.getenv("API_URL", "http://localhost:8000")
MAX_REVIEWS = int(os.getenv("MAX_REVIEWS", 2000))

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_VI = {"negative": "Tiêu cực", "neutral": "Trung lập", "positive": "Tích cực"}
TARGET_NAMES = [LABEL_VI[ID2LABEL[i]] for i in range(3)]
