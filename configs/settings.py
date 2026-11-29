import os
from pathlib import Path

# Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_EXTERNEL = BASE_DIR / "data" / "external"
DATA_EXTERNAL = DATA_EXTERNEL
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from proj/.env if present (does not override)."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# Model
YOLOV8_MODEL = MODEL_DIR / "yolov8n-seg-food30.pt"

# Calibration Detector (HK$1 coin)
COIN_DIAMETER_CM = 2.55

# Nutrition Database
NUTRITION_DB_PATH = BASE_DIR / "configs" / "nutrition_db.yaml"

CONF_THRESHOLD = 0.15
MASK_THRESHOLD = 0.5

# RAG (retrieval over the trusted USDA SR Legacy tables)
USDA_DIR = DATA_EXTERNAL / "usda_sr_legacy"
VECTOR_INDEX_DIR = BASE_DIR / "data" / "vector_index"
RAG_TOP_K = 5

EMBEDDER = os.getenv("BAIFCNE_EMBEDDER", "char_ngram")
EMBEDDING_MODEL = os.getenv("BAIFCNE_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# LLM (report generation; every numeric value still comes from the pipeline)
LLM_PROVIDER = os.getenv("BAIFCNE_LLM_PROVIDER", "none")
LLM_BASE_URL = os.getenv("BAIFCNE_LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("BAIFCNE_LLM_MODEL", "gpt-4o-mini")
LLM_API_KEY = os.getenv("BAIFCNE_LLM_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
