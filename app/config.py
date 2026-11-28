import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
STEMS_DIR = DATA_DIR / "stems"
CACHE_DIR = DATA_DIR / "cache"
DB_PATH = DATA_DIR / "ensaio.db"

# "demucs" usa o modelo real; "fake" copia o original para cada faixa (desenvolvimento sem GPU)
SEPARATOR = os.getenv("SEPARATOR", "demucs")
# htdemucs_6s separa em 6 faixas (inclui guitarra e piano); htdemucs separa em 4
DEMUCS_MODEL = os.getenv("DEMUCS_MODEL", "htdemucs_6s")
# "cuda" se tiver GPU NVIDIA, "cpu" caso contrário
DEMUCS_DEVICE = os.getenv("DEMUCS_DEVICE", "cpu")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
ALLOWED_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}

# Se definido, toda requisição precisa do header X-API-Key com esse valor
API_KEY = os.getenv("API_KEY", "")

STEMS_BY_MODEL = {
    "htdemucs_6s": ["vocals", "drums", "bass", "guitar", "piano", "other"],
    "htdemucs": ["vocals", "drums", "bass", "other"],
    "htdemucs_ft": ["vocals", "drums", "bass", "other"],
    "mdx_extra": ["vocals", "drums", "bass", "other"],
}


def stem_names() -> list[str]:
    return STEMS_BY_MODEL.get(DEMUCS_MODEL, ["vocals", "drums", "bass", "other"])


for d in (UPLOAD_DIR, STEMS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
