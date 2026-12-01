import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
STEMS_DIR = DATA_DIR / "stems"
CACHE_DIR = DATA_DIR / "cache"
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(DATA_DIR / "models"))).resolve()
DB_PATH = DATA_DIR / "ensaio.db"

# balanced: separa a seção rítmica e a voz antes de extrair guitarra e piano
# hifi:     BS-RoFormer separa a voz, depois Demucs 6 faixas separa o instrumental
# demucs:   só o Demucs 6 faixas (mais rápido)
# fake:     copia o original para cada faixa (desenvolvimento sem GPU)
SEPARATOR = os.getenv("SEPARATOR", "hifi")
RHYTHM_MODEL = "htdemucs.yaml"
VOCAL_MODEL = os.getenv("VOCAL_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
INSTRUMENT_MODEL = os.getenv("INSTRUMENT_MODEL", "htdemucs_6s.yaml")
# Passadas extras do Demucs com deslocamento aleatório: mais qualidade, mais tempo (1 a 10)
DEMUCS_SHIFTS = int(os.getenv("DEMUCS_SHIFTS", "2"))

STEMS = ["vocals", "drums", "bass", "guitar", "piano", "other"]

# Qualidades de entrega. O mestre é sempre FLAC 44,1 kHz (sem perda).
QUALITIES = {
    "hifi": {"ext": "flac", "media_type": "audio/flac"},
    "standard": {"ext": "m4a", "media_type": "audio/mp4"},
}
STANDARD_BITRATE = os.getenv("STANDARD_BITRATE", "256k")
SAMPLE_RATE = 44100

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
ALLOWED_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".aif", ".aiff"}

# Se definido, toda requisição precisa do header X-API-Key com esse valor
API_KEY = os.getenv("API_KEY", "")

for d in (UPLOAD_DIR, STEMS_DIR, CACHE_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
