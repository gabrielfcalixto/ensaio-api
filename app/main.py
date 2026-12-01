from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import audio, config, db, worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

Quality = Query(default="hifi", pattern="^(hifi|standard)$")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init()
    worker.start()
    yield


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "API key inválida")


app = FastAPI(title="Ensaio API", version="0.2.0", lifespan=lifespan, dependencies=[Depends(require_key)])
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _get_or_404(song_id: str) -> dict:
    song = db.get(song_id)
    if song is None:
        raise HTTPException(404, "Música não encontrada")
    return song


async def _save_upload(file: UploadFile, dest_stem: Path) -> Path:
    """Salva o upload com limite de tamanho e valida que é áudio. Retorna o caminho final."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXT:
        raise HTTPException(415, f"Formato não suportado. Use: {', '.join(sorted(config.ALLOWED_EXT))}")
    dest = dest_stem.with_suffix(ext)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"Arquivo maior que {config.MAX_UPLOAD_MB} MB")
            out.write(chunk)
    try:
        audio.probe_duration(dest)
    except audio.AudioError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    return dest


@app.get("/health")
def health() -> dict:
    models = {"vocals": config.VOCAL_MODEL, "instruments": config.INSTRUMENT_MODEL}
    if config.SEPARATOR == "balanced":
        models.update(vocals=config.RHYTHM_MODEL, rhythm=config.RHYTHM_MODEL)
    return {
        "ok": True,
        "separator": config.SEPARATOR,
        "models": models,
        "stems": config.STEMS,
        "qualities": list(config.QUALITIES),
    }


# ---------------------------------------------------------------- músicas

@app.post("/songs", status_code=201)
async def upload_song(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    separate: bool = Form(default=True),
) -> dict:
    """Envia uma música. Com `separate=false` ela vira uma faixa só (ex.: uma gravação sua),
    mas ainda ganha BPM, tom e acordes."""
    song_id = uuid.uuid4().hex
    dest = await _save_upload(file, config.UPLOAD_DIR / song_id)
    clean_title = (title or Path(file.filename or "Sem título").stem).strip()[:120] or "Sem título"
    song = db.create(song_id, clean_title, dest.name, separate=separate)
    worker.enqueue(song_id)
    return song


@app.get("/songs")
def list_songs() -> list[dict]:
    out = []
    for s in db.list_all():
        a = s.pop("analysis") or {}
        s["bpm"] = a.get("bpm")
        s["key"] = (a.get("key") or {}).get("name")
        out.append(s)
    return out


@app.get("/songs/{song_id}")
def get_song(song_id: str) -> dict:
    return _get_or_404(song_id)


@app.patch("/songs/{song_id}")
def rename_song(song_id: str, title: str = Form(...)) -> dict:
    _get_or_404(song_id)
    db.update(song_id, title=title.strip()[:120] or "Sem título")
    return _get_or_404(song_id)


@app.delete("/songs/{song_id}", status_code=204)
def delete_song(song_id: str) -> None:
    song = _get_or_404(song_id)
    if song["status"] == "processing":
        raise HTTPException(409, "A música ainda está sendo processada")
    (config.UPLOAD_DIR / song["filename"]).unlink(missing_ok=True)
    audio.remove_dir(config.STEMS_DIR / song_id)
    for f in config.CACHE_DIR.glob(f"{song_id}_*"):
        f.unlink(missing_ok=True)
    db.delete(song_id)


@app.post("/songs/{song_id}/retry")
def retry_song(song_id: str) -> dict:
    song = _get_or_404(song_id)
    if song["status"] != "error":
        raise HTTPException(409, "Só é possível reprocessar músicas com erro")
    db.update(song_id, status="queued", stage="Na fila", error=None)
    worker.enqueue(song_id)
    return _get_or_404(song_id)


@app.get("/songs/{song_id}/original")
def get_original(song_id: str) -> FileResponse:
    song = _get_or_404(song_id)
    return FileResponse(config.UPLOAD_DIR / song["filename"])


# ---------------------------------------------------------------- faixas

_transpose_locks: dict[str, threading.Lock] = {}
_transpose_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _transpose_guard:
        return _transpose_locks.setdefault(key, threading.Lock())


@app.get("/songs/{song_id}/stems/{stem}")
def get_stem(
    song_id: str,
    stem: str,
    semitones: int = Query(default=0, ge=-12, le=12),
    quality: str = Quality,
) -> FileResponse:
    """Stream de uma faixa ou gravação. `quality=hifi` entrega FLAC 24 bits (sem perda);
    `standard` entrega AAC 256 kbps. Com `semitones`, devolve a faixa transposta (Signalsmith)."""
    song = _get_or_404(song_id)
    if stem not in song["stems"]:  # também impede path traversal
        raise HTTPException(404, "Faixa não encontrada")
    media_type = config.QUALITIES[quality]["media_type"]
    src = audio.stem_file(song_id, stem, quality)
    if not src.exists():
        raise HTTPException(404, "Faixa ainda não disponível")
    if semitones == 0:
        return FileResponse(src, media_type=media_type)

    ext = config.QUALITIES[quality]["ext"]
    cached = config.CACHE_DIR / f"{song_id}_{stem}_{semitones:+d}.{ext}"
    with _lock_for(cached.name):  # duas requisições iguais não processam em dobro
        if not cached.exists():
            tmp = cached.with_name(cached.stem + ".tmp." + ext)
            audio.transpose(audio.stem_file(song_id, stem, "hifi"), semitones, tmp, quality)
            tmp.replace(cached)
    return FileResponse(cached, media_type=media_type)


# ---------------------------------------------------------------- gravações

@app.post("/songs/{song_id}/takes", status_code=201)
async def upload_take(
    song_id: str,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    instrument: str | None = Form(default=None),
    offset: float = Form(default=0.0, ge=0),
    latency_ms: int = Form(default=0, ge=0, le=1000),
    semitones: int = Form(default=0, ge=-12, le=12),
    speed: float = Form(default=1.0, ge=0.25, le=2.0),
) -> dict:
    """Adiciona uma gravação (voz, guitarra...) feita por cima da música.

    `offset` é a posição da música (em segundos) em que a gravação começou; `latency_ms`
    é o atraso de entrada do aparelho, descontado do início. `semitones` e `speed` são o tom
    e a velocidade em que a música tocava durante a gravação; o servidor converte a gravação
    de volta para o original. A gravação passa a ser
    uma faixa como as outras, alinhada ao 0:00, com volume, mute, solo e tom."""
    song = _get_or_404(song_id)
    if song["status"] != "done":
        raise HTTPException(409, "A música ainda não terminou de processar")
    if len(song["takes"]) >= 20:
        raise HTTPException(409, "Limite de 20 gravações por música")

    take_id = f"take_{uuid.uuid4().hex[:8]}"
    raw = await _save_upload(file, config.UPLOAD_DIR / f"{song_id}_{take_id}")
    try:
        audio.add_take(raw, config.STEMS_DIR / song_id, take_id, offset, latency_ms, song.get("duration"),
                       semitones=semitones, speed=speed)
    except audio.AudioError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        raw.unlink(missing_ok=True)

    take = {
        "id": take_id,
        "name": (name or f"Gravação {len(song['takes']) + 1}").strip()[:60],
        "instrument": (instrument or "").strip()[:30] or None,
        "offset": round(offset, 3),
        "latency_ms": latency_ms,
        "recorded_semitones": semitones,
        "recorded_speed": speed,
        "created_at": time.time(),
    }
    db.add_take(song_id, take)
    return _get_or_404(song_id)


@app.delete("/songs/{song_id}/takes/{take_id}", status_code=204)
def delete_take(song_id: str, take_id: str) -> None:
    _get_or_404(song_id)
    if not db.remove_take(song_id, take_id):
        raise HTTPException(404, "Gravação não encontrada")
    for ext in ("flac", "m4a"):
        (config.STEMS_DIR / song_id / f"{take_id}.{ext}").unlink(missing_ok=True)
    for f in config.CACHE_DIR.glob(f"{song_id}_{take_id}_*"):
        f.unlink(missing_ok=True)
