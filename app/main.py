from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import audio, config, db, worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init()
    worker.start()
    yield


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "API key inválida")


app = FastAPI(title="Ensaio API", version="0.1.0", lifespan=lifespan, dependencies=[Depends(require_key)])
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _get_or_404(song_id: str) -> dict:
    song = db.get(song_id)
    if song is None:
        raise HTTPException(404, "Música não encontrada")
    return song


@app.get("/health")
def health() -> dict:
    return {"ok": True, "separator": config.SEPARATOR, "model": config.DEMUCS_MODEL, "stems": config.stem_names()}


@app.post("/songs", status_code=201)
async def upload_song(file: UploadFile = File(...), title: str | None = Form(default=None)) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXT:
        raise HTTPException(415, f"Formato não suportado. Use: {', '.join(sorted(config.ALLOWED_EXT))}")

    song_id = uuid.uuid4().hex
    filename = f"{song_id}{ext}"
    dest = config.UPLOAD_DIR / filename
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

    clean_title = (title or Path(file.filename or "Sem título").stem).strip()[:120] or "Sem título"
    song = db.create(song_id, clean_title, filename)
    worker.enqueue(song_id)
    return song


@app.get("/songs")
def list_songs() -> list[dict]:
    # A lista não precisa das batidas/acordes completos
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
    shutil.rmtree(config.STEMS_DIR / song_id, ignore_errors=True)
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


@app.get("/songs/{song_id}/stems/{stem}")
def get_stem(song_id: str, stem: str, semitones: int = Query(default=0, ge=-12, le=12)) -> FileResponse:
    song = _get_or_404(song_id)
    if stem not in song["stems"]:  # também impede path traversal
        raise HTTPException(404, "Faixa não encontrada")
    src = config.STEMS_DIR / song_id / f"{stem}.mp3"
    if not src.exists():
        raise HTTPException(404, "Faixa ainda não disponível")
    if semitones == 0:
        return FileResponse(src, media_type="audio/mpeg")

    cached = config.CACHE_DIR / f"{song_id}_{stem}_{semitones:+d}.mp3"
    if not cached.exists():
        tmp = cached.with_suffix(".tmp.mp3")
        audio.transpose(src, semitones, tmp)
        tmp.replace(cached)
    return FileResponse(cached, media_type="audio/mpeg")
