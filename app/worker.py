"""Fila de processamento em uma thread dedicada.

Processa uma música por vez (a separação usa toda a CPU/GPU). Para escalar,
troque por Celery/RQ + Redis mantendo a função `process`.
"""
from __future__ import annotations

import logging
import queue
import threading
import traceback

from . import analysis, audio, config, db

log = logging.getLogger("ensaio.worker")
_queue: "queue.Queue[str]" = queue.Queue()
_started = False

HARMONIC_STEMS = {"bass", "guitar", "piano", "other"}


def enqueue(song_id: str) -> None:
    _queue.put(song_id)


def process(song_id: str) -> None:
    song = db.get(song_id)
    if song is None:
        return
    src = config.UPLOAD_DIR / song["filename"]
    out_dir = config.STEMS_DIR / song_id
    try:
        harmonic = None
        if song["separate"]:
            db.update(song_id, status="processing", stage="Separando a voz e os instrumentos", error=None)
            stems = audio.separate(src, out_dir, on_stage=lambda stage: db.update(song_id, stage=stage))
            db.update(song_id, stems=stems, stage="Analisando BPM, tom e acordes")
            harmonic = out_dir / "_harmonic.wav"
            try:
                audio.mix([out_dir / f"{s}.flac" for s in stems if s in HARMONIC_STEMS], harmonic)
            except audio.AudioError:
                harmonic = None
        else:
            db.update(song_id, status="processing", stage="Convertendo", error=None)
            stems = audio.single_track(src, out_dir)
            db.update(song_id, stems=stems, stage="Analisando BPM, tom e acordes")

        result = analysis.analyze(src, harmonic)
        if harmonic is not None:
            harmonic.unlink(missing_ok=True)

        db.update(song_id, status="done", stage="Pronto", analysis=result, duration=result["duration"])
    except Exception as exc:  # noqa: BLE001
        log.error("Falha ao processar %s: %s", song_id, traceback.format_exc())
        db.update(song_id, status="error", stage="Erro", error=str(exc)[:500])


def _loop() -> None:
    while True:
        song_id = _queue.get()
        try:
            process(song_id)
        finally:
            _queue.task_done()


def start() -> None:
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_loop, name="ensaio-worker", daemon=True).start()
    for song_id in db.pending_ids():
        enqueue(song_id)


def wait_idle() -> None:
    """Usado nos testes."""
    _queue.join()
