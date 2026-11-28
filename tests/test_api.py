"""Teste ponta a ponta com áudio sintético (SEPARATOR=fake, sem GPU).

Gera uma progressão C - G - Am - F a 120 BPM com bumbo e confere BPM, tom e acordes.
Rodar: SEPARATOR=fake DATA_DIR=/tmp/ensaio-test python -m pytest -q tests
"""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("SEPARATOR", "fake")
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="ensaio-"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import worker  # noqa: E402
from app.main import app  # noqa: E402

SR = 22050
BPM = 120
NOTE = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "B": 71}


def _freq(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _chord(root: str, minor: bool, secs: float) -> np.ndarray:
    t = np.arange(int(SR * secs)) / SR
    r = NOTE[root] - 12
    notes = [r, r + (3 if minor else 4), r + 7, r + 12]
    y = sum(np.sin(2 * np.pi * _freq(n) * t) for n in notes)
    y = y + 0.6 * np.sin(2 * np.pi * _freq(r - 12) * t)  # baixo
    return (y / 5).astype(np.float32)


def make_song(path: Path) -> None:
    beat = 60 / BPM
    bar = 4 * beat
    prog = [("C", False), ("G", False), ("A", True), ("F", False)] * 3
    y = np.concatenate([_chord(r, m, bar) for r, m in prog])
    # bumbo em cada tempo
    kick_len = int(0.08 * SR)
    kt = np.arange(kick_len) / SR
    kick = np.sin(2 * np.pi * 60 * kt) * np.exp(-kt * 40)
    for i in range(int(len(y) / SR / beat)):
        s = int(i * beat * SR)
        y[s : s + kick_len] += kick[: len(y[s : s + kick_len])]
    sf.write(path, y / np.max(np.abs(y)), SR)


def test_fluxo_completo(tmp_path: Path) -> None:
    song_file = tmp_path / "progressao.wav"
    make_song(song_file)

    with TestClient(app) as client:
        assert client.get("/health").json()["ok"]

        bad = client.post("/songs", files={"file": ("x.txt", b"oi", "text/plain")})
        assert bad.status_code == 415

        with song_file.open("rb") as f:
            r = client.post("/songs", files={"file": ("Progressao.wav", f, "audio/wav")}, data={"title": "Teste"})
        assert r.status_code == 201, r.text
        song_id = r.json()["id"]

        worker.wait_idle()
        song = client.get(f"/songs/{song_id}").json()
        assert song["status"] == "done", song.get("error")
        a = song["analysis"]
        print("\nBPM:", a["bpm"], "| Tom:", a["key"]["name"], "| Acordes:", [c["chord"] for c in a["chords"]])

        assert abs(a["bpm"] - BPM) < 3 or abs(a["bpm"] - BPM * 2) < 6 or abs(a["bpm"] - BPM / 2) < 3
        assert a["key"]["name"] in ("C", "Am")
        found = [c["chord"] for c in a["chords"] if c["chord"] != "N"]
        assert found[:4] == ["C", "G", "Am", "F"], found

        lst = client.get("/songs").json()
        assert lst[0]["id"] == song_id and lst[0]["bpm"]

        stem = song["stems"][0]
        r = client.get(f"/songs/{song_id}/stems/{stem}")
        assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"

        r = client.get(f"/songs/{song_id}/stems/{stem}", headers={"Range": "bytes=0-99"})
        assert r.status_code == 206 and len(r.content) == 100

        r = client.get(f"/songs/{song_id}/stems/{stem}?semitones=2")
        assert r.status_code == 200 and len(r.content) > 1000

        assert client.get(f"/songs/{song_id}/stems/..%2Fetc").status_code == 404
        assert client.get(f"/songs/{song_id}/stems/{stem}?semitones=20").status_code == 422

        assert client.delete(f"/songs/{song_id}").status_code == 204
        assert client.get(f"/songs/{song_id}").status_code == 404
