"""Testes ponta a ponta com áudio sintético (sem GPU e sem baixar modelos).

Rodar: SEPARATOR=fake DATA_DIR=/tmp/ensaio-test python -m pytest -q -s tests
"""
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("SEPARATOR", "fake")
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="ensaio-"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import audio, config, worker  # noqa: E402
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
    y = y + 0.6 * np.sin(2 * np.pi * _freq(r - 12) * t)
    return (y / 5).astype(np.float32)


def make_song(path: Path) -> None:
    beat = 60 / BPM
    prog = [("C", False), ("G", False), ("A", True), ("F", False)] * 3
    y = np.concatenate([_chord(r, m, 4 * beat) for r, m in prog])
    kick_len = int(0.08 * SR)
    kt = np.arange(kick_len) / SR
    kick = np.sin(2 * np.pi * 60 * kt) * np.exp(-kt * 40)
    for i in range(int(len(y) / SR / beat)):
        s = int(i * beat * SR)
        y[s : s + kick_len] += kick[: len(y[s : s + kick_len])]
    sf.write(path, y / np.max(np.abs(y)), SR)


def make_take(path: Path, lead_silence: float, secs: float, freq: float = 880.0) -> None:
    """Simula uma gravação: `lead_silence` s de latência e depois um tom."""
    sr = 48000
    t = np.arange(int(sr * secs)) / sr
    y = np.concatenate([np.zeros(int(sr * lead_silence)), 0.5 * np.sin(2 * np.pi * freq * t)])
    sf.write(path, y.astype(np.float32), sr)


def dominant_freq(path: Path, start: float, length: float = 1.0) -> float:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    seg = y[int(start * sr) : int((start + length) * sr), 0]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    return float(np.argmax(spec) * sr / len(seg))


def onset(path: Path, threshold: float = 0.05) -> float:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return float(np.argmax(np.abs(y[:, 0]) > threshold) / sr)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def song(client, tmp_path_factory):
    f = tmp_path_factory.mktemp("in") / "progressao.wav"
    make_song(f)
    with f.open("rb") as fh:
        r = client.post("/songs", files={"file": ("Progressao.wav", fh, "audio/wav")}, data={"title": "Teste"})
    assert r.status_code == 201, r.text
    worker.wait_idle()
    s = client.get(f"/songs/{r.json()['id']}").json()
    assert s["status"] == "done", s.get("error")
    return s


def test_analise(client, song):
    a = song["analysis"]
    print("\nBPM:", a["bpm"], "| Tom:", a["key"]["name"], "| Acordes:", [c["chord"] for c in a["chords"]])
    assert abs(a["bpm"] - BPM) < 3 or abs(a["bpm"] - BPM * 2) < 6 or abs(a["bpm"] - BPM / 2) < 3
    assert a["key"]["name"] in ("C", "Am")
    assert [c["chord"] for c in a["chords"] if c["chord"] != "N"][:4] == ["C", "G", "Am", "F"]
    assert song["stems"] == config.STEMS
    lst = client.get("/songs").json()
    assert any(x["id"] == song["id"] and x["bpm"] for x in lst)


def test_validacoes(client, song):
    assert client.post("/songs", files={"file": ("x.txt", b"oi", "text/plain")}).status_code == 415
    assert client.post("/songs", files={"file": ("x.mp3", b"nao e audio", "audio/mpeg")}).status_code == 422
    sid = song["id"]
    assert client.get(f"/songs/{sid}/stems/..%2Fetc").status_code == 404
    assert client.get(f"/songs/{sid}/stems/vocals?semitones=20").status_code == 422
    assert client.get(f"/songs/{sid}/stems/vocals?quality=mp3").status_code == 422


def test_qualidade(client, song):
    sid = song["id"]
    hifi = client.get(f"/songs/{sid}/stems/vocals?quality=hifi")
    std = client.get(f"/songs/{sid}/stems/vocals?quality=standard")
    assert hifi.status_code == 200 and hifi.headers["content-type"] == "audio/flac"
    assert std.status_code == 200 and std.headers["content-type"] == "audio/mp4"
    assert len(hifi.content) > len(std.content)

    info = sf.info(audio.stem_file(sid, "vocals", "hifi"))
    print(f"\nMestre: {info.format} {info.subtype} {info.samplerate} Hz {info.channels} canais")
    assert info.format == "FLAC" and info.subtype == "PCM_24" and info.samplerate == 44100 and info.channels == 2

    r = client.get(f"/songs/{sid}/stems/vocals", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100


def test_transposicao(client, song, tmp_path):
    sid = song["id"]
    r = client.get(f"/songs/{sid}/stems/bass?semitones=2&quality=hifi")
    assert r.status_code == 200
    out = tmp_path / "t.flac"
    out.write_bytes(r.content)
    orig = audio.stem_file(sid, "bass", "hifi")
    assert abs(sf.info(out).duration - sf.info(orig).duration) < 0.05
    # A frequência é conferida numa senoide pura (num acorde o pico pode cair em outra nota)
    sine = tmp_path / "a440.wav"
    make_take(sine, lead_silence=0, secs=3.0, freq=440.0)
    sine_flac, shifted = tmp_path / "a440.flac", tmp_path / "a440_up2.flac"
    audio.to_flac(sine, sine_flac)
    audio.transpose(sine_flac, 2, shifted, "hifi")
    f1 = dominant_freq(shifted, 1.0)
    print(f"\nTransposição +2: 440,0 Hz -> {f1:.1f} Hz (esperado 493,9)")
    assert abs(f1 - 440 * 2 ** (2 / 12)) < 2
    assert sf.info(shifted).subtype == "PCM_24"
    assert client.get(f"/songs/{sid}/stems/bass?semitones=2&quality=standard").headers["content-type"] == "audio/mp4"


def test_gravacao(client, song, tmp_path):
    sid = song["id"]
    take_in = tmp_path / "take.wav"
    make_take(take_in, lead_silence=0.15, secs=2.0)
    with take_in.open("rb") as fh:
        r = client.post(
            f"/songs/{sid}/takes",
            files={"file": ("take.wav", fh, "audio/wav")},
            data={"name": "Guitarra base", "instrument": "guitar", "offset": "3.0", "latency_ms": "150"},
        )
    assert r.status_code == 201, r.text
    s = r.json()
    take = s["takes"][-1]
    assert take["name"] == "Guitarra base" and take["id"] in s["stems"]

    f = audio.stem_file(sid, take["id"], "hifi")
    t0 = onset(f)
    print(f"\nGravação começa em {t0:.3f} s da música (esperado 3,000)")
    assert abs(t0 - 3.0) < 0.02
    assert abs(dominant_freq(f, 3.5) - 880) < 3
    assert sf.info(f).duration <= song["duration"] + 0.05

    assert client.get(f"/songs/{sid}/stems/{take['id']}?quality=standard").status_code == 200
    assert client.get(f"/songs/{sid}/stems/{take['id']}?semitones=-1").status_code == 200

    assert client.delete(f"/songs/{sid}/takes/{take['id']}").status_code == 204
    s = client.get(f"/songs/{sid}").json()
    assert take["id"] not in s["stems"] and not s["takes"]
    assert not f.exists()
    assert client.delete(f"/songs/{sid}/takes/{take['id']}").status_code == 404


def test_sem_separacao(client, tmp_path):
    f = tmp_path / "ideia.wav"
    make_song(f)
    with f.open("rb") as fh:
        r = client.post("/songs", files={"file": ("ideia.wav", fh, "audio/wav")}, data={"separate": "false"})
    assert r.status_code == 201
    worker.wait_idle()
    s = client.get(f"/songs/{r.json()['id']}").json()
    assert s["status"] == "done" and s["stems"] == ["mix"] and s["separate"] is False
    assert s["analysis"]["key"]["name"] in ("C", "Am")
    assert client.delete(f"/songs/{s['id']}").status_code == 204


def test_pipeline_hifi(monkeypatch, tmp_path):
    """Confere a ligação das duas etapas (RoFormer -> Demucs) sem baixar os modelos."""
    calls = []

    def fake_model(model, src, out_dir, names):
        calls.append((model, Path(src).name, dict(names)))
        produced = {"vocals", "instrumental"} if model == config.VOCAL_MODEL else \
            {"drums", "bass", "guitar", "piano", "other", "vocals"}
        # O separador remove sublinhados e pontos nas extremidades dos nomes.
        lower = {k.lower(): v.strip("_. ") for k, v in names.items()}
        for stem in produced:
            shutil.copy(src, Path(out_dir) / f"{lower[stem]}.flac")

    monkeypatch.setattr(config, "SEPARATOR", "hifi")
    monkeypatch.setattr(audio, "_run_model", fake_model)
    src = tmp_path / "in.flac"
    make_song(tmp_path / "in.wav")
    audio.to_flac(tmp_path / "in.wav", src)

    out = tmp_path / "out"
    stems = audio.separate(src, out)
    assert stems == config.STEMS
    assert [c[0] for c in calls] == [config.VOCAL_MODEL, config.INSTRUMENT_MODEL]
    assert calls[1][1] == "instrumental.flac"  # Demucs roda sobre o instrumental
    files = sorted(p.name for p in out.iterdir())
    assert files == sorted([f"{s}.flac" for s in stems] + [f"{s}.m4a" for s in stems])


def test_pipeline_balanced_preserva_as_faixas_e_o_acompanhamento(monkeypatch, tmp_path):
    stages = []
    calls = []

    def fake_model(model, src, out_dir, names):
        calls.append((model, src.name))
        mix, rate = sf.read(src, dtype="float32")
        if model == config.RHYTHM_MODEL:
            scales = {"Bass": 0.125, "Drums": 0.25, "Vocals": 0.125, "Other": 0.5}
        else:
            scales = {"Guitar": 0.25, "Piano": 0.125}
        for name, scale in scales.items():
            sf.write(out_dir / f"{names[name]}.flac", mix * scale, rate, subtype="PCM_24")

    monkeypatch.setattr(config, "SEPARATOR", "balanced")
    monkeypatch.setattr(audio, "_run_model", fake_model)

    channel = np.linspace(-0.3, 0.5, 65536 + 127, dtype=np.float32)
    samples = np.column_stack((channel, -channel))
    src = tmp_path / "mix.wav"
    sf.write(src, samples, config.SAMPLE_RATE, subtype="PCM_24")
    out = tmp_path / "out"

    assert audio.separate(src, out, on_stage=stages.append) == config.STEMS
    assert calls == [(config.RHYTHM_MODEL, "mix.flac"), (config.INSTRUMENT_MODEL, "accompaniment.flac")]
    expected = {"vocals": 0.125, "drums": 0.25, "bass": 0.125, "guitar": 0.125, "piano": 0.0625, "other": 0.3125}
    for stem, scale in expected.items():
        flac = out / f"{stem}.flac"
        actual, rate = sf.read(flac, dtype="float32")
        assert rate == config.SAMPLE_RATE
        assert sf.info(flac).subtype == "PCM_24"
        np.testing.assert_allclose(actual, samples * scale, atol=5e-7)
        assert (out / f"{stem}.m4a").exists()
    assert stages == [
        "Separando bateria, baixo e voz (1 de 2)",
        "Separando guitarra e piano (2 de 2)",
        "Preparando o áudio para reprodução",
    ]


def test_gravacao_com_tom_e_velocidade(client, song, tmp_path):
    """Música tocando a 80% e +2 semitons: o músico toca 987,8 Hz durante 2,5 s reais.
    No original isso é 880 Hz durante 2,0 s de música."""
    sid = song["id"]
    take_in = tmp_path / "take_lento.wav"
    make_take(take_in, lead_silence=0.1, secs=2.5, freq=880 * 2 ** (2 / 12))
    with take_in.open("rb") as fh:
        r = client.post(
            f"/songs/{sid}/takes",
            files={"file": ("t.wav", fh, "audio/wav")},
            data={"offset": "2.0", "latency_ms": "100", "semitones": "2", "speed": "0.8"},
        )
    assert r.status_code == 201, r.text
    take = r.json()["takes"][-1]
    f = audio.stem_file(sid, take["id"], "hifi")

    y, sr = sf.read(f, dtype="float32", always_2d=True)
    active = np.where(np.abs(y[:, 0]) > 0.05)[0]
    start, length = active[0] / sr, (active[-1] - active[0]) / sr
    freq = dominant_freq(f, start + 0.5)
    print(f"\nGravação conformada: começa {start:.3f} s, dura {length:.2f} s, {freq:.1f} Hz (esperado 2,000 / 2,00 / 880)")
    assert abs(start - 2.0) < 0.03
    assert abs(length - 2.0) < 0.05
    assert abs(freq - 880) < 3
    assert client.delete(f"/songs/{sid}/takes/{take['id']}").status_code == 204
