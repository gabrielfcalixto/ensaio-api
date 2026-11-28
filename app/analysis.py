"""Análise musical: BPM, batidas, tom e acordes.

Usa librosa com métodos clássicos (templates de croma + perfis de Krumhansl).
É leve e roda em CPU. Para mais precisão nos acordes dá para trocar por um modelo
treinado (ex.: madmom CNNChordFeatureProcessor ou BTC) mantendo o mesmo formato de saída.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Perfis de Krumhansl-Kessler
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

SR = 22050
HOP = 512


def _chord_templates() -> tuple[np.ndarray, list[str]]:
    templates, names = [], []
    for root in range(12):
        for quality, intervals in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            t = np.zeros(12)
            for i in intervals:
                t[(root + i) % 12] = 1.0
            # tônica pesa um pouco mais para desempatar inversões
            t[root] = 1.3
            templates.append(t / np.linalg.norm(t))
            names.append(NOTES[root] + quality)
    return np.array(templates), names


_TEMPLATES, _CHORD_NAMES = _chord_templates()


def detect_key(chroma: np.ndarray) -> dict:
    profile = chroma.mean(axis=1)
    best = (-2.0, "C", "major")
    for i in range(12):
        for mode, ref in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            corr = float(np.corrcoef(profile, np.roll(ref, i))[0, 1])
            if corr > best[0]:
                best = (corr, NOTES[i], mode)
    corr, tonic, mode = best
    name = tonic + ("m" if mode == "minor" else "")
    return {"tonic": tonic, "mode": mode, "name": name, "confidence": round(max(corr, 0.0), 3)}


def detect_chords(chroma: np.ndarray, rms: np.ndarray, beat_frames: np.ndarray, duration: float) -> list[dict]:
    if len(beat_frames) < 2:
        beat_frames = np.arange(0, chroma.shape[1], int(SR / HOP))  # ~1 s
    bounds = np.unique(np.concatenate([[0], beat_frames, [chroma.shape[1]]]))
    sync = librosa.util.sync(chroma, bounds, aggregate=np.median)
    sync_rms = librosa.util.sync(rms[np.newaxis, :], bounds, aggregate=np.mean)[0]
    silence = sync_rms < (0.1 * float(np.max(rms) or 1.0))

    norms = np.linalg.norm(sync, axis=0)
    norms[norms == 0] = 1.0
    scores = _TEMPLATES @ (sync / norms)  # (24, n_segmentos)

    # Suavização simples: favorece manter o acorde anterior (evita trocas espúrias)
    n = scores.shape[1]
    labels: list[str] = []
    prev = -1
    for j in range(n):
        if silence[j]:
            labels.append("N")
            prev = -1
            continue
        s = scores[:, j].copy()
        if prev >= 0:
            s[prev] += 0.04
        idx = int(np.argmax(s))
        labels.append(_CHORD_NAMES[idx])
        prev = idx

    times = librosa.frames_to_time(bounds, sr=SR, hop_length=HOP)
    segments: list[dict] = []
    for j, label in enumerate(labels):
        start, end = float(times[j]), float(min(times[j + 1], duration))
        if end <= start:
            continue
        if segments and segments[-1]["chord"] == label:
            segments[-1]["end"] = round(end, 3)
        else:
            segments.append({"start": round(start, 3), "end": round(end, 3), "chord": label})

    # Junta trechos curtos demais (< 0,4 s) ao anterior
    cleaned: list[dict] = []
    for seg in segments:
        if cleaned and seg["end"] - seg["start"] < 0.4:
            cleaned[-1]["end"] = seg["end"]
        elif cleaned and cleaned[-1]["chord"] == seg["chord"]:
            cleaned[-1]["end"] = seg["end"]
        else:
            cleaned.append(seg)
    return cleaned


def analyze(path: Path, harmonic_path: Path | None = None) -> dict:
    """Analisa o arquivo. Se `harmonic_path` for dado (ex.: faixa sem bateria),
    usa ele para tom e acordes, o que melhora bastante a precisão."""
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    duration = float(len(y) / SR)

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP)
    bpm = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)

    if harmonic_path is not None and harmonic_path.exists():
        yh, _ = librosa.load(str(harmonic_path), sr=SR, mono=True)
        yh = yh[: len(y)]
    else:
        yh = librosa.effects.harmonic(y)

    chroma = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP)
    rms = librosa.feature.rms(y=yh, hop_length=HOP)[0]
    rms = np.pad(rms, (0, max(0, chroma.shape[1] - len(rms))))[: chroma.shape[1]]

    return {
        "duration": round(duration, 3),
        "bpm": round(bpm, 1),
        "beats": [round(float(b), 3) for b in beats],
        "key": detect_key(chroma),
        "chords": detect_chords(chroma, rms, beat_frames, duration),
    }
