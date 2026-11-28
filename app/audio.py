"""Separação de faixas (Demucs) e utilitários de áudio via ffmpeg."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from . import config


class AudioError(RuntimeError):
    pass


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout)[-800:]
        raise AudioError(f"Falha ao executar {cmd[0]}: {tail}")


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError as exc:
        raise AudioError("Arquivo de áudio inválido ou corrompido") from exc


def separate(src: Path, out_dir: Path) -> list[str]:
    """Separa `src` em faixas e grava `<stem>.mp3` em `out_dir`. Retorna os nomes das faixas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = config.stem_names()

    if config.SEPARATOR == "fake":
        for name in names:
            _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "2", "-b:a", "192k", str(out_dir / f"{name}.mp3")])
        return names

    tmp = out_dir / "_demucs"
    _run([
        sys.executable, "-m", "demucs",
        "-n", config.DEMUCS_MODEL,
        "-d", config.DEMUCS_DEVICE,
        "--mp3", "--mp3-bitrate", "256",
        "-o", str(tmp),
        "--filename", "{stem}.{ext}",
        str(src),
    ])
    produced = tmp / config.DEMUCS_MODEL
    for name in names:
        f = produced / f"{name}.mp3"
        if not f.exists():
            raise AudioError(f"Demucs não gerou a faixa {name}")
        shutil.move(str(f), out_dir / f"{name}.mp3")
    shutil.rmtree(tmp, ignore_errors=True)
    return names


def mix(inputs: list[Path], dest: Path) -> None:
    """Soma várias faixas em um único WAV mono (usado para a análise harmônica)."""
    if not inputs:
        raise AudioError("Nenhuma faixa para mixar")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for p in inputs:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex", f"amix=inputs={len(inputs)}:normalize=0",
        "-ac", "1", "-ar", "22050", str(dest),
    ]
    _run(cmd)


def transpose(src: Path, semitones: int, dest: Path) -> None:
    """Muda o tom sem mudar a duração (asetrate + atempo, sem dependência GPL).
    Usado em plataformas onde o player não faz pitch em tempo real (iOS)."""
    ratio = 2 ** (semitones / 12)
    sr = 44100
    # atempo aceita 0.5–100; para ±12 semitons ficamos dentro do limite
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-af", f"aresample={sr},asetrate={sr * ratio:.4f},aresample={sr},atempo={1 / ratio:.6f}",
        "-b:a", "192k", str(dest),
    ])
