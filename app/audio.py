"""Separação de faixas, codificação e transposição.

Pipeline hi-fi:
  1. BS-RoFormer separa voz e instrumental (estado da arte em voz).
  2. Demucs 6 faixas separa o instrumental em bateria, baixo, guitarra, piano e outros.
  3. Cada faixa é gravada em FLAC 44,1 kHz (mestre sem perda) e em AAC 256 kbps (modo econômico).
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from . import config

log = logging.getLogger("ensaio.audio")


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


def to_flac(src: Path, dest: Path, extra_filters: str | None = None, max_seconds: float | None = None) -> None:
    """Converte qualquer áudio para FLAC estéreo 44,1 kHz 24 bits."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if extra_filters:
        cmd += ["-af", extra_filters]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-ac", "2", "-ar", str(config.SAMPLE_RATE), "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
            "-c:a", "flac", str(dest)]
    _run(cmd)


def encode_standard(flac: Path) -> Path:
    """Gera a versão econômica (AAC) ao lado do FLAC."""
    dest = flac.with_suffix(".m4a")
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(flac), "-c:a", "aac", "-b:a", config.STANDARD_BITRATE,
          "-movflags", "+faststart", str(dest)])
    return dest


def stem_file(song_id: str, stem: str, quality: str) -> Path:
    return config.STEMS_DIR / song_id / f"{stem}.{config.QUALITIES[quality]['ext']}"


# ---------------------------------------------------------------- separação

_sep_lock = threading.Lock()
_separators: dict[str, object] = {}


def _separator(model: str):
    """Mantém um Separator carregado por modelo (carregar leva vários segundos)."""
    if model not in _separators:
        from audio_separator.separator import Separator  # import pesado, só quando precisa

        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(config.MODEL_DIR),
            output_format="FLAC",
            sample_rate=config.SAMPLE_RATE,
            use_soundfile=True,
            demucs_params={"segment_size": "Default", "shifts": config.DEMUCS_SHIFTS,
                           "overlap": 0.25, "segments_enabled": True},
        )
        sep.load_model(model_filename=model)
        _separators[model] = sep
    return _separators[model]


def _run_model(model: str, src: Path, out_dir: Path, names: dict[str, str]) -> None:
    sep = _separator(model)
    sep.output_dir = str(out_dir)
    if getattr(sep, "model_instance", None) is not None:
        sep.model_instance.output_dir = str(out_dir)
    sep.separate(str(src), names)


def _accompaniment_remainder(work_dir: Path, accompaniment: Path) -> None:
    """Preserva no canal Outros tudo que não foi extraído para guitarra ou piano."""
    with (
        sf.SoundFile(accompaniment) as source,
        sf.SoundFile(work_dir / "guitar.flac") as guitar,
        sf.SoundFile(work_dir / "piano.flac") as piano,
        sf.SoundFile(work_dir / "other.flac", "w", config.SAMPLE_RATE, 2, subtype="PCM_24") as other,
    ):
        for block in source.blocks(blocksize=65536, dtype="float32", always_2d=True):
            block -= guitar.read(len(block), dtype="float32", always_2d=True, fill_value=0)
            block -= piano.read(len(block), dtype="float32", always_2d=True, fill_value=0)
            other.write(block)


def _separate_balanced(src: Path, out_dir: Path, on_stage: Callable[[str], None] | None) -> None:
    with _sep_lock, TemporaryDirectory(dir=out_dir) as workspace:
        work_dir = Path(workspace)
        mix_path = work_dir / "mix.flac"
        accompaniment = work_dir / "accompaniment.flac"
        to_flac(src, mix_path)

        if on_stage is not None:
            on_stage("Separando bateria, baixo e voz (1 de 2)")
        _run_model(config.RHYTHM_MODEL, mix_path, work_dir, {
            "Bass": "bass", "Drums": "drums", "Vocals": "vocals", "Other": accompaniment.stem,
        })

        if on_stage is not None:
            on_stage("Separando guitarra e piano (2 de 2)")
        names = {stem.capitalize(): f"extra-{stem}" for stem in config.STEMS}
        names.update(Guitar="guitar", Piano="piano")
        _run_model(config.INSTRUMENT_MODEL, accompaniment, work_dir, names)

        _accompaniment_remainder(work_dir, accompaniment)
        for stem in config.STEMS:
            (work_dir / f"{stem}.flac").replace(out_dir / f"{stem}.flac")


def separate(src: Path, out_dir: Path, *, on_stage: Callable[[str], None] | None = None) -> list[str]:
    """Separa `src` e grava `<faixa>.flac` + `<faixa>.m4a` em `out_dir`. Retorna os nomes das faixas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = list(config.STEMS)

    if config.SEPARATOR == "fake":
        for name in stems:
            to_flac(src, out_dir / f"{name}.flac")
    elif config.SEPARATOR == "balanced":
        _separate_balanced(src, out_dir, on_stage)
        if on_stage is not None:
            on_stage("Preparando o áudio para reprodução")
    else:
        with _sep_lock:
            if config.SEPARATOR == "hifi":
                inst = out_dir / "instrumental.flac"
                residual = out_dir / "residual.flac"
                _run_model(config.VOCAL_MODEL, src, out_dir,
                           {"Vocals": "vocals", "Instrumental": inst.stem, "Other": inst.stem})
                if not inst.exists():
                    raise AudioError("O modelo de voz não gerou o instrumental")
                _run_model(config.INSTRUMENT_MODEL, inst, out_dir,
                           {"Drums": "drums", "Bass": "bass", "Guitar": "guitar", "Piano": "piano",
                            "Other": "other", "Vocals": residual.stem})
                inst.unlink(missing_ok=True)
                residual.unlink(missing_ok=True)
            else:
                _run_model(config.INSTRUMENT_MODEL, src, out_dir,
                           {s.capitalize(): s for s in stems})

        # Normaliza tudo para o mesmo formato mestre (24 bits, 44,1 kHz, estéreo)
        for name in stems:
            f = out_dir / f"{name}.flac"
            if not f.exists():
                raise AudioError(f"A separação não gerou a faixa {name}")
            tmp = out_dir / f"_{name}.tmp.flac"
            to_flac(f, tmp)
            tmp.replace(f)

    for name in stems:
        encode_standard(out_dir / f"{name}.flac")
    return stems


def single_track(src: Path, out_dir: Path, name: str = "mix") -> list[str]:
    """Sem separação: a música vira uma faixa só (útil para gravações próprias)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{name}.flac"
    to_flac(src, f)
    encode_standard(f)
    return [name]


def add_take(
    src: Path,
    out_dir: Path,
    take: str,
    offset: float,
    latency_ms: int,
    song_duration: float | None,
    semitones: int = 0,
    speed: float = 1.0,
) -> None:
    """Alinha uma gravação com a música e a converte para o tom e a velocidade originais.

    1. Remove a latência do início.
    2. Se foi gravada com a música transposta ou mais lenta/rápida, desfaz isso
       (Signalsmith): quem grava a 80% ouve a gravação certinha a 100%.
    3. Coloca silêncio até o ponto da música em que a gravação começou, para ela
       começar no 0:00 como as outras faixas.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / f"_{take}.work.flac"
    trim = f"atrim=start={latency_ms / 1000:.4f},asetpts=PTS-STARTPTS," if latency_ms > 0 else ""
    to_flac(src, work, f"{trim}aresample={config.SAMPLE_RATE}")

    if semitones != 0 or abs(speed - 1.0) > 1e-3:
        conformed = out_dir / f"_{take}.conformed.flac"
        stretch(work, conformed, semitones=-semitones, time_factor=1.0 / speed)
        conformed.replace(work)

    f = out_dir / f"{take}.flac"
    delay = f"adelay=delays={int(round(offset * 1000))}:all=1" if offset > 0 else None
    to_flac(work, f, delay, max_seconds=song_duration)
    work.unlink(missing_ok=True)
    encode_standard(f)


def mix(inputs: list[Path], dest: Path) -> None:
    """Soma várias faixas em um WAV mono 22 kHz (usado só para a análise harmônica)."""
    if not inputs:
        raise AudioError("Nenhuma faixa para mixar")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for p in inputs:
        cmd += ["-i", str(p)]
    cmd += ["-filter_complex", f"amix=inputs={len(inputs)}:normalize=0", "-ac", "1", "-ar", "22050", str(dest)]
    _run(cmd)


# ---------------------------------------------------------------- transposição

def stretch(src_flac: Path, dest_flac: Path, semitones: float = 0, time_factor: float = 1.0) -> None:
    """Muda tom e/ou duração com Signalsmith Stretch (MIT, alta qualidade).
    `time_factor` > 1 encurta (saída = entrada / time_factor); o tom é preservado."""
    import python_stretch as ps

    audio, sr = sf.read(str(src_flac), dtype="float32", always_2d=True)  # (amostras, canais)
    x = np.ascontiguousarray(audio.T)
    st = ps.Signalsmith.Stretch()
    st.preset(x.shape[0], sr)
    if semitones:
        st.setTransposeSemitones(float(semitones))
    if abs(time_factor - 1.0) > 1e-6:
        st.setTimeFactor(float(time_factor))
    y = np.clip(st.process(x), -1.0, 1.0)
    sf.write(str(dest_flac), y.T, sr, subtype="PCM_24", format="FLAC")


def transpose(src_flac: Path, semitones: int, dest: Path, quality: str) -> None:
    """Versão transposta de uma faixa, sem mudar a duração, no formato da qualidade pedida."""
    if quality == "hifi":
        stretch(src_flac, dest, semitones=semitones)
        return
    tmp_flac = dest.with_name(dest.stem + ".work.flac")
    stretch(src_flac, tmp_flac, semitones=semitones)
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_flac), "-c:a", "aac", "-b:a", config.STANDARD_BITRATE,
          "-movflags", "+faststart", str(dest)])
    tmp_flac.unlink(missing_ok=True)


def remove_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
