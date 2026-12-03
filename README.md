# Ensaio API

> [Versão em português](README.pt-BR.md)

Open-source backend for **Ensaio**, a free rehearsal tool for bands. It splits songs into stems
(vocals, drums, bass, guitar, piano, other), detects BPM, key and chords, transposes with high
quality, and receives recordings made on top of the song.

Ensaio is meant as a free alternative to paid stem-separation apps, aimed at volunteer church and
community bands that rehearse on a tight budget.

The client app (Android, iOS, Windows, Linux and macOS) lives in
[ensaio-app](https://github.com/gabrielfcalixto/ensaio-app).

## Quality

| Step | How it is done |
|---|---|
| Default separation (`balanced`) | Demucs `htdemucs` for drums, bass and vocals, then `htdemucs_6s` for guitar and piano |
| Vocal-focused separation (`hifi`) | BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755`) followed by Demucs `htdemucs_6s` |
| Master format | Lossless FLAC, 24-bit / 44.1 kHz stereo |
| Data-saving format | AAC 256 kbps, generated from the master |
| Pitch shifting | Signalsmith Stretch (MIT): same duration, without the metallic sound of naive methods |
| Recordings | Lossless WAV from the app, aligned by offset and latency, converted to 24-bit FLAC |

In the default mode, guitar and piano are extracted from the accompaniment after drums, bass and
vocals are separated. The Other stem holds the rest of that accompaniment. Guitar and piano quality
depends on the original mix.

### Processing time (estimate, 4-minute song)

| Mode | GPU (RTX 3060 or similar) | CPU (8 cores) |
|---|---|---|
| `hifi` | 30 to 60 s | 15 to 30 min |
| `demucs` | 15 to 25 s | 4 to 8 min |

The `balanced` mode runs two Demucs models. The library shows which step is in progress.

## Recording on top of a song

The app records voice or an instrument while the song plays and sends it to `POST /songs/{id}/takes`.
The server:

1. removes the device latency from the start of the file;
2. if the song was transposed or slowed down/sped up during recording, converts the take back to the
   original key and tempo (record at 80% and it plays back in sync at 100%);
3. pads silence up to the point of the song where the take started.

The take becomes a stem like any other: volume, mute, solo, key and speed all work the same.

A recording can also be uploaded on its own as a new song (`separate=false`). It is not separated,
but it gets BPM, key and chords, and can receive other takes on top.

## Running

### Docker (recommended)

```bash
docker compose up --build
```

The API runs at `http://localhost:8000`, with interactive docs at `http://localhost:8000/docs`.
Model weights are downloaded during the build and stored in the image.
Compose uses `balanced` mode with one pass per model. Set `SEPARATOR=demucs` to separate all six
stems in a single step.

With an NVIDIA GPU: in `docker-compose.yml`, set `TORCH_INDEX` to `cu121` and `SEPARATOR_EXTRA` to
`gpu`, and uncomment the `deploy` block. To enable two-stage separation, set `SEPARATOR=hifi` and
`DEMUCS_SHIFTS=2` in the Compose environment.

### Local

Requires Python 3.11 and ffmpeg.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -r requirements-ml.txt
uvicorn app.main:app --reload --host 0.0.0.0
```

Models are downloaded on the first song, into `data/models`.

To work on the app without a GPU or model downloads, run with `SEPARATOR=fake` (no need for
`requirements-ml.txt`): the original audio is copied to each stem and everything else works normally.

```bash
pip install -r requirements-dev.txt
SEPARATOR=fake uvicorn app.main:app --reload --host 0.0.0.0
```

### Tests

```bash
SEPARATOR=fake DATA_DIR=/tmp/ensaio-test python -m pytest -q -s tests
```

The tests generate synthetic audio and check:
- BPM, key and the C - G - Am - F progression
- 24-bit / 44.1 kHz FLAC master and AAC version
- +2 semitone transposition (440 Hz becomes 494 Hz) without changing duration
- a take with 150 ms latency starting at exactly the right point in the song
- a take recorded at 80% and +2 semitones converted back to the original duration and pitch
- the wiring of the two hi-fi stages (RoFormer, then Demucs on the instrumental)

They also run on GitHub Actions on every push.

## Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/health` | status, models and quality options |
| POST | `/songs` | upload audio (`file`, optional `title` and `separate`) |
| GET | `/songs` | list songs |
| GET | `/songs/{id}` | details, analysis, stems and takes |
| PATCH | `/songs/{id}` | rename (`title`) |
| DELETE | `/songs/{id}` | delete everything for the song |
| POST | `/songs/{id}/retry` | reprocess after an error |
| GET | `/songs/{id}/stems/{stem}` | stream (`quality=hifi\|standard`, `semitones=-12..12`) |
| POST | `/songs/{id}/takes` | upload a take (`file`, `name`, `instrument`, `offset`, `latency_ms`, `semitones`, `speed`) |
| DELETE | `/songs/{id}/takes/{take}` | delete a take |
| GET | `/songs/{id}/original` | original file |

## Environment variables

| Name | Default | |
|---|---|---|
| `SEPARATOR` | `hifi` (`balanced` in Docker Compose) | `balanced`, `hifi`, `demucs` or `fake` (development) |
| `VOCAL_MODEL` | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` | any vocal model supported by audio-separator |
| `INSTRUMENT_MODEL` | `htdemucs_6s.yaml` | |
| `DEMUCS_SHIFTS` | `2` | 1 to 10: more passes, better quality, more time |
| `STANDARD_BITRATE` | `256k` | AAC bitrate |
| `MAX_UPLOAD_MB` | `100` | |
| `API_KEY` | empty | if set, requires the `X-API-Key` header |
| `DATA_DIR` | `./data` | uploads, stems, cache and SQLite |
| `MODEL_DIR` | `DATA_DIR/models` | model weights (`/models` in the Docker image) |

## Architecture

```
FastAPI ──queue──> worker
   │                ├─ BS-RoFormer (vocals) ─> Demucs (instruments)
   │                ├─ ffmpeg (FLAC, AAC, take alignment)
   │                ├─ Signalsmith (pitch and tempo)
   │                └─ librosa (BPM, key, chords)
   └─ SQLite + files in DATA_DIR
```

Key and chord analysis runs on the sum of bass, guitar, piano and other, without vocals and drums,
which makes detection much more accurate than using the full mix.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

The code is released under the [MIT License](LICENSE).

Dependencies: audio-separator (MIT), Demucs (MIT), Signalsmith Stretch (MIT), librosa (ISC),
FastAPI (MIT), ffmpeg (LGPL in the default build). Vocal model weights are published by the
community, each under its own license: check the license of the model you choose before using it
commercially.
