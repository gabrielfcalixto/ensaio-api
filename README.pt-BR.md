# Ensaio API

> [English version](README.md)

Backend do Ensaio: separa músicas em faixas (voz, bateria, baixo, guitarra, piano, outros), detecta
BPM, tom e acordes, transpõe com alta qualidade e recebe gravações feitas por cima das músicas.

O app (Android, iOS, Windows, Linux e macOS) fica em [ensaio-app](https://github.com/gabrielfcalixto/ensaio-app).

## Qualidade

| Etapa | Como é feita |
|---|---|
| Separação padrão (`balanced`) | Demucs `htdemucs` para bateria, baixo e voz, seguido de `htdemucs_6s` para guitarra e piano |
| Separação com foco em voz (`hifi`) | BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755`) seguido de Demucs `htdemucs_6s` |
| Formato mestre | FLAC 24 bits / 44,1 kHz estéreo, sem perda |
| Formato econômico | AAC 256 kbps, gerado a partir do mestre |
| Mudança de tom | Signalsmith Stretch (MIT), mesma duração e sem o som metálico dos métodos simples |
| Gravações | WAV sem perda do app, alinhadas por offset e latência, convertidas para FLAC 24 bits |

No modo padrão, guitarra e piano são extraídos do acompanhamento depois da separação de bateria,
baixo e voz. A faixa Outros contém o restante desse acompanhamento. A qualidade da guitarra e do piano
varia conforme a mistura original.

### Tempo de processamento (estimativa, música de 4 min)

| Modo | GPU (RTX 3060 ou similar) | CPU (8 núcleos) |
|---|---|---|
| `hifi` | 30 a 60 s | 15 a 30 min |
| `demucs` | 15 a 25 s | 4 a 8 min |

O modo `balanced` roda dois modelos Demucs. A biblioteca mostra qual etapa está em andamento.

## Gravações por cima da música

O app grava voz ou instrumento enquanto a música toca e envia para `POST /songs/{id}/takes`. O servidor:

1. desconta a latência do aparelho do início do arquivo;
2. se a música estava transposta ou mais lenta/rápida durante a gravação, converte a gravação de volta
   para o tom e a velocidade originais (quem grava a 80% ouve a gravação certinha a 100%);
3. coloca silêncio até o ponto da música em que a gravação começou.

A gravação vira uma faixa como as outras: volume, mute, solo, tom e velocidade funcionam igual.

Também dá para enviar uma gravação sozinha como música nova (`separate=false`). Ela não é
separada, mas ganha BPM, tom e acordes, e pode receber outras gravações por cima.

## Rodando

### Docker (recomendado)

```bash
docker compose up --build
```

A API sobe em `http://localhost:8000`, com documentação interativa em `http://localhost:8000/docs`.
Os pesos dos modelos são baixados durante o build e ficam na imagem.
O Compose usa o modo `balanced` com uma passada por modelo. Defina `SEPARATOR=demucs` para separar
as seis faixas em uma só etapa.

Com GPU NVIDIA: no `docker-compose.yml`, troque `TORCH_INDEX` para `cu121` e `SEPARATOR_EXTRA` para
`gpu`, e descomente o bloco `deploy`. Para ativar as duas etapas de separação, defina
`SEPARATOR=hifi` e `DEMUCS_SHIFTS=2` no ambiente do Compose.

### Local

Precisa de Python 3.11 e ffmpeg.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -r requirements-ml.txt
uvicorn app.main:app --reload --host 0.0.0.0
```

Os modelos são baixados na primeira música, para a pasta `data/models`.

Para desenvolver o app sem GPU e sem baixar modelos, rode com `SEPARATOR=fake` (dispensa
`requirements-ml.txt`): o áudio original é copiado para cada faixa e todo o resto funciona normalmente.

```bash
pip install -r requirements-dev.txt
SEPARATOR=fake uvicorn app.main:app --reload --host 0.0.0.0
```

### Testes

```bash
SEPARATOR=fake DATA_DIR=/tmp/ensaio-test python -m pytest -q -s tests
```

Os testes geram áudio sintético e conferem:
- BPM, tom e a progressão C - G - Am - F
- mestre em FLAC 24 bits / 44,1 kHz e versão AAC
- transposição de +2 semitons (440 Hz vira 494 Hz) sem mudar a duração
- gravação com 150 ms de latência começando exatamente no ponto certo da música
- gravação feita a 80% e +2 semitons convertida para a duração e a nota originais
- a ligação das duas etapas do modo hi-fi (RoFormer, depois Demucs sobre o instrumental)

Rodam também no GitHub Actions a cada push.

## Endpoints

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | status, modelos e qualidades |
| POST | `/songs` | envia áudio (`file`, `title` e `separate` opcionais) |
| GET | `/songs` | lista |
| GET | `/songs/{id}` | detalhes, análise, faixas e gravações |
| PATCH | `/songs/{id}` | renomeia (`title`) |
| DELETE | `/songs/{id}` | apaga tudo da música |
| POST | `/songs/{id}/retry` | reprocessa se deu erro |
| GET | `/songs/{id}/stems/{faixa}` | stream (`quality=hifi\|standard`, `semitones=-12..12`) |
| POST | `/songs/{id}/takes` | envia gravação (`file`, `name`, `instrument`, `offset`, `latency_ms`, `semitones`, `speed`) |
| DELETE | `/songs/{id}/takes/{take}` | apaga gravação |
| GET | `/songs/{id}/original` | arquivo original |

## Variáveis de ambiente

| Nome | Padrão | |
|---|---|---|
| `SEPARATOR` | `hifi` (`balanced` no Docker Compose) | `balanced`, `hifi`, `demucs` ou `fake` (desenvolvimento) |
| `VOCAL_MODEL` | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` | qualquer modelo de voz do audio-separator |
| `INSTRUMENT_MODEL` | `htdemucs_6s.yaml` | |
| `DEMUCS_SHIFTS` | `2` | 1 a 10: mais passadas, mais qualidade e mais tempo |
| `STANDARD_BITRATE` | `256k` | bitrate do AAC |
| `MAX_UPLOAD_MB` | `100` | |
| `API_KEY` | vazio | se definido, exige header `X-API-Key` |
| `DATA_DIR` | `./data` | uploads, faixas, cache e SQLite |
| `MODEL_DIR` | `DATA_DIR/models` | pesos dos modelos (`/models` na imagem Docker) |

## Arquitetura

```
FastAPI ──fila──> worker
   │                ├─ BS-RoFormer (voz) ─> Demucs (instrumentos)
   │                ├─ ffmpeg (FLAC, AAC, alinhamento das gravações)
   │                ├─ Signalsmith (tom e tempo)
   │                └─ librosa (BPM, tom, acordes)
   └─ SQLite + arquivos em DATA_DIR
```

A análise de tom e acordes roda sobre a soma de baixo, guitarra, piano e outros, sem voz e sem
bateria, o que deixa a detecção bem mais precisa do que usar a música inteira.

## Licenças das dependências

audio-separator (MIT), Demucs (MIT), Signalsmith Stretch (MIT), librosa (ISC), FastAPI (MIT),
ffmpeg (LGPL na build padrão). O código não impede uso comercial. Os pesos dos modelos de voz
são publicados pela comunidade, cada um com a sua licença: confira a do modelo escolhido antes de
lançar o app comercialmente.
