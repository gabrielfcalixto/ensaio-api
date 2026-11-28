# Ensaio API

Backend do Ensaio: separa músicas em faixas (voz, bateria, baixo, guitarra, piano, outros) com Demucs
e detecta BPM, tom e acordes com librosa.

O app (Android, iOS, Windows, Linux e macOS) fica em [ensaio-app](https://github.com/gabrielfcalixto/ensaio-app).

## Por que Python

O gargalo é a separação de faixas, que é inferência de rede neural. Quem decide a velocidade é a GPU
e o PyTorch (C++/CUDA por baixo), não a linguagem da API. Uma música leva segundos na GPU, e cada
requisição da API leva milissegundos, então Go ou Rust na API não mudariam nada perceptível.

Tempo médio para separar uma música de 4 min com `htdemucs_6s`:
- GPU (RTX 3060 ou similar): 10 a 20 s
- CPU (8 núcleos): 3 a 6 min

## Rodando

### Docker (recomendado)

```bash
docker compose up --build
```

A API sobe em `http://localhost:8000`, com documentação interativa em `http://localhost:8000/docs`.
Para GPU, troque `TORCH_INDEX` para `cu121`, `DEMUCS_DEVICE` para `cuda` e descomente o bloco
`deploy` no `docker-compose.yml`.

### Local

Precisa de Python 3.11 e ffmpeg.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -r requirements-ml.txt
uvicorn app.main:app --reload --host 0.0.0.0
```

Para desenvolver o app sem esperar a separação, rode com `SEPARATOR=fake` (dispensa torch e demucs):
ele copia o áudio original para cada faixa e faz a análise normalmente.

```bash
pip install -r requirements-dev.txt
SEPARATOR=fake uvicorn app.main:app --reload --host 0.0.0.0
```

### Testes

```bash
SEPARATOR=fake DATA_DIR=/tmp/ensaio-test python -m pytest -q -s tests
```

O teste gera uma progressão C - G - Am - F a 120 BPM e confere BPM, tom, acordes, streaming com
Range, transposição e exclusão. Roda também no GitHub Actions a cada push.

## Endpoints

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | status e faixas do modelo |
| POST | `/songs` | envia áudio (`file`, `title` opcional) |
| GET | `/songs` | lista |
| GET | `/songs/{id}` | detalhes, análise e faixas |
| PATCH | `/songs/{id}` | renomeia (`title`) |
| DELETE | `/songs/{id}` | apaga tudo da música |
| POST | `/songs/{id}/retry` | reprocessa se deu erro |
| GET | `/songs/{id}/stems/{stem}?semitones=N` | stream da faixa, opcionalmente transposta (-12 a +12) |
| GET | `/songs/{id}/original` | arquivo original |

## Variáveis de ambiente

| Nome | Padrão | |
|---|---|---|
| `SEPARATOR` | `demucs` | `fake` para desenvolvimento |
| `DEMUCS_MODEL` | `htdemucs_6s` | `htdemucs` (4 faixas, mais rápido) ou `htdemucs_ft` (4 faixas, melhor qualidade) |
| `DEMUCS_DEVICE` | `cpu` | `cuda` com GPU |
| `MAX_UPLOAD_MB` | `50` | |
| `API_KEY` | vazio | se definido, exige header `X-API-Key` |
| `DATA_DIR` | `./data` | uploads, faixas, cache e SQLite |

## Arquitetura

```
FastAPI ──fila──> worker
   │                ├─ Demucs (separação)
   │                ├─ ffmpeg (mix harmônico e transposição)
   │                └─ librosa (BPM, tom, acordes)
   └─ SQLite + arquivos em DATA_DIR
```

A análise de tom e acordes roda sobre a soma de baixo, guitarra, piano e outros, sem voz e sem
bateria, o que deixa a detecção bem mais precisa do que usar a música inteira.

## Próximos passos

1. Repertório: lista ordenada de músicas com o tom de cada uma salvo
2. Letra sincronizada com Whisper
3. Detecção de acordes com modelo treinado (BTC ou madmom) para sétimas e inversões
4. Celery + Redis e storage S3 para produção com vários usuários
5. Login e compartilhamento com a banda

## Licenças das dependências

Demucs (MIT), librosa (ISC), FastAPI (MIT), ffmpeg (LGPL na build padrão). Nenhuma impede uso
comercial. O Rubber Band, se usado no futuro para transposição, é GPL e exige licença comercial.
