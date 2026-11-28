FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# TORCH_INDEX=cpu para servidor sem GPU; cu121 para GPU NVIDIA (troque também SEPARATOR_EXTRA para gpu)
ARG TORCH_INDEX=cpu
ARG SEPARATOR_EXTRA=cpu
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/${TORCH_INDEX}

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt "audio-separator[${SEPARATOR_EXTRA}]>=0.48"

# Baixa os pesos dos modelos no build, para a primeira música não demorar.
# Ficam na imagem (/models), fora do volume de dados.
ENV MODEL_DIR=/models
ARG VOCAL_MODEL=model_bs_roformer_ep_317_sdr_12.9755.ckpt
ARG INSTRUMENT_MODEL=htdemucs_6s.yaml
RUN python -c "from audio_separator.separator import Separator as S; \
s = S(model_file_dir='/models', output_dir='/tmp'); \
s.load_model('${VOCAL_MODEL}'); s.load_model('${INSTRUMENT_MODEL}')"

COPY app ./app

ENV DATA_DIR=/data
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
