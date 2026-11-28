FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# TORCH_INDEX=cpu para servidor sem GPU; cu121 para GPU NVIDIA
ARG TORCH_INDEX=cpu
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/${TORCH_INDEX}

COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ml.txt

# Baixa os pesos do modelo no build para a primeira música não demorar
ARG DEMUCS_MODEL=htdemucs_6s
RUN python -c "from demucs.pretrained import get_model; get_model('${DEMUCS_MODEL}')"

COPY app ./app

ENV DATA_DIR=/data
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
