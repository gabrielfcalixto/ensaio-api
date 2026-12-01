FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# TORCH_INDEX=cpu para servidor sem GPU; cu121 para GPU NVIDIA (troque também SEPARATOR_EXTRA para gpu)
ARG TORCH_INDEX=cpu
ARG SEPARATOR_EXTRA=cpu
ARG TORCH_VERSION=2.5.1
ARG TORCHVISION_VERSION=0.20.1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/${TORCH_INDEX} \
    "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"

COPY requirements.txt ./
# Mantém os wheels do índice escolhido ao resolver as dependências transitivas.
RUN pip install --no-cache-dir -r requirements.txt "audio-separator[${SEPARATOR_EXTRA}]==0.48.0" \
    "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
 && pip check

# Baixa os pesos dos modelos no build, para a primeira música não demorar.
# Ficam na imagem (/models), fora do volume de dados.
ENV MODEL_DIR=/models
ARG VOCAL_MODEL=model_bs_roformer_ep_317_sdr_12.9755.ckpt
ARG INSTRUMENT_MODEL=htdemucs_6s.yaml
RUN python -c "from audio_separator.separator import Separator as S; \
s = S(model_file_dir='/models', output_dir='/tmp'); \
s.load_model('${VOCAL_MODEL}'); s.load_model('${INSTRUMENT_MODEL}')"
RUN python -c "from audio_separator.separator import Separator; Separator(model_file_dir='/models', output_dir='/tmp').load_model('htdemucs.yaml')"

COPY app ./app

ENV DATA_DIR=/data
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
