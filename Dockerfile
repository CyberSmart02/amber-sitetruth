# SiteTruth in one image: Python 3.12, Tesseract OCR, local faster-whisper (model baked in), the sample project
# and every recorded model answer, so `--offline` works with no key and no network.
#
#   docker build -t sitetruth .
#   docker run --rm sitetruth                                  # offline demo, no key
#   docker run --rm --env-file .env sitetruth demo             # live, with your Groq key in .env
#   docker run --rm --env-file .env -v "$PWD/runs:/app/runs" sitetruth eval   # results in ./runs/eval
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf SITETRUTH_HOST=0.0.0.0

WORKDIR /app
# Graphiti memory is optional (it needs an OpenAI key): build with --build-arg EXTRAS=llm,ocr,local,graphiti
ARG EXTRAS=llm,ocr,local
COPY pyproject.toml README.md ./
COPY sitetruth ./sitetruth
RUN pip install ".[${EXTRAS}]"

# speech-to-text model for live runs (offline runs replay recorded transcripts)
ARG WHISPER_MODEL=base.en
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')"

COPY . .
RUN useradd --create-home sitetruth && mkdir -p runs && chown -R sitetruth /app /opt/hf
USER sitetruth

EXPOSE 8000
ENTRYPOINT ["sitetruth"]
CMD ["--offline", "demo"]
