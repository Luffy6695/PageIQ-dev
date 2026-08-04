# PageIQ / DocSort — on-prem pipeline container (G-2).
#
# Fully self-contained: Python runtime, Tesseract OCR + English language pack,
# and ALL Python dependencies pinned via requirements.lock. No document or
# request ever leaves the container (00 §constraint 1 / 02 §2.5) — verify with:
#
#   docker build -t pageiq .
#   docker run --rm --network=none \
#     -v /path/to/pdfs:/data/input -v /path/to/out:/data/output \
#     pageiq run --input /data/input --output /data/output
#
# The --network=none run is the G-2 offline acceptance check: the pipeline must
# complete with networking disabled entirely.

FROM python:3.11-slim

# Tesseract OCR for scanned pages (C2). The Debian package bundles the English
# language pack (tesseract-ocr-eng) required for NYCFPF forms.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pinned dependencies first (layer caching: deps change less often than code).
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

# The application: pipeline code, config, and packaging metadata.
COPY pyproject.toml README.md ./
COPY backend/ backend/
COPY config/ config/
COPY scripts/ scripts/
RUN pip install --no-cache-dir --no-deps .

# Batch I/O convention: mount the PDF folder at /data/input and collect outputs
# from /data/output (02 §2.5 — on-prem file-share pattern).
VOLUME ["/data/input", "/data/output"]

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["pageiq"]
CMD ["--help"]
