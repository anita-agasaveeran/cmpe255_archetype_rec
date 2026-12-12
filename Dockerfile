# ArchetypeRec serving image.
#
# Inference needs no GPU: a saved run is a handful of NumPy arrays and a Parquet file,
# and every endpoint is a dot product. Installing CPU-only PyTorch keeps the image
# around 1 GB instead of the 6 GB the default CUDA wheels would pull in.
#
# The model is NOT baked into the image. Runs are rebuilt by the pipeline and mounted
# at /run, so the same image serves any run without a rebuild.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so a code change does not re-download PyTorch.
COPY pyproject.toml README.md ./
COPY archetyperec/__init__.py archetyperec/__init__.py
RUN pip install --upgrade pip \
 && pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install . \
 && rm -rf /root/.cache

COPY archetyperec ./archetyperec
COPY configs ./configs
RUN pip install --no-deps -e .

# Run as a non-root user: the container only ever reads the mounted run directory.
RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV RUN_DIR=/run \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["sh", "-c", "python -m archetyperec serve --run-dir \"$RUN_DIR\" --host \"$HOST\" --port \"$PORT\""]
