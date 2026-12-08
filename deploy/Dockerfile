# syntax=docker/dockerfile:1
#
# Likelihood model catalog.
#
# The server introspects the package sources with `server/model_catalog.py` at runtime,
# so the repository is copied into the image (there is no build step) and the
# catalog is re-introspected whenever a model file changes (`LM_CATALOG_TTL`).
#
# Build (from the repository root, so the build context keeps the sources):
#   docker build -f deploy/Dockerfile -t likelihood-catalog .
#   docker run --rm -p 8000:8000 likelihood-catalog
#
# Models that need TensorFlow, PyTorch, Keras Tuner or scikit-learn are optional:
#   docker build -f deploy/Dockerfile --build-arg INSTALL_FULL_EXTRAS=true -t likelihood-catalog:full .
#
# GPU host (NVIDIA driver + Container Toolkit): build with the CUDA wheels and
# start the container with `--gpus all` (or use deploy/docker-compose.gpu.yml):
#   docker build -f deploy/Dockerfile --build-arg INSTALL_FULL_EXTRAS=true \
#     --build-arg INSTALL_CUDA=true -t likelihood-catalog:gpu .
#   docker run --rm --gpus all -p 8000:8000 likelihood-catalog:gpu

FROM python:3.12-slim AS runtime

# Install the optional `[full]` extras (tensorflow, torch, keras-tuner, ...).
ARG INSTALL_FULL_EXTRAS=true

# Install TensorFlow together with its CUDA wheels (`tensorflow[and-cuda]`)
# instead of the CPU build.  The host still needs a recent NVIDIA driver and the
# NVIDIA Container Toolkit, and the container must be started with access to the
# GPUs: `docker run --gpus all ...` or
# `docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml up`.
# Without this flag TensorFlow logs "Could not find cuda drivers on your machine,
# GPU will not be used" and trains on the CPU.
ARG INSTALL_CUDA=false

# NVIDIA_VISIBLE_DEVICES / NVIDIA_DRIVER_CAPABILITIES are read by the NVIDIA
# container runtime to mount the host driver libraries (libcuda.so,
# libnvidia-ml.so, ...) inside the container.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/likelihood \
    PYTHONPATH=/app/server \
    LM_HOST=0.0.0.0 \
    LM_PORT=8000 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# graphviz: renders the pydot/graphviz diagrams some models produce.
# libgomp1: OpenMP runtime used by the numpy/scipy/torch wheels.
RUN apt-get update \
    && apt-get install --no-install-recommends -y graphviz libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is reused while only the sources change.
# `requirements.txt` is the project's single dependency list; the lint/dev
# tooling it also carries (black, ruff, flake8, mypy, isort, pydocstyle,
# types-*) is filtered out because the server never needs it at runtime.
COPY requirements.txt ./
# BuildKit cache: the pip download cache survives rebuilds, so re-running the
# build after a requirements change does not re-download every wheel.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip \
    && grep -vE '^(black|mypy|flake8|isort|pydocstyle|ruff|types-)' requirements.txt > /tmp/requirements-runtime.txt \
    && python -m pip install -r /tmp/requirements-runtime.txt \
    && python -m pip install "fastapi>=0.110" "uvicorn[standard]>=0.27" \
    && if [ "${INSTALL_FULL_EXTRAS}" = "true" ]; then \
        if [ "${INSTALL_CUDA}" = "true" ]; then \
            python -m pip install "tensorflow[and-cuda]>=2.16"; \
            python -m pip install \
                "networkx" \
                "pyvis" \
                "keras-tuner" \
                "scikit-learn" \
                "torch"; \
        else \
            python -m pip install "tensorflow>=2.15.0"; \
            python -m pip install \
                "networkx" \
                "pyvis" \
                "keras-tuner" \
                "scikit-learn"; \
            python -m pip install "torch" \
                --index-url https://download.pytorch.org/whl/cpu; \
        fi \
    fi

# Unprivileged account: the catalog only reads the sources and the playground
# runs model code in child processes owned by the same user.
RUN groupadd --system --gid 1001 likelihood \
    && useradd --system --uid 1001 --gid likelihood --create-home likelihood

COPY --chown=likelihood:likelihood . .

# Training jobs, their artifacts and the serving store are written under
# /app/data.  The build context excludes data/ (see .dockerignore) and /app is
# owned by root, so create the tree with the ownership of the runtime user;
# otherwise the first job fails with
# "PermissionError: [Errno 13] Permission denied: '/app/data'".
RUN mkdir -p /app/data/output/training /app/data/output/serving /app/data/notebooks \
    && chown -R likelihood:likelihood /app/data

# Fail the build early when the server or the introspection layer is broken.
RUN python -c "import server_core, server_fastapi; print('catalog models:', len(server_core.CATALOG))"

USER likelihood

EXPOSE 8000

# Anonymous probes only need the liveness fields, so this also works with LM_API_TOKEN.
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import json,os,urllib.request; port=os.environ.get('LM_PORT','8000'); r=urllib.request.urlopen('http://127.0.0.1:'+port+'/api/health', timeout=4); raise SystemExit(0 if json.load(r).get('status')=='ok' else 1)"

# LM_HOST / LM_PORT are the defaults of the CLI, so `-e LM_PORT=9000` works.
CMD ["python", "server/server_fastapi.py"]
