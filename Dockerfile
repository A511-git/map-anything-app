FROM python:3.12-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_HTTP_TIMEOUT=600 \
    UV_NETWORK_ATTEMPTS=5 \
    UV_CONCURRENT_INSTALLS=3

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN uv venv /opt/venv

# CUDA 13 wheel: sm_75, sm_80, sm_86, sm_90, sm_100, sm_120.
# The host driver must report CUDA 13.0 or newer.
RUN uv pip install \
    --python /opt/venv/bin/python \
    torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu130

WORKDIR /src
COPY pyproject.toml /src/pyproject.toml
COPY README.md /src/readme.md
COPY mapanything /src/mapanything

RUN uv pip install \
    --python /opt/venv/bin/python \
    huggingface_hub hydra-core natsort "opencv-python-headless==4.10.0.84" \
    orjson pillow-heif plyfile python-box requests "rerun-sdk~=0.24.1" \
    safetensors tensorboard tqdm trimesh "uniception==0.1.7" \
    && uv pip install --python /opt/venv/bin/python --no-deps /src


FROM python:3.12-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    CHECKPOINT_DIR=/checkpoints \
    MAP_DEVICE=cuda \
    MAP_FOV=90 \
    MAP_NUM_FACES=10 \
    MAP_FACE_SIZE=1024 \
    MAP_DINO_BATCH=all \
    MAP_SPLIT_BATCH=10 \
    MAP_MINIBATCH_SIZE=1 \
    MAP_VOXEL_SIZE=0.01 \
    MAP_MAX_DEPTH=50 \
    MAP_IGNORE_CALIBRATION=false \
    MAP_IGNORE_DEPTH=false \
    MAP_IGNORE_POSE=false \
    MAP_IGNORE_DEPTH_SCALE=false \
    MAP_IGNORE_POSE_SCALE=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY scripts/custom_scripts /app/scripts/custom_scripts
COPY app.py /app/app.py

RUN chmod +x /app/app.py \
    && mkdir -p /checkpoints /data/input /data/output

FROM runtime AS cli

ENTRYPOINT ["python", "/app/app.py"]
CMD ["--help"]

FROM runtime AS worker

COPY worker.py /app/worker.py

RUN cp /opt/venv/bin/python /opt/venv/bin/mapanything \
    && mkdir -p /tasks

ENTRYPOINT ["mapanything", "/app/worker.py"]
