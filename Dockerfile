# cheap-ocr GPU image: the linchpin shared by the bare-metal and RunPod paths.
# Carries the exact pinned CUDA + vLLM + TensorRT stack so users never fight wheels.
#
#   docker build -t cheap-ocr .
#   docker run --gpus all -v ~/.cache/huggingface:/root/.cache/huggingface \
#     cheap-ocr --source s3://bucket/in --target s3://bucket/out
#
# For a RunPod serverless endpoint, set the container start command to:
#   python -m cheap_ocr.launchers.runpod_handler
FROM nvidia/cuda:12.9.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

# uv for fast, reproducible installs and Python 3.12 management.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
RUN uv venv --python 3.12 /opt/venv

WORKDIR /app
COPY pyproject.toml constraints.txt README.md ./
COPY src ./src

# Install the GPU stack + cloud storage + RunPod worker, pinned via constraints.
RUN uv pip install -c constraints.txt ".[gpu,trt,azure,s3,gcs,runpod]"

# onnxruntime-gpu / TensorRT need the CUDA + TensorRT shared libs that ship in the
# pip nvidia-*/tensorrt wheels; register their lib dirs for the dynamic loader.
RUN { echo "${VIRTUAL_ENV}/lib/python3.12/site-packages/tensorrt_libs"; \
      for d in ${VIRTUAL_ENV}/lib/python3.12/site-packages/nvidia/*/lib; do echo "$d"; done; } \
      > /etc/ld.so.conf.d/onnx-trt.conf && ldconfig

ENV HF_XET_HIGH_PERFORMANCE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    VLLM_MEDIA_LOADING_THREAD_COUNT=8 \
    CHEAP_OCR_TRT_LAYOUT_CACHE=/root/.cache/vllm/trt_layout

# Bare-metal default. Override the command for RunPod (see header).
CMD ["cheap-ocr", "--help"]
