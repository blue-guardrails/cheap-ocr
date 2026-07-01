# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Modal app, image, and volumes for the cheap-ocr launcher.

One container holds both models on one GPU: PP-DocLayoutV3 layout detection
(PyTorch/ONNX) and GLM-OCR served by an in-container vLLM OpenAI server. The
image installs the GPU stack and ships the ``cheap_ocr`` source via PYTHONPATH;
the GPU/container resource constants below are read from ``CHEAP_OCR_*``
environment variables at import time, since Modal evaluates the ``@app.cls``
resource decorator at import.
"""

import os
from pathlib import Path

import modal

from cheap_ocr.config.env import APP_NAME, VLLM_SPECULATIVE_CONFIG

PACKAGE_DIR = Path(__file__).resolve().parents[2]  # .../cheap_ocr
REMOTE_PACKAGE_ROOT = "/root/app/cheap_ocr"

_MINUTES = 60

# GPU + container resources for the Modal worker. Consumed only by this launcher's
# ``@app.cls`` decorator (see :mod:`cheap_ocr.integrations.modal.workers`); bare-metal
# users choose these at provisioning time instead.
GPU = os.environ.get("CHEAP_OCR_GPU", "A100-40GB")
_CPU_REQUEST = float(os.environ.get("CHEAP_OCR_CPU_CORES", "16"))
_CPU_LIMIT_RAW = os.environ.get("CHEAP_OCR_CPU_LIMIT")
CPU_CORES: float | tuple[float, float] = (
    (_CPU_REQUEST, float(_CPU_LIMIT_RAW)) if _CPU_LIMIT_RAW else _CPU_REQUEST
)
SCALEDOWN_WINDOW = int(os.environ.get("CHEAP_OCR_SCALEDOWN_WINDOW_SECONDS", str(15 * _MINUTES)))
STARTUP_TIMEOUT = int(os.environ.get("CHEAP_OCR_STARTUP_TIMEOUT_SECONDS", str(20 * _MINUTES)))
CALL_TIMEOUT = int(os.environ.get("CHEAP_OCR_TIMEOUT_SECONDS", str(6 * 60 * _MINUTES)))
MAX_CONTAINERS = int(os.environ.get("CHEAP_OCR_MAX_CONTAINERS", "1"))

_secret_names = [
    name.strip()
    for name in os.environ.get(
        "CHEAP_OCR_MODAL_SECRET_NAMES", os.environ.get("CHEAP_OCR_MODAL_SECRET_NAME", "")
    ).split(",")
    if name.strip()
]
MODAL_SECRETS = [modal.Secret.from_name(name) for name in _secret_names]

# Shared volumes so already-downloaded weights and compiled kernels are reused
# across runs and across machines.
hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

PACKAGES = [
    "vllm==0.21.0",
    "transformers>=5.3.0",
    "accelerate>=1.13.0",
    "sentencepiece>=0.2.0",
    "pillow>=10.0.0",
    "numpy>=1.26.0",
    "opencv-python-headless>=4.10.0",
    "pypdfium2>=4.30.0",
    "aiohttp>=3.13.0",
    "huggingface-hub>=0.27.0",
    "onnxruntime-gpu>=1.20.0",
    "tensorrt>=10.0.0,<11",
    "onnx>=1.17.0",
    "fsspec>=2026.6.0",
    "adlfs>=2026.5.0",
    "azure-identity>=1.25.3",
    "azure-storage-blob>=12.30.0",
    "s3fs>=2026.6.0",
    "gcsfs>=2026.6.0",
]
if os.environ.get("OCR_INCLUDE_PYMUPDF", "0").lower() in {"1", "true", "yes"}:
    PACKAGES.append("pymupdf>=1.27.2.3")

STORAGE_PACKAGES = [
    "aiohttp>=3.13.0",
    "pillow>=10.0.0",
    "pypdfium2>=4.30.0",
    "fsspec>=2026.6.0",
    "adlfs>=2026.5.0",
    "azure-identity>=1.25.3",
    "azure-storage-blob>=12.30.0",
    "s3fs>=2026.6.0",
    "gcsfs>=2026.6.0",
]

_COMMON_ENV = {
    "PYTHONPATH": "/root/app",
    "CHEAP_OCR_MODAL_SECRET_NAMES": ",".join(_secret_names),
}
_RUNTIME_ENV = {
    "CHEAP_OCR_MODEL": os.environ.get("CHEAP_OCR_MODEL", "zai-org/GLM-OCR"),
    "CHEAP_OCR_MODEL_REVISION": os.environ.get("CHEAP_OCR_MODEL_REVISION", ""),
    "CHEAP_OCR_SERVED_NAME": os.environ.get("CHEAP_OCR_SERVED_NAME", "glm-ocr"),
    "CHEAP_OCR_GPU_MEMORY_UTILIZATION": os.environ.get("CHEAP_OCR_GPU_MEMORY_UTILIZATION", "0.60"),
    "CHEAP_OCR_MAX_MODEL_LEN": os.environ.get("CHEAP_OCR_MAX_MODEL_LEN", "8192"),
    "CHEAP_OCR_MAX_NUM_SEQS": os.environ.get("CHEAP_OCR_MAX_NUM_SEQS", "1024"),
    "CHEAP_OCR_MAX_NUM_BATCHED_TOKENS": os.environ.get("CHEAP_OCR_MAX_NUM_BATCHED_TOKENS", "16384"),
    "CHEAP_OCR_API_SERVER_COUNT": os.environ.get("CHEAP_OCR_API_SERVER_COUNT", "4"),
    "CHEAP_OCR_ENFORCE_EAGER": os.environ.get("CHEAP_OCR_ENFORCE_EAGER", "0"),
    "CHEAP_OCR_SPECULATIVE_CONFIG": VLLM_SPECULATIVE_CONFIG,
    "CHEAP_OCR_VLLM_EXTRA_ARGS": os.environ.get("CHEAP_OCR_VLLM_EXTRA_ARGS", ""),
    "CHEAP_OCR_LAYOUT_BATCH_SIZE": os.environ.get("CHEAP_OCR_LAYOUT_BATCH_SIZE", "4"),
    "CHEAP_OCR_LAYOUT_BACKEND": os.environ.get("CHEAP_OCR_LAYOUT_BACKEND", "onnx"),
    "CHEAP_OCR_TRT_LAYOUT_CACHE": os.environ.get("CHEAP_OCR_TRT_LAYOUT_CACHE", "/root/.cache/vllm/trt_layout"),
    "CHEAP_OCR_TRT_BUILDER_OPT_LEVEL": os.environ.get(
        "CHEAP_OCR_TRT_BUILDER_OPT_LEVEL", os.environ.get("CHEAP_OCR_TRT_OPT_LEVEL", "1")
    ),
    "CHEAP_OCR_CROP_ENCODE_WORKERS": os.environ.get("CHEAP_OCR_CROP_ENCODE_WORKERS", "8"),
    "VLLM_MEDIA_LOADING_THREAD_COUNT": os.environ.get("VLLM_MEDIA_LOADING_THREAD_COUNT", "8"),
}

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install(*PACKAGES)
    # onnxruntime-gpu / TensorRT need the CUDA + TensorRT shared libs that ship in
    # the pip nvidia-*/tensorrt wheels; register their lib dirs so the dynamic
    # loader finds libcudart/libnvinfer at import time.
    .run_commands(
        "for d in /usr/local/lib/python3.12/site-packages/nvidia/*/lib "
        '/usr/local/lib/python3.12/site-packages/tensorrt_libs; do echo "$d"; done '
        "> /etc/ld.so.conf.d/onnx-trt.conf && ldconfig"
    )
    .env(
        {
            **_COMMON_ENV,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            **_RUNTIME_ENV,
        }
    )
    .add_local_dir(str(PACKAGE_DIR), remote_path=REMOTE_PACKAGE_ROOT)
)

storage_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*STORAGE_PACKAGES)
    .env(_COMMON_ENV)
    .add_local_dir(str(PACKAGE_DIR), remote_path=REMOTE_PACKAGE_ROOT)
)

app = modal.App(APP_NAME)
