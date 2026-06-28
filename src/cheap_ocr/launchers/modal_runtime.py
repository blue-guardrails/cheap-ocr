# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Modal app, image, and volumes for the cheap-ocr launcher.

One container holds both models on one GPU: PP-DocLayoutV3 layout detection
(PyTorch/ONNX) and GLM-OCR served by an in-container vLLM OpenAI server. The
image installs the GPU stack and ships the ``cheap_ocr`` source via PYTHONPATH;
GPU/runtime resources are read from ``CHEAP_OCR_*`` environment variables in
:mod:`cheap_ocr.config` (Modal evaluates decorators at import time).
"""

import os
from pathlib import Path

import modal

from ..config import APP_NAME

PACKAGE_DIR = Path(__file__).resolve().parent.parent  # .../cheap_ocr
REMOTE_PACKAGE_ROOT = "/root/app/cheap_ocr"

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
            "PYTHONPATH": "/root/app",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "VLLM_MEDIA_LOADING_THREAD_COUNT": os.environ.get("VLLM_MEDIA_LOADING_THREAD_COUNT", "8"),
        }
    )
    .add_local_dir(str(PACKAGE_DIR), remote_path=REMOTE_PACKAGE_ROOT)
)

app = modal.App(APP_NAME)
