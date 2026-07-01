"""Environment-derived runtime constants for cheap-ocr.

These values are read at import time because provider launchers (notably Modal)
consume them in decorators and image definitions. Set ``CHEAP_OCR_*`` variables
before starting the process.
"""

import os

APP_NAME = os.environ.get("CHEAP_OCR_APP_NAME", "cheap-ocr")

MODEL_NAME = os.environ.get("CHEAP_OCR_MODEL", "zai-org/GLM-OCR")
MODEL_REVISION = os.environ.get("CHEAP_OCR_MODEL_REVISION") or None
SERVED_MODEL_NAME = os.environ.get("CHEAP_OCR_SERVED_NAME", "glm-ocr")

_MINUTES = 60

# Local vLLM OpenAI-compatible server.
VLLM_PORT = int(os.environ.get("CHEAP_OCR_VLLM_PORT", "8000"))
VLLM_HEALTH_TIMEOUT = int(os.environ.get("CHEAP_OCR_VLLM_HEALTH_TIMEOUT_SECONDS", str(15 * _MINUTES)))

# vLLM tuning. Defaults target many small OCR crops on one A100-40GB shared with
# the layout model. The GPU is shared, so vLLM is capped well below 1.0: under
# concurrent OCR load its vision-encoder activations spike its footprint, and the
# co-located layout model needs several GiB of headroom for its own forward pass.
# Multiple API server processes parallelize CPU multimodal preprocessing.
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ.get("CHEAP_OCR_GPU_MEMORY_UTILIZATION", "0.60"))
VLLM_MAX_MODEL_LEN = int(os.environ.get("CHEAP_OCR_MAX_MODEL_LEN", "8192"))
VLLM_MAX_NUM_SEQS = int(os.environ.get("CHEAP_OCR_MAX_NUM_SEQS", "1024"))
VLLM_MAX_NUM_BATCHED_TOKENS = int(os.environ.get("CHEAP_OCR_MAX_NUM_BATCHED_TOKENS", "16384"))
# API server scale-out parallelizes the CPU-bound front-end (tokenization +
# multimodal preprocessing), but ONLY pays off with spare CPU cores. On a
# 16-core container, api-server-count=8 oversubscribed the CPU and tanked
# throughput (2.2 vs 8.0 pages/s), so keep it at 1 unless you also request many
# more vCPUs. (>1 also disables vLLM's scheduler stats logging.)
VLLM_API_SERVER_COUNT = int(os.environ.get("CHEAP_OCR_API_SERVER_COUNT", "4"))
VLLM_ENFORCE_EAGER = os.environ.get("CHEAP_OCR_ENFORCE_EAGER", "0").lower() in {"1", "true", "yes"}
# Optional speculative decoding (e.g. GLM MTP). JSON string passed to
# --speculative-config; empty disables it. Example:
# '{"method": "mtp", "num_speculative_tokens": 3}'
VLLM_SPECULATIVE_CONFIG = os.environ.get(
    "CHEAP_OCR_SPECULATIVE_CONFIG", '{"method": "mtp", "num_speculative_tokens": 3}'
)
VLLM_EXTRA_ARGS = os.environ.get("CHEAP_OCR_VLLM_EXTRA_ARGS", "")

# Layout detection runs first so vLLM measures the remaining free memory
# correctly at startup. NOTE: bigger layout batches HURT here — a larger layout
# forward monopolizes the shared GPU for a longer continuous stretch and stalls
# OCR decode (measured: batch 16 dropped throughput from ~8.2 to ~5.1 pages/s).
# Small batches interleave well: 1, 2, and 4 measured near-identical (~8.2), 4
# is the default. The TRT engine profile is built to match this batch.
LAYOUT_BATCH_SIZE = int(os.environ.get("CHEAP_OCR_LAYOUT_BATCH_SIZE", "4"))

# Layout backend: "onnx" runs the PaddleX RT-DETR ONNX via ONNX Runtime with the
# TensorRT execution provider (much faster, FP16); "transformers" runs the
# original PyTorch PP-DocLayoutV3. The TRT engine is built on first use and cached
# so later container starts skip the (slow) build.
LAYOUT_BACKEND = os.environ.get("CHEAP_OCR_LAYOUT_BACKEND", "onnx")
TRT_LAYOUT_CACHE = os.environ.get("CHEAP_OCR_TRT_LAYOUT_CACHE", "/root/.cache/vllm/trt_layout")
TRT_BUILDER_OPT_LEVEL = int(
    os.environ.get("CHEAP_OCR_TRT_BUILDER_OPT_LEVEL", os.environ.get("CHEAP_OCR_TRT_OPT_LEVEL", "1"))
)
