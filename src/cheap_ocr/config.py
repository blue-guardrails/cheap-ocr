"""Provider-agnostic configuration for the cheap-ocr pipeline.

This module is intentionally free of any provider SDK import (no ``modal``,
no ``runpod``) so the engine can be imported and run on any GPU box. It holds:

- runtime/tuning constants read from ``CHEAP_OCR_*`` environment variables, and
- :class:`OcrConfig`, the user-facing per-run configuration.

The constants are read at import time because launchers (e.g. Modal) evaluate
resource decorators at import; set the environment variables before launching.
Constants prefixed for the GPU/container (``GPU``, ``CPU_CORES``, the timeout
windows) are only consumed by the Modal launcher; bare-metal and RunPod choose
those at provisioning time.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Self

from .settings import PdfRenderer, WorkflowSettings

APP_NAME = os.environ.get("CHEAP_OCR_APP_NAME", "cheap-ocr")

MODEL_NAME = os.environ.get("CHEAP_OCR_MODEL", "zai-org/GLM-OCR")
MODEL_REVISION = os.environ.get("CHEAP_OCR_MODEL_REVISION") or None
SERVED_MODEL_NAME = os.environ.get("CHEAP_OCR_SERVED_NAME", "glm-ocr")

MINUTES = 60

# GPU + container resources. Consumed by the Modal launcher's decorators only.
GPU = os.environ.get("CHEAP_OCR_GPU", "A100-40GB")
CPU_CORES = float(os.environ.get("CHEAP_OCR_CPU_CORES", "16"))
SCALEDOWN_WINDOW = int(os.environ.get("CHEAP_OCR_SCALEDOWN_WINDOW_SECONDS", str(15 * MINUTES)))
STARTUP_TIMEOUT = int(os.environ.get("CHEAP_OCR_STARTUP_TIMEOUT_SECONDS", str(20 * MINUTES)))
CALL_TIMEOUT = int(os.environ.get("CHEAP_OCR_TIMEOUT_SECONDS", str(6 * 60 * MINUTES)))

# Local vLLM OpenAI-compatible server.
VLLM_PORT = int(os.environ.get("CHEAP_OCR_VLLM_PORT", "8000"))
VLLM_HEALTH_TIMEOUT = int(os.environ.get("CHEAP_OCR_VLLM_HEALTH_TIMEOUT_SECONDS", str(15 * MINUTES)))

# vLLM tuning. Defaults target many small OCR crops on one A100-40GB shared with
# the layout model. The GPU is shared, so vLLM is capped well below 1.0: under
# concurrent OCR load its vision-encoder activations spike its footprint, and the
# co-located layout model needs several GiB of headroom for its own forward pass.
# Async scheduling removes inter-step GPU idle gaps; multiple API server
# processes parallelize CPU multimodal preprocessing.
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ.get("CHEAP_OCR_GPU_MEMORY_UTILIZATION", "0.60"))
VLLM_MAX_MODEL_LEN = int(os.environ.get("CHEAP_OCR_MAX_MODEL_LEN", "8192"))
VLLM_MAX_NUM_SEQS = int(os.environ.get("CHEAP_OCR_MAX_NUM_SEQS", "1024"))
VLLM_MAX_NUM_BATCHED_TOKENS = int(os.environ.get("CHEAP_OCR_MAX_NUM_BATCHED_TOKENS", "16384"))
# API server scale-out parallelizes the CPU-bound front-end (tokenization +
# multimodal preprocessing), but ONLY pays off with spare CPU cores. On a
# 16-core container, api-server-count=8 oversubscribed the CPU and tanked
# throughput (2.2 vs 8.0 pages/s), so keep it at 1 unless you also request many
# more vCPUs. (>1 also disables vLLM's scheduler stats logging.)
VLLM_API_SERVER_COUNT = int(os.environ.get("CHEAP_OCR_API_SERVER_COUNT", "1"))
VLLM_ASYNC_SCHEDULING = os.environ.get("CHEAP_OCR_ASYNC_SCHEDULING", "1").lower() in {"1", "true", "yes"}
VLLM_ENFORCE_EAGER = os.environ.get("CHEAP_OCR_ENFORCE_EAGER", "0").lower() in {"1", "true", "yes"}
# OCR crops are unique, so prefix caching just wastes CPU on hashing (observed
# ~0.2% hit rate). The PaddleOCR-VL recipe recommends disabling it for OCR.
VLLM_ENABLE_PREFIX_CACHING = os.environ.get("CHEAP_OCR_ENABLE_PREFIX_CACHING", "0").lower() in {"1", "true", "yes"}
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
# Small batches interleave well: 1, 2, and 4 measured near-identical (~8.2), so 1
# is the default. The TRT engine profile is built to match this batch.
LAYOUT_BATCH_SIZE = int(os.environ.get("CHEAP_OCR_LAYOUT_BATCH_SIZE", "1"))

# Layout backend: "onnx" runs the PaddleX RT-DETR ONNX via ONNX Runtime with the
# TensorRT execution provider (much faster, FP16); "transformers" runs the
# original PyTorch PP-DocLayoutV3. The TRT engine is built on first use and cached
# so later container starts skip the (slow) build.
LAYOUT_BACKEND = os.environ.get("CHEAP_OCR_LAYOUT_BACKEND", "onnx")
TRT_LAYOUT_CACHE = os.environ.get("CHEAP_OCR_TRT_LAYOUT_CACHE", "/root/.cache/vllm/trt_layout")

# OCR task prompts for GLM-OCR, keyed by layout task type.
PROMPTS = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
}


@dataclass(frozen=True, slots=True)
class OcrConfig:
    """User-facing configuration for one cheap-ocr run.

    GPU/runtime resource settings (GPU type, vLLM server flags, CPU cores) are
    read from ``CHEAP_OCR_*`` environment variables in this module rather than
    from this object, because launchers evaluate them at import time. This config
    carries the orchestration and generation knobs that the running container
    reads at call time.

    Defaults are tuned for throughput on a single A100-40GB (see the project
    README): 100 DPI rendering and OCR request concurrency matched to vLLM's
    ``max_num_seqs``. Raise ``pdf_dpi`` if your documents need higher OCR
    accuracy than 100 DPI provides.
    """

    # Input/output behavior.
    overwrite: bool = False
    output_markdown: bool = True
    output_json: bool = True

    # PDF rendering. PDFium is the permissive default; PyMuPDF is optional/AGPL.
    pdf_renderer: PdfRenderer = "pdfium"
    pdf_dpi: int = 100
    max_pages: int | None = None

    # Generation behavior.
    max_tokens_text: int = 2048
    max_tokens_formula: int = 2048
    max_tokens_table: int = 4096
    temperature: float = 0.0
    top_p: float = 0.00001

    # Concurrency. ``max_inflight_pdfs`` bounds how many documents are rendered,
    # laid out, and cropped at once. ``ocr_request_concurrency`` bounds how many
    # OCR requests are in flight against the local vLLM server at once; this is
    # what keeps the engine's continuous batcher fed. Keep it near
    # ``CHEAP_OCR_MAX_NUM_SEQS``.
    max_inflight_pdfs: int = 16
    ocr_request_concurrency: int = 512

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> Self:
        """Create config from a serializable mapping."""
        valid = set(cls.__dataclass_fields__)
        clean = {key: item for key, item in dict(value).items() if key in valid and item is not None}
        return cls(**clean)

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable public config mapping."""
        return {
            "overwrite": self.overwrite,
            "output_markdown": self.output_markdown,
            "output_json": self.output_json,
            "pdf_renderer": self.pdf_renderer,
            "pdf_dpi": self.pdf_dpi,
            "max_pages": self.max_pages,
            "max_tokens_text": self.max_tokens_text,
            "max_tokens_formula": self.max_tokens_formula,
            "max_tokens_table": self.max_tokens_table,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_inflight_pdfs": self.max_inflight_pdfs,
            "ocr_request_concurrency": self.ocr_request_concurrency,
        }

    def with_overwrite(self, overwrite: bool) -> Self:
        """Return a copy with a different overwrite setting."""
        return replace(self, overwrite=overwrite)

    def to_workflow_settings(self) -> WorkflowSettings:
        """Return internal document-workflow settings for this run.

        Layout runs on the same GPU as vLLM, so ``layout_device`` is CUDA.
        """
        return WorkflowSettings(
            pdf_renderer=self.pdf_renderer,
            pdf_dpi=self.pdf_dpi,
            pdf_max_pages=self.max_pages,
            layout_device="cuda",
            max_tokens_text=self.max_tokens_text,
            max_tokens_formula=self.max_tokens_formula,
            max_tokens_table=self.max_tokens_table,
            temperature=self.temperature,
            top_p=self.top_p,
        )

    def generation(self) -> dict[str, Any]:
        """Return generation settings for the OCR client."""
        return {
            "max_tokens_text": self.max_tokens_text,
            "max_tokens_formula": self.max_tokens_formula,
            "max_tokens_table": self.max_tokens_table,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }


# Backwards/clarity alias: the orchestrator and engine refer to the run config by
# the single-GPU name used while this code lived in the monorepo.
SingleGpuConfig = OcrConfig
