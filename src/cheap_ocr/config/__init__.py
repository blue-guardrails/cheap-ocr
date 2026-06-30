"""Configuration objects and environment-derived runtime constants."""

from cheap_ocr.config.env import (
    APP_NAME,
    LAYOUT_BACKEND,
    LAYOUT_BATCH_SIZE,
    MODEL_NAME,
    MODEL_REVISION,
    SERVED_MODEL_NAME,
    TRT_LAYOUT_CACHE,
    VLLM_API_SERVER_COUNT,
    VLLM_ENFORCE_EAGER,
    VLLM_EXTRA_ARGS,
    VLLM_GPU_MEMORY_UTILIZATION,
    VLLM_HEALTH_TIMEOUT,
    VLLM_MAX_MODEL_LEN,
    VLLM_MAX_NUM_BATCHED_TOKENS,
    VLLM_MAX_NUM_SEQS,
    VLLM_PORT,
    VLLM_SPECULATIVE_CONFIG,
)
from cheap_ocr.config.run import OcrConfig
from cheap_ocr.config.workflow import CROP_ENCODE_WORKERS, LAYOUT_MODEL, PdfRenderer, WorkflowSettings

__all__ = [
    "APP_NAME",
    "CROP_ENCODE_WORKERS",
    "LAYOUT_BACKEND",
    "LAYOUT_BATCH_SIZE",
    "LAYOUT_MODEL",
    "MODEL_NAME",
    "MODEL_REVISION",
    "OcrConfig",
    "PdfRenderer",
    "SERVED_MODEL_NAME",
    "TRT_LAYOUT_CACHE",
    "VLLM_API_SERVER_COUNT",
    "VLLM_ENFORCE_EAGER",
    "VLLM_EXTRA_ARGS",
    "VLLM_GPU_MEMORY_UTILIZATION",
    "VLLM_HEALTH_TIMEOUT",
    "VLLM_MAX_MODEL_LEN",
    "VLLM_MAX_NUM_BATCHED_TOKENS",
    "VLLM_MAX_NUM_SEQS",
    "VLLM_PORT",
    "VLLM_SPECULATIVE_CONFIG",
    "WorkflowSettings",
]
