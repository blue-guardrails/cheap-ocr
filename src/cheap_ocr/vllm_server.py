# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Manage the in-container vLLM OpenAI-compatible server for GLM-OCR.

The server provides continuous (dynamic) batching: the orchestrator streams many
small OCR requests concurrently and vLLM keeps the GPU saturated by scheduling
them together. The PyTorch layout model must be loaded before this server starts
so vLLM measures the remaining free GPU memory correctly.
"""

import shlex
import subprocess
import time
import urllib.error
import urllib.request

from .config import (
    MODEL_NAME,
    MODEL_REVISION,
    SERVED_MODEL_NAME,
    VLLM_API_SERVER_COUNT,
    VLLM_ASYNC_SCHEDULING,
    VLLM_ENABLE_PREFIX_CACHING,
    VLLM_ENFORCE_EAGER,
    VLLM_EXTRA_ARGS,
    VLLM_GPU_MEMORY_UTILIZATION,
    VLLM_MAX_MODEL_LEN,
    VLLM_MAX_NUM_BATCHED_TOKENS,
    VLLM_MAX_NUM_SEQS,
    VLLM_PORT,
    VLLM_SPECULATIVE_CONFIG,
)


def base_url(port: int = VLLM_PORT) -> str:
    """Return the OpenAI-compatible base URL for the local vLLM server."""
    return f"http://127.0.0.1:{port}/v1"


def build_serve_command(port: int = VLLM_PORT) -> list[str]:
    """Build the ``vllm serve`` command for the OCR model."""
    command = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--served-model-name",
        SERVED_MODEL_NAME,
        MODEL_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--gpu-memory-utilization",
        str(VLLM_GPU_MEMORY_UTILIZATION),
        "--max-model-len",
        str(VLLM_MAX_MODEL_LEN),
        "--max-num-seqs",
        str(VLLM_MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(VLLM_MAX_NUM_BATCHED_TOKENS),
        "--limit-mm-per-prompt",
        '{"image": 1}',
        "--mm-processor-cache-gb",
        "0",
        "--api-server-count",
        str(VLLM_API_SERVER_COUNT),
        "--uvicorn-log-level",
        "warning",
    ]
    if MODEL_REVISION:
        command += ["--revision", MODEL_REVISION]
    command += ["--enforce-eager" if VLLM_ENFORCE_EAGER else "--no-enforce-eager"]
    command += ["--enable-prefix-caching" if VLLM_ENABLE_PREFIX_CACHING else "--no-enable-prefix-caching"]
    if VLLM_ASYNC_SCHEDULING:
        command.append("--async-scheduling")
    if VLLM_SPECULATIVE_CONFIG:
        command += ["--speculative-config", VLLM_SPECULATIVE_CONFIG]
    if VLLM_EXTRA_ARGS:
        command += shlex.split(VLLM_EXTRA_ARGS)
    return command


def start_vllm_server(port: int = VLLM_PORT) -> subprocess.Popen[bytes]:
    """Launch the vLLM server as a subprocess and return the process handle."""
    command = build_serve_command(port)
    print(f"starting_vllm_server command={' '.join(command)}", flush=True)
    return subprocess.Popen(command)


def wait_for_health(process: subprocess.Popen[bytes], *, port: int = VLLM_PORT, timeout: float) -> None:
    """Block until the vLLM server reports healthy or the timeout elapses.

    Raises:
        RuntimeError: If the server exits early or fails to become healthy.
    """
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(f"vLLM server exited during startup with code {exit_code}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if 200 <= response.status < 300:
                    print(f"vllm_server_healthy port={port}", flush=True)
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise RuntimeError(f"vLLM server did not become healthy within {timeout:.0f}s")


def stop_vllm_server(process: subprocess.Popen[bytes] | None) -> None:
    """Terminate the vLLM server subprocess if it is running."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
