# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Provider-agnostic single-GPU OCR engine.

One process holds both models on one GPU: PP-DocLayoutV3 layout detection
(PyTorch/ONNX) and GLM-OCR recognition served by an in-process vLLM
OpenAI-compatible server. The layout model is loaded first so vLLM measures the
remaining free GPU memory correctly. An async orchestrator processes many
documents concurrently, streaming OCR requests to the local server so vLLM's
continuous batcher keeps the GPU saturated.

This class has no provider SDK dependency. Launchers (bare-metal CLI, Modal,
RunPod) all wrap the same lifecycle: :meth:`start`, then :meth:`process_cloud`
or :meth:`process_pdfs`, then :meth:`stop`.
"""

import asyncio
import faulthandler
import subprocess
from typing import Any

import aiohttp

from .config import LAYOUT_BATCH_SIZE, SERVED_MODEL_NAME, VLLM_HEALTH_TIMEOUT, OcrConfig
from .layout_engine import LayoutEngine
from .ocr_client import VllmOcrClient
from .orchestrator import ProcessedDoc, SingleGpuOrchestrator
from .render_engine import RenderEngine
from .settings import WorkflowSettings
from .stats import sanitize_layout_json
from .storage import resolve_storage
from .storage.base import Storage
from .storage.local import LocalStorage
from .types import DocumentInput
from .vllm_server import base_url, start_vllm_server, stop_vllm_server, wait_for_health

# Dump native + Python tracebacks for all threads on a fatal signal (e.g. a
# SIGSEGV from a CUDA fault), which otherwise leaves no Python traceback.
faulthandler.enable(all_threads=True)


class OcrEngine:
    """One GPU process running both the layout and OCR models."""

    def __init__(self) -> None:
        """Create an unstarted engine. Call :meth:`start` before processing."""
        self.render_engine: RenderEngine | None = None
        self.layout_engine: LayoutEngine | None = None
        self.vllm_process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        """Load the layout model, then start and warm the vLLM OCR server."""
        self.render_engine = RenderEngine()
        layout_settings = WorkflowSettings(layout_device="cuda", layout_batch_size=LAYOUT_BATCH_SIZE)
        print("loading_layout_detector", flush=True)
        self.layout_engine = LayoutEngine(layout_settings)
        self.layout_engine.warmup()
        print(f"layout_ready backend={self.layout_engine.backend}", flush=True)

        print("starting_vllm_ocr_server", flush=True)
        self.vllm_process = start_vllm_server()
        wait_for_health(self.vllm_process, timeout=VLLM_HEALTH_TIMEOUT)
        print("gpu_worker_ready", flush=True)

    async def process_pdfs(
        self,
        items: list[tuple[str, bytes]],
        config: dict[str, Any],
        source: str,
        target: str,
    ) -> dict[str, Any]:
        """Process in-memory PDFs and return results for the caller to persist."""
        cfg = OcrConfig.from_mapping(config)
        documents, payloads = _documents_from_items(items)
        total_bytes = sum(len(data) for data in payloads.values())
        print(f"process_pdfs_start documents={len(documents)} total_mb={total_bytes / 1024 / 1024:.1f}", flush=True)
        local_storage = LocalStorage()
        collected: list[ProcessedDoc] = []

        async def sink(processed: ProcessedDoc) -> None:
            collected.append(processed)

        async with self._session(cfg) as session:
            orchestrator = self._orchestrator(
                cfg,
                session,
                source=source,
                target=target,
                source_storage=local_storage,
                target_storage=local_storage,
                pdf_payloads=payloads,
            )
            summary = await orchestrator.run(documents, sink=sink, skip_existing=False)

        return {"summary": summary, "documents": [_document_payload(item) for item in collected]}

    async def process_cloud(
        self,
        source: str,
        target: str,
        config: dict[str, Any],
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Process PDFs from a source location and write outputs back to a target.

        ``source`` and ``target`` are local paths or cloud URIs (``s3://``,
        ``gs://``, ``az://``); the matching storage backend is resolved for each.
        """
        cfg = OcrConfig.from_mapping(config)
        source_storage = resolve_storage(source)
        target_storage = resolve_storage(target)
        documents = source_storage.list_pdfs(source)
        if limit is not None:
            documents = documents[: max(0, int(limit))]

        async def sink(processed: ProcessedDoc) -> None:
            await asyncio.to_thread(_write_outputs, target_storage, processed, cfg)

        async with self._session(cfg) as session:
            orchestrator = self._orchestrator(
                cfg,
                session,
                source=source,
                target=target,
                source_storage=source_storage,
                target_storage=target_storage,
            )
            summary = await orchestrator.run(documents, sink=sink, skip_existing=True)

        await asyncio.to_thread(target_storage.write_json, target_storage.join(target, "_run_summary.json"), summary)
        return summary

    def stop(self) -> None:
        """Tear down the vLLM server and layout worker thread."""
        stop_vllm_server(self.vllm_process)
        if self.layout_engine is not None:
            self.layout_engine.close()
        if self.render_engine is not None:
            self.render_engine.close()

    def _session(self, cfg: OcrConfig) -> aiohttp.ClientSession:
        connector = aiohttp.TCPConnector(limit=cfg.ocr_request_concurrency + 16, ttl_dns_cache=300)
        return aiohttp.ClientSession(connector=connector)

    def _orchestrator(
        self,
        cfg: OcrConfig,
        session: aiohttp.ClientSession,
        *,
        source: str,
        target: str,
        source_storage: Storage,
        target_storage: Storage,
        pdf_payloads: dict[str, bytes] | None = None,
    ) -> SingleGpuOrchestrator:
        if self.render_engine is None or self.layout_engine is None:
            raise RuntimeError("OcrEngine.start() must be called before processing documents")
        ocr_client = VllmOcrClient(
            session=session,
            base_url=base_url(),
            model=SERVED_MODEL_NAME,
            generation=cfg.generation(),
            concurrency=cfg.ocr_request_concurrency,
        )
        return SingleGpuOrchestrator(
            source=source,
            target=target,
            source_storage=source_storage,
            target_storage=target_storage,
            config=cfg,
            render_engine=self.render_engine,
            layout_engine=self.layout_engine,
            ocr_client=ocr_client,
            pdf_payloads=pdf_payloads,
        )


def _documents_from_items(items: list[tuple[str, bytes]]) -> tuple[list[DocumentInput], dict[str, bytes]]:
    documents: list[DocumentInput] = []
    payloads: dict[str, bytes] = {}
    for relative_path, data in items:
        document = DocumentInput(uri=relative_path, relative_path=relative_path, input_id=relative_path, metadata={})
        documents.append(document)
        payloads[relative_path] = data
    return documents, payloads


def _document_payload(processed: ProcessedDoc) -> dict[str, Any]:
    result = processed.result or {}
    return {
        "relative_path": processed.document.relative_path,
        "output_stem": processed.document.output_stem,
        "markdown": result.get("markdown_result", ""),
        "json": sanitize_layout_json(result.get("json_result", [])),
        "stats": processed.stats,
    }


def _write_outputs(target_storage: Storage, processed: ProcessedDoc, config: OcrConfig) -> None:
    paths = processed.output_paths
    result = processed.result
    if result is not None:
        if paths.markdown is not None and config.output_markdown:
            markdown = result.get("markdown_result")
            target_storage.write_text(paths.markdown, markdown if isinstance(markdown, str) else "")
        if paths.json is not None and config.output_json:
            target_storage.write_json(paths.json, sanitize_layout_json(result.get("json_result")))
    target_storage.write_json(paths.stats, processed.stats)
