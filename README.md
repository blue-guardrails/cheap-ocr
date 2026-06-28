# cheap-ocr

Cheap, fast PDF OCR on **a single GPU**. It co-locates a layout detector
(PP-DocLayoutV3) and an OCR recognizer (GLM-OCR, served by an in-process vLLM
OpenAI server with continuous batching) on one GPU, and runs an async
orchestrator that keeps the GPU saturated — render → layout → crop → OCR →
format, many documents at once.

On one A100-40GB this reaches **~7–8 pages/s** (≈100+ OCR regions/s), matching a
prior four-GPU setup on a single card.

The engine is **provider-independent**: it runs on any GPU box. Thin launchers
give you a managed "call it and it runs" experience on **Modal** and **RunPod**,
or you can just SSH into a GPU instance and run the CLI.

---

## Install

```bash
# On a GPU box (CUDA 12.x). Installs torch/vLLM via the gpu extra.
uv pip install -c constraints.txt "cheap-ocr[gpu,trt] @ ."

# Add cloud storage backends as needed:
uv pip install "cheap-ocr[s3]"     # or [gcs], [azure]
```

Or skip local installs entirely and use the Docker image (below) — it carries the
exact pinned CUDA + vLLM + TensorRT stack, so you never fight wheels.

Model weights download from Hugging Face on first run; mount a cache to reuse
them (`-v ~/.cache/huggingface:/root/.cache/huggingface`).

## Run it three ways

### 1. Bare metal / SSH (the portable path)

```bash
cheap-ocr --source ./input --target ./output
cheap-ocr --source s3://bucket/in --target s3://bucket/out --limit 100
```

Or via Docker on any GPU host:

```bash
docker build -t cheap-ocr .
docker run --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v "$PWD/input:/data/in" -v "$PWD/output:/data/out" \
  cheap-ocr --source /data/in --target /data/out
```

### 2. Modal (managed, `cheap-ocr[modal]`)

```bash
# Local PDFs in, results written locally (bytes shipped to the GPU container):
modal run -m cheap_ocr.launchers.modal_app::run --source ./input --target ./output

# Everything inside the container, against cloud storage:
modal run -m cheap_ocr.launchers.modal_app::run_cloud \
  --source s3://bucket/in --target s3://bucket/out --detach
```

### 3. RunPod serverless (managed, `cheap-ocr[runpod]`)

Build the Docker image, push it to a registry, and create a serverless endpoint
with the start command:

```bash
python -m cheap_ocr.launchers.runpod_handler
```

Then submit jobs:

```json
{ "input": { "source": "s3://bucket/in", "target": "s3://bucket/out", "limit": 100 } }
```

The engine (layout model + vLLM server) is loaded once at cold start and reused
across every job the worker handles.

## Outputs

For each `foo.pdf` under the source, cheap-ocr writes alongside the relative stem
in the target:

- `foo.md` — GLM-OCR-formatted Markdown
- `foo.json` — per-page region JSON
- `foo.stats.json` — per-document timings, token usage, region counts

A run-level `_run_summary.json` (documents, pages/s, tokens) is written too.

## Configuration

**Orchestration / generation** knobs are CLI flags (bare metal) or
`modal run` / job-payload fields (managed):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--pdf-dpi` | `100` | Render DPI. 100 is throughput-tuned; raise for accuracy. |
| `--max-inflight-pdfs` | `16` | Documents rendered/laid out/cropped at once. |
| `--ocr-request-concurrency` | `512` | In-flight OCR requests to the local vLLM server. Keep ≈ `max_num_seqs`. |
| `--max-pages` | all | Cap pages per PDF. |
| `--limit` | all | Cap number of PDFs. |
| `--force` | off | Re-OCR even if `*.stats.json` already exists. |

**GPU / vLLM resources** are read from environment variables at startup (set them
before launching):

| Env var | Default | Meaning |
| --- | --- | --- |
| `CHEAP_OCR_GPU` | `A100-40GB` | GPU type (Modal launcher only). |
| `CHEAP_OCR_GPU_MEMORY_UTILIZATION` | `0.60` | vLLM's share of the GPU; the rest is headroom for the co-located layout model. |
| `CHEAP_OCR_MAX_NUM_SEQS` | `1024` | vLLM max concurrent sequences (OOM-safe to raise; uses the reserved KV pool). |
| `CHEAP_OCR_MAX_NUM_BATCHED_TOKENS` | `16384` | vLLM batched-token budget. |
| `CHEAP_OCR_ASYNC_SCHEDULING` | `1` | Remove inter-step GPU idle gaps. |
| `CHEAP_OCR_LAYOUT_BACKEND` | `onnx` | `onnx` (ONNX Runtime + TensorRT FP16) or `transformers` (PyTorch). |
| `CHEAP_OCR_LAYOUT_BATCH_SIZE` | `4` | Layout batch; keeps its GPU memory predictable. |
| `CHEAP_OCR_MODEL` | `zai-org/GLM-OCR` | OCR model served by vLLM. |

## Tuning notes (A100-40GB, GLM-OCR + PP-DocLayoutV3)

The OCR workload is **prefill-bound** (vision-encoding each crop), and the
co-located layout model shares the GPU.

- **Concurrency is the dominant lever.** Keep `--ocr-request-concurrency` ≈
  `CHEAP_OCR_MAX_NUM_SEQS`; if the engine runs far fewer requests than the cap
  while KV cache sits low, you are client-capped, not GPU-saturated. Raising both
  from 256 → 512 took throughput from ~4.9 → ~6.4 pages/s.
- **DPI matters a lot.** 100 vs 200 DPI roughly quarters the pixels per crop and
  cuts prefill cost. Use the lowest DPI your accuracy tolerates.
- **Raising `MAX_NUM_SEQS` is OOM-safe** — it only uses vLLM's already-reserved
  KV pool, not the layout model's memory.
- The remaining bottleneck at high concurrency is **feeding** (serialized layout
  on one GPU thread + per-doc crop/encode), not GPU compute or rendering.
- If layout hits `CUDA out of memory`, lower `CHEAP_OCR_GPU_MEMORY_UTILIZATION`
  or `CHEAP_OCR_LAYOUT_BATCH_SIZE`.

> **Note:** PDFium is not thread-safe; rendering and layout are each serialized on
> a single worker thread by design. Do not parallelize them across threads.

## Architecture

```
cheap_ocr/
  config.py        provider-agnostic constants + OcrConfig (no SDK imports)
  engine.py        OcrEngine: load layout → start vLLM → run orchestrator
  pipeline.py      run_documents(): one-shot start → process → stop
  cli.py           bare-metal CLI (cheap-ocr)
  orchestrator.py  async render/layout/crop/OCR/format/persist
  layout_engine.py / trt_layout.py / layout_zai.py   layout detection
  render_engine.py / pdf.py / image_ops.py           rendering + crops
  ocr_client.py / vllm_server.py                     vLLM server + client
  formatter.py / stats.py / types.py / settings.py   formatting + models
  storage/         local + fsspec (s3/gcs/azure) backends
  launchers/       modal_app.py · modal_workers.py · runpod_handler.py
```

The launchers are thin: all OCR work lives in `OcrEngine`, so every path runs the
same validated code.

## License

Apache-2.0. PyMuPDF is an optional, AGPL-licensed renderer (`cheap-ocr[pymupdf]`,
`--pdf-renderer pymupdf`); the default PDFium renderer is permissively licensed.
