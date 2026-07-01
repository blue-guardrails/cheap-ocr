# cheap-ocr

Cheap, fast PDF OCR on **a single GPU**. It co-locates a layout detector
(PP-DocLayoutV3) and an OCR recognizer (GLM-OCR, served by an in-process vLLM
OpenAI server with continuous batching) on one GPU, and runs an async
orchestrator that keeps the GPU saturated — render → layout → crop → OCR →
format, many documents at once.

On one A100-40GB this reaches **~7–8 pages/s** (≈100+ OCR regions/s), matching a
prior four-GPU setup on a single card.

The engine is **provider-independent**: it runs on any GPU box. A thin launcher
gives you a managed "call it and it runs" experience on **Modal**, or you can
just SSH into a GPU instance and run the CLI.

---

## Install

The code lives in a public GitHub repo. Clone it wherever you'll run from — the
GPU box for a bare-metal run, or your laptop for the Modal path:

```bash
git clone https://github.com/<your-org>/cheap-ocr.git
cd cheap-ocr
```

On a GPU box you then pick one of two install paths — a Docker image
(recommended) or a native `uv` install — both covered under
[Run on a bare-metal GPU (SSH)](#1-run-on-a-bare-metal-gpu-ssh) below. For the
Modal path you only need `uv pip install "cheap-ocr[modal]"` locally.

Model weights (GLM-OCR + PP-DocLayoutV3) download from Hugging Face on first run
and cache under `~/.cache/huggingface`; keep or mount that directory to reuse
them across runs. If a weight is access-gated, export `HF_TOKEN` first.

## Run it two ways

### 1. Run on a bare-metal GPU (SSH)

The whole pipeline runs in **one process on the box's GPU** — no provider SDK and
no network service to stand up. SSH in and run the `cheap-ocr` CLI; source and
target may be local paths or cloud URIs (`s3://`, `gs://`, `az://`).

**Host prerequisites**

- A Linux box with one NVIDIA GPU (A100-40GB-class recommended; ~40 GB VRAM hosts
  both models comfortably) and a recent driver (CUDA 12.x capable). Confirm
  `nvidia-smi` works over your SSH session.
- For the Docker path: Docker + the [NVIDIA Container Toolkit] so `--gpus all`
  works.
- For the native path: Python 3.12 and `uv`, plus the OpenCV system libs
  (`apt-get install -y libgl1 libglib2.0-0`).

**Option A — Docker (recommended).** Carries the exact pinned CUDA + vLLM +
TensorRT stack and wires up the TensorRT shared libs, so there are no wheels to
fight:

```bash
docker build -t cheap-ocr .          # or `docker pull` a published image

# Local in/out: mount the folders and reuse the cached weights.
docker run --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v "$PWD/input:/data/in" -v "$PWD/output:/data/out" \
  cheap-ocr --source /data/in --target /data/out

# Cloud in/out: no mounts — pass URIs plus credentials as env (-e).
docker run --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
  cheap-ocr --source s3://bucket/in --target s3://bucket/out --limit 100
```

**Option B — native install.** Install the GPU + storage extras into a venv,
pinned via `constraints.txt`:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -c constraints.txt ".[gpu,trt,s3]"   # add/swap [gcs] [azure] as needed

cheap-ocr --source ./input --target ./output
cheap-ocr --source s3://bucket/in --target s3://bucket/out --limit 100
```

The TensorRT layout backend (`[trt]`) needs the CUDA + TensorRT shared libs that
ship inside the pip wheels. cheap-ocr preloads them from site-packages at startup,
so a plain `pip install` works with no `LD_LIBRARY_PATH` or `ldconfig` setup. If
TensorRT can't initialize, layout logs a warning and falls back to the slower
PyTorch detector — the run still completes. To skip TensorRT entirely, install
just `.[gpu]` and set `CHEAP_OCR_LAYOUT_BACKEND=transformers`.

**Keep the run alive across the SSH session.** A large batch outlives a login
shell, so run it under `tmux` (or `nohup`) — a dropped connection then won't kill
it:

```bash
tmux new -s ocr
cheap-ocr --source s3://bucket/in --target s3://bucket/out
# Ctrl-b then d to detach; `tmux attach -t ocr` to reattach and watch logs.
```

The engine serves OCR on `127.0.0.1:8000` internally (loopback only), so nothing
is exposed and no inbound port has to be opened on the box. The run is resumable:
outputs are written per document and completed PDFs are skipped on a re-run (pass
`--force` to redo them). Tuning knobs (DPI, concurrency, vLLM memory) are in
[Configuration](#configuration) below.

[NVIDIA Container Toolkit]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

### 2. Modal (managed, `cheap-ocr[modal]`)

Both paths are reachable through the `cheap-ocr modal` subcommand (which shells
out to `modal run`) or via `modal run` directly:

```bash
# Primary path: local orchestration, Modal only for GPU layout + OCR.
# Source/target may be local or cloud; outputs are written per document, so
# retries skip completed PDFs.
cheap-ocr modal --source ./input --target ./output
modal run -m cheap_ocr.integrations.modal.app::run --source ./input --target ./output

# Detached path: a non-preemptible Modal supervisor pulls batches from cloud
# storage and the call returns immediately (cloud source and target only).
# This is resumable/idempotent: succeeded outputs are skipped on retry.
cheap-ocr modal --source s3://bucket/in --target s3://bucket/out --detach
modal run --detach -m cheap_ocr.integrations.modal.app::run \
  --source s3://bucket/in --target s3://bucket/out --detach
```

## Outputs

For each `foo.pdf` under the source, cheap-ocr writes one directory named after
the relative stem in the target:

- `foo/content.md` — GLM-OCR-formatted Markdown
- `foo/layout.json` — per-page region JSON
- `foo/stats.json` — per-document timings, token usage, region counts and completion marker

A run-level `_run_summary.json` is written too. In batched runs, each batch item
includes phase timing views: summed document effort, effort percentages, and
wall-clock attribution percentages for read/render/layout/crop/OCR/format/write.

## Configuration

**Orchestration / generation** knobs are CLI flags (bare metal) or
`modal run` / job-payload fields (managed):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--pdf-dpi` | `100` | Render DPI. 100 is throughput-tuned; raise for accuracy. |
| `--max-inflight-pdfs` | `16` | Documents rendered/laid out/cropped at once. |
| `--ocr-request-concurrency` | `512` (CLI) / `1024` (managed) | In-flight OCR requests to the local vLLM server. Keep ≈ `max_num_seqs`. |
| `--limit` | all | Cap number of incomplete PDFs to process (completed PDFs are skipped before the cap). |
| `--force` | off | Re-OCR even if succeeded outputs already exist. |

**GPU / vLLM resources** are read from environment variables at startup (set them
before launching):

| Env var | Default | Meaning |
| --- | --- | --- |
| `CHEAP_OCR_GPU` | `A100-40GB` | GPU type (Modal launcher only). |
| `CHEAP_OCR_GPU_MEMORY_UTILIZATION` | `0.60` | vLLM's share of the GPU; the rest is headroom for the co-located layout model. |
| `CHEAP_OCR_MAX_NUM_SEQS` | `1024` | vLLM max concurrent sequences (OOM-safe to raise; uses the reserved KV pool). |
| `CHEAP_OCR_MAX_NUM_BATCHED_TOKENS` | `16384` | vLLM batched-token budget. |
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
  __init__.py           public API: OcrConfig and lazy OcrEngine
  cli/                  Typer CLI (`cheap-ocr`)
  config/               OcrConfig, workflow settings, CHEAP_OCR_* env constants
  core/                 serializable models and service protocols
  runtime/              OcrEngine lifecycle/wiring for a local GPU process
  workflow/             provider-neutral async workflow + shared batch supervisor
  documents/            PDF rendering and image crops
  layout/               layout service plus ONNX/TensorRT and Transformers backends
  ocr/                  vLLM server management, OCR client, GLM-OCR prompts
  output/               formatting, stats, idempotency and output writing
  storage/              local + fsspec (s3/gcs/azure) backends
  integrations/modal/   Modal app, runtime image, GPU + storage workers
  observability/        logging setup
```

The core workflow is provider-neutral. Bare metal and the full-remote Modal path
use `OcrEngine`; the primary Modal path reuses the same orchestrator with
Modal-backed layout/OCR services so local code can persist each completed
document immediately.

## License

Apache-2.0. PyMuPDF is an optional, AGPL-licensed renderer (`cheap-ocr[pymupdf]`,
`--pdf-renderer pymupdf`); the default PDFium renderer is permissively licensed.
