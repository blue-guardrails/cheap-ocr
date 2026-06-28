.PHONY: install check format lint typecheck build-image

install:  ## Install the package with dev tooling (CPU; add [gpu,trt] on a GPU box).
	uv sync

format:  ## Auto-format the code.
	uv run ruff format src

lint:  ## Lint with autofix.
	uv run ruff check --fix src

typecheck:  ## Strict type checking.
	uv run pyright

check: format lint typecheck  ## Run formatting, lint (with fix), then typecheck.

build-image:  ## Build the GPU Docker image.
	docker build -t cheap-ocr .
