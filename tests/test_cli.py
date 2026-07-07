"""CLI smoke tests: --help must work without the GPU stack installed."""

from typer.testing import CliRunner

from cheap_ocr.cli import app

runner = CliRunner()


def test_help_works_without_gpu_stack():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "--source" in result.output
    assert "--target" in result.output


def test_modal_help():
    result = runner.invoke(app, ["modal", "--help"])
    assert result.exit_code == 0
    assert "--detach" in result.output
