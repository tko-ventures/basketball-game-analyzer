from pathlib import Path

from typer.testing import CliRunner

from bga.cli import app


def test_backends_lists_registered_layers() -> None:
    res = CliRunner().invoke(app, ["backends"])
    assert res.exit_code == 0
    assert "shots:" in res.output
    assert "ball:" in res.output


def test_labeler_shared_assets_exist() -> None:
    static = Path("tools/labeler/static")
    assert (static / "common.css").is_file()
    assert (static / "common.js").is_file()
