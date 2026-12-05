import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_pages_build_excludes_account_features_and_uses_relative_assets(tmp_path):
    output = tmp_path / "pages"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_pages.py"),
            "--output",
            str(output),
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert {path.name for path in output.iterdir()} == {
        "index.html",
        "app.js",
        "core.js",
        "model.json",
        "theme.css",
    }
    bundle = "\n".join(path.read_text(encoding="utf-8") for path in output.iterdir())
    assert not re.search(
        r"(?i)(sign in|profile|/api/auth|FRACTALEDGE_API_BASE|local-auth|config\.js)",
        bundle,
    )
    html = (output / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'(?:src|href)="/', html)
