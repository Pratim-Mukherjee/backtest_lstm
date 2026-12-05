"""Build a GitHub Pages bundle without local account UI or API code."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "static"
DEFAULT_OUTPUT = ROOT / "pages-build"
ASSETS = ("index.html", "app.js", "core.js", "model.json", "theme.css")
EXCLUDED = re.compile(
    r"<!-- PAGES_EXCLUDE_START -->.*?<!-- PAGES_EXCLUDE_END -->\s*",
    re.DOTALL,
)
CSS_EXCLUDED = re.compile(
    r"/\* PAGES_EXCLUDE_START \*/.*?/\* PAGES_EXCLUDE_END \*/\s*",
    re.DOTALL,
)
FORBIDDEN = re.compile(
    r"(?i)(sign in|profile|/api/auth|FRACTALEDGE_API_BASE|local-auth|config\.js|auth-wrap)"
)


def build(output: Path) -> None:
    html = (SOURCE / "index.html").read_text(encoding="utf-8")
    html_matches = list(EXCLUDED.finditer(html))
    if not html_matches:
        raise RuntimeError("No Pages-exclusion blocks found in static/index.html.")
    html = EXCLUDED.sub("", html)
    html = re.sub(r'<script src="\./config\.js"></script>\s*', "", html)
    if FORBIDDEN.search(html):
        raise RuntimeError("Local account UI or API references remain in the Pages HTML.")
    pages_assets = {}
    for asset in ("app.js", "core.js", "theme.css"):
        source = (SOURCE / asset).read_text(encoding="utf-8")
        if asset == "theme.css":
            if not CSS_EXCLUDED.search(source):
                raise RuntimeError("No Pages-exclusion blocks found in static/theme.css.")
            source = CSS_EXCLUDED.sub("", source)
        if FORBIDDEN.search(source):
            raise RuntimeError(f"Local account code remains in Pages asset {asset}.")
        pages_assets[asset] = source
    if re.search(r'(?:src|href)="/', html):
        raise RuntimeError("Pages assets must use relative paths.")

    output.mkdir(parents=True, exist_ok=True)
    existing = {path.name for path in output.iterdir()}
    unexpected = existing.difference(ASSETS)
    if unexpected:
        raise RuntimeError(f"Unexpected files already exist in output: {sorted(unexpected)}")
    (output / "index.html").write_text(html, encoding="utf-8")
    for asset in ("app.js", "core.js", "model.json"):
        shutil.copyfile(SOURCE / asset, output / asset)
    (output / "theme.css").write_text(pages_assets["theme.css"], encoding="utf-8")
    print(f"Built Pages site in {output} ({len(ASSETS)} files).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.output.resolve())


if __name__ == "__main__":
    main()
