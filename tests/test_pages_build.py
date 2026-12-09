from datetime import datetime, timedelta, timezone
import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts import build_pages
from scripts.build_pages import snapshot_market_data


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
        "publication-config.json",
    }
    bundle = "\n".join(path.read_text(encoding="utf-8") for path in output.iterdir())
    assert not re.search(
        r"(?i)(sign in|profile|/api/auth|FRACTALEDGE_API_BASE|local-auth|config\.js(?:\W|$))",
        bundle,
    )
    html = (output / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'(?:src|href)="/', html)


def test_static_snapshot_contains_only_lagged_csv_rows(tmp_path):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("Date", "Open", "High", "Low", "Close", "Volume"))
    current = start
    while current <= end:
        if current.weekday() < 5:
            price = 100 + (current - start).days / 100
            writer.writerow((current.date().isoformat(), price, price + 1, price - 1, price, 1000))
        current += timedelta(days=1)
    payload = buffer.getvalue().encode("utf-8")
    requests = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return payload

    def opener(request, timeout):
        requests.append(request)
        assert timeout == 30
        assert request.get_header("User-agent").startswith("NIFTYMarketStudyStaticBuilder/")
        return Response()

    output = tmp_path / "pages"
    snapshot_market_data(
        output,
        opener=opener,
        now=datetime(2026, 12, 9, tzinfo=timezone.utc),
    )

    metadata = json.loads((output / "market-data" / "metadata.json").read_text(encoding="utf-8"))
    assert len(requests) == len(metadata["symbols"])
    assert metadata["minimum_price_lag_days"] == 93
    assert metadata["cutoff_date"] == "2026-09-07"
    assert metadata["built_at_utc"] == "2026-12-09T00:00:00+00:00"
    for symbol, entry in metadata["symbols"].items():
        csv_path = output / "market-data" / entry["file"]
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        assert rows[-1]["Date"] <= metadata["cutoff_date"]
        assert entry["latest_included_observation"] == rows[-1]["Date"]


def test_pages_build_includes_market_snapshots_when_requested(tmp_path, monkeypatch):
    output = tmp_path / "pages"

    def fake_snapshot(destination):
        data_dir = destination / "market-data"
        data_dir.mkdir()
        (data_dir / "metadata.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(build_pages, "snapshot_market_data", fake_snapshot)
    build_pages.build(output, snapshot_data=True)

    assert (output / "market-data" / "metadata.json").is_file()
    assert (output / "publication-config.json").is_file()
