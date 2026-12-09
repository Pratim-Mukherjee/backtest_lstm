"""Build a GitHub Pages bundle without local account UI or API code."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import io
import json
import math
import re
import shutil
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "static"
DEFAULT_OUTPUT = ROOT / "pages-build"
ASSETS = (
    "index.html",
    "app.js",
    "core.js",
    "model.json",
    "theme.css",
    "publication-config.json",
    "market-data",
)
DATA_BASE = "https://raw.githubusercontent.com/BennyThadikaran/eod2_data/main/daily/"
DATA_USER_AGENT = "NIFTYMarketStudyStaticBuilder/1.0 (public delayed-data snapshot)"
MINIMUM_PUBLIC_LAG_DAYS = 93
EXCLUDED = re.compile(
    r"<!-- PAGES_EXCLUDE_START -->.*?<!-- PAGES_EXCLUDE_END -->\s*",
    re.DOTALL,
)
CSS_EXCLUDED = re.compile(
    r"/\* PAGES_EXCLUDE_START \*/.*?/\* PAGES_EXCLUDE_END \*/\s*",
    re.DOTALL,
)
FORBIDDEN = re.compile(
    r"(?i)(sign in|profile|/api/auth|FRACTALEDGE_API_BASE|local-auth|config\.js(?:\W|$)|auth-wrap)"
)


def _publication_config() -> dict:
    config = json.loads((SOURCE / "publication-config.json").read_text(encoding="utf-8"))
    safeguards = config.get("public_release_safeguards", {})
    if safeguards.get("enabled") is not True:
        raise RuntimeError("Pages builds require public-release safeguards to be enabled.")
    lag_days = safeguards.get("minimum_price_lag_days")
    if (
        not isinstance(lag_days, int)
        or isinstance(lag_days, bool)
        or lag_days < MINIMUM_PUBLIC_LAG_DAYS
    ):
        raise RuntimeError("Pages builds require prices to be at least 93 days old.")
    if safeguards.get("show_per_stock_forecasts") is not False:
        raise RuntimeError("Pages builds must not enable per-stock forecasts.")
    return safeguards


def _request_csv(url: str, opener=urllib.request.urlopen) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": DATA_USER_AGENT,
            "Accept": "text/csv,application/octet-stream,*/*",
        },
    )
    for attempt in range(3):
        try:
            with opener(request, timeout=30) as response:
                status = response.status
                payload = response.read()
            if status != 200:
                raise RuntimeError(f"Data source returned HTTP {status} for {url}.")
            return payload
        except urllib.error.HTTPError as error:
            if error.code not in {408, 425, 429, 500, 502, 503, 504} or attempt == 2:
                raise
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not retrieve data source URL: {url}")


def _lagged_csv(payload: bytes, cutoff: str, symbol: str) -> tuple[bytes, dict]:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{symbol} CSV is not UTF-8.") from error
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError(f"{symbol} CSV has no header.")
    columns = {name.strip().casefold(): name for name in reader.fieldnames if name}
    required = ("date", "open", "high", "low", "close")
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"{symbol} CSV is missing columns: {missing}.")

    all_dates = []
    selected = []
    invalid_rows = 0
    for row in reader:
        day = (row.get(columns["date"]) or "").strip()[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            invalid_rows += 1
            continue
        all_dates.append(day)
        if day > cutoff:
            continue
        try:
            open_price, high, low, close = (
                float(row[columns[name]]) for name in ("open", "high", "low", "close")
            )
            volume = float(row[columns["volume"]]) if "volume" in columns else 0
        except (TypeError, ValueError):
            invalid_rows += 1
            continue
        if (
            min(open_price, high, low, close) <= 0
            or not all(math.isfinite(value) for value in (open_price, high, low, close, volume))
            or high < max(open_price, low, close)
            or low > min(open_price, high, close)
            or volume < 0
        ):
            invalid_rows += 1
            continue
        selected.append((day, open_price, high, low, close, volume))

    selected.sort(key=lambda row: row[0])
    if len(selected) < 300:
        raise ValueError(
            f"{symbol} has only {len(selected)} valid observations at least 93 days old."
        )
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("Date", "Open", "High", "Low", "Close", "Volume"))
    writer.writerows(selected)
    return output.getvalue().encode("utf-8"), {
        "source_latest_observation": max(all_dates) if all_dates else None,
        "latest_included_observation": selected[-1][0],
        "included_rows": len(selected),
        "excluded_invalid_rows": invalid_rows,
    }


def snapshot_market_data(
    output: Path,
    opener=urllib.request.urlopen,
    now: datetime | None = None,
) -> None:
    safeguards = _publication_config()
    model = json.loads((SOURCE / "model.json").read_text(encoding="utf-8"))
    symbols = list(dict.fromkeys(["nifty 50", *model.get("stocks", [])]))
    if not symbols or any(not isinstance(symbol, str) or not symbol for symbol in symbols):
        raise ValueError("The dashboard model has an invalid stock-symbol list.")

    built_at = now or datetime.now(timezone.utc)
    cutoff_date = (built_at.date() - timedelta(days=safeguards["minimum_price_lag_days"])).isoformat()
    data_dir = output / "market-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for symbol in symbols:
        filename = f"{symbol}.csv"
        url = f"{DATA_BASE}{urllib.parse.quote(filename, safe='')}"
        payload = _request_csv(url, opener)
        snapshot, details = _lagged_csv(payload, cutoff_date, symbol)
        (data_dir / filename).write_bytes(snapshot)
        entries[symbol] = {
            "file": filename,
            "source_url": url,
            "sha256": hashlib.sha256(snapshot).hexdigest(),
            **details,
        }

    included_dates = [
        details["latest_included_observation"]
        for details in entries.values()
        if details["latest_included_observation"]
    ]
    metadata = {
        "built_at_utc": built_at.astimezone(timezone.utc).isoformat(),
        "source": "eod2_data public daily NSE repository",
        "minimum_price_lag_days": safeguards["minimum_price_lag_days"],
        "cutoff_date": cutoff_date,
        "latest_included_observation": max(included_dates) if included_dates else None,
        "symbols": entries,
    }
    (data_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build(output: Path, snapshot_data: bool = False) -> None:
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
    for asset in ("app.js", "core.js", "model.json", "publication-config.json"):
        shutil.copyfile(SOURCE / asset, output / asset)
    (output / "theme.css").write_text(pages_assets["theme.css"], encoding="utf-8")
    if snapshot_data:
        snapshot_market_data(output)
    file_count = sum(path.is_file() for path in output.rglob("*"))
    print(f"Built Pages site in {output} ({file_count} files).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--snapshot-data",
        action="store_true",
        help="Bundle lagged copies of the dashboard CSV inputs for offline fallback.",
    )
    args = parser.parse_args()
    build(args.output.resolve(), snapshot_data=args.snapshot_data)


if __name__ == "__main__":
    main()
