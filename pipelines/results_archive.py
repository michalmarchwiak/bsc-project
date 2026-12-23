"""Pełne wyniki poza Gitem: archiwum ZIP w GitHub Releases, sprawdzane sumą SHA-256.

    python -m pipelines.results_archive pack    # dist/bsc-results.zip i artifacts/results_archive.json
    python -m pipelines.results_archive fetch   # pobranie, kontrola sumy i rozpakowanie w repozytorium
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import requests

from pf import ROOT
from pf.artifacts import sha256

TAG = "results-2026-12-23"
ASSET = "bsc-results.zip"
URL = f"https://github.com/michalmarchwiak/bsc-project/releases/download/{TAG}/{ASSET}"
META = ROOT / "artifacts" / "results_archive.json"
# Te same ścieżki są w .gitignore. Wykresy i zmienność kroczącą odtwarzają skrypty, więc nie wchodzą do archiwum.
PATTERNS = (
    "artifacts/backtest/*/*.parquet",
    "artifacts/backtest/*/*.json",
    "artifacts/options/*.parquet",
    "artifacts/subfunds_overlay_nav.parquet",
    "artifacts/reports/risk-replay-*/forecasts.csv",
)
# W Gicie: wejście backtestu, od którego zależy run_id.
KEEP_IN_GIT = {"artifacts/options/overlay_decisions.parquet"}
# Duże pliki pośrednie, które odtwarza ``pipelines.backtest --consolidate-only``.
SKIP_NAMES = {"daily.parquet", "daily_sf.parquet", "weights_x.parquet"}


def pack(root: Path = ROOT, out: Path | None = None) -> Path:
    out = out or root / "dist" / ASSET
    out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted({p for pattern in PATTERNS for p in root.glob(pattern)
                    if p.relative_to(root).as_posix() not in KEEP_IN_GIT and p.name not in SKIP_NAMES})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    return out


def unpack(archive_path: Path, expected_sha256: str, root: Path = ROOT) -> int:
    if sha256(archive_path) != expected_sha256:
        raise ValueError("Suma SHA-256 archiwum nie zgadza się z artifacts/results_archive.json")
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(root)
        return len(archive.namelist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["pack", "fetch"])
    if parser.parse_args().action == "pack":
        out = pack()
        META.write_text(json.dumps({"url": URL, "sha256": sha256(out), "bytes": out.stat().st_size}, indent=2) + "\n",
                        encoding="utf-8")
        print(out)
        return
    meta = json.loads(META.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ASSET
        with requests.get(meta["url"], stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(path, "wb") as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
        print(f"Rozpakowano plików: {unpack(path, meta['sha256'])}")


if __name__ == "__main__":
    main()
