#!/usr/bin/env python3
"""Deterministic downloader for empirical FlyWire v783 (Zenodo 10676866) & FlyVis connectomes."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


SOURCES = {
    "flyvis_fib25_fib19_v2.2.json": "https://raw.githubusercontent.com/TuragaLab/flyvis/main/flyvis/connectome/fib25-fib19_v2.2.json",
    "flywire_neuron_annotations.tsv": "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv",
    "proofread_root_ids_783.npy": "https://zenodo.org/api/records/10676866/files/proofread_root_ids_783.npy/content",
    "per_neuron_neuropil_count_pre_783.feather": "https://zenodo.org/api/records/10676866/files/per_neuron_neuropil_count_pre_783.feather/content",
    "proofread_connections_783.feather": "https://zenodo.org/api/records/10676866/files/proofread_connections_783.feather/content",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw_connectome"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for fname, url in SOURCES.items():
        dest = raw_dir / fname
        if dest.exists() and dest.stat().st_size > 1024:
            print(f"[EXISTS] {fname} ({dest.stat().st_size / 1e6:.2f} MB) sha256={sha256_file(dest)[:16]}...")
            continue
        print(f"[DOWNLOADING] {fname} <- {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"[OK] {fname} ({dest.stat().st_size / 1e6:.2f} MB) sha256={sha256_file(dest)[:16]}...")


if __name__ == "__main__":
    main()
