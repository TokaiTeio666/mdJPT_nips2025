"""Parallel, resumable downloader for OpenNeuro ds007609.

Only the preprocessed EEG derivatives and phenotype/metadata files are fetched;
raw EEG is skipped to halve the transfer volume.  Work is scheduled as a global
queue of 4 MiB range requests so that the ~100 available sockets are always
busy, independent of how many files are in flight.

Usage:
    python scripts/download_data.py --dest data/raw/ds007609 --workers 96
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import requests

BUCKET = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds007609"
CHUNK = 4 * 1024 * 1024

_print_lock = threading.Lock()
_stats_lock = threading.Lock()
_done_bytes = [0]
_total_bytes = [0]
_start_time = [time.time()]


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def list_keys() -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": f"{DATASET}/", "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = requests.get(BUCKET, params=params, timeout=120)
        r.raise_for_status()
        for m in re.finditer(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", r.text, re.S):
            items.append((m.group(1), int(m.group(2))))
        if "<IsTruncated>true</IsTruncated>" not in r.text:
            break
        token = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", r.text).group(1)
    return items


def wanted(key: str) -> bool:
    if key.startswith(f"{DATASET}/derivatives/preprocessed/"):
        return True
    if key in (f"{DATASET}/participants.tsv", f"{DATASET}/README", f"{DATASET}/dataset_description.json"):
        return True
    if key.startswith(f"{DATASET}/phenotype/"):
        return True
    if re.search(r"sub-[^/]+/eeg/.*(electrodes|events|channels)\.(tsv|json)$", key):
        return True
    if re.search(r"sub-[^/]+/eeg/.*_eeg\.json$", key):
        return True
    return False


@dataclass
class FileTask:
    key: str
    size: int
    root: Path
    n_chunks: int = 0
    done: int = 0
    assembled: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.rel = self.key[len(DATASET) + 1 :]
        self.dest = self.root / self.rel
        self.parts_dir = self.root / (self.rel + ".parts")
        self.n_chunks = (self.size + CHUNK - 1) // CHUNK

    def part(self, i: int) -> Path:
        return self.parts_dir / f"{i:05d}.part"

    def chunk_bounds(self, i: int) -> tuple[int, int]:
        start = i * CHUNK
        return start, min(start + CHUNK - 1, self.size - 1)

    def assemble(self) -> None:
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.dest.with_suffix(self.dest.suffix + ".assembling")
        with open(tmp, "wb") as out:
            for i in range(self.n_chunks):
                with open(self.part(i), "rb") as f:
                    shutil.copyfileobj(f, out)
        os.replace(tmp, self.dest)
        shutil.rmtree(self.parts_dir, ignore_errors=True)
        if self.dest.stat().st_size != self.size:
            raise RuntimeError(f"size mismatch {self.rel}")
        log(f"  complete: {self.rel} ({self.size/1e6:.1f} MB)")


def fetch_range(url: str, start: int, end: int, dest: Path, attempts: int = 6) -> int:
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "anxiety-eeg-research/1.0"}
    expected = end - start + 1
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            with requests.get(url, headers=headers, timeout=240, stream=True) as r:
                if r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code}")
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                n = 0
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1024 * 256):
                        if block:
                            f.write(block)
                            n += len(block)
                if n != expected:
                    raise IOError(f"short read {n}/{expected}")
                os.replace(tmp, dest)
                return n
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"range {start}-{end} failed: {last_exc}")


def worker(ft: FileTask, i: int) -> int:
    start, end = ft.chunk_bounds(i)
    part = ft.part(i)
    if part.exists() and part.stat().st_size == end - start + 1:
        n = part.stat().st_size
    else:
        url = f"{BUCKET}/{quote(ft.key)}"
        n = fetch_range(url, start, end, part)
    with ft.lock:
        ft.done += 1
        with _stats_lock:
            _done_bytes[0] += n
        if ft.done == ft.n_chunks and not ft.assembled:
            ft.assembled = True
            ft.assemble()
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw/ds007609")
    ap.add_argument("--workers", type=int, default=96)
    args = ap.parse_args()

    root = Path(args.dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    _start_time[0] = time.time()

    log("Listing S3 objects ...")
    items = list_keys()
    todo = [(k, s) for k, s in items if wanted(k)]
    _total_bytes[0] = sum(s for _, s in todo)
    log(f"{len(items)} objects total, {len(todo)} selected, {_total_bytes[0]/1e9:.2f} GB")

    tasks: list[FileTask] = []
    queued = 0
    for key, size in sorted(todo, key=lambda x: -x[1]):  # big EEG files first
        ft = FileTask(key, size, root)
        if ft.dest.exists() and ft.dest.stat().st_size == size:
            with _stats_lock:
                _done_bytes[0] += size
            continue
        ft.parts_dir.mkdir(parents=True, exist_ok=True)
        for i in range(ft.n_chunks):
            s, e = ft.chunk_bounds(i)
            p = ft.part(i)
            if p.exists() and p.stat().st_size == e - s + 1:
                ft.done += 1
                with _stats_lock:
                    _done_bytes[0] += p.stat().st_size
        if ft.done == ft.n_chunks:
            ft.assembled = True
            ft.assemble()
            continue
        tasks.append(ft)
        queued += ft.n_chunks - ft.done
    log(f"{len(tasks)} files need transfer, {queued} chunks queued")

    def monitor() -> None:
        while True:
            time.sleep(30)
            speed = _done_bytes[0] / max(time.time() - _start_time[0], 1) / 1e6
            pct = 100 * _done_bytes[0] / max(_total_bytes[0], 1)
            log(f"[{pct:5.1f}%] {_done_bytes[0]/1e9:5.2f}/{_total_bytes[0]/1e9:4.2f} GB {speed:5.2f} MB/s")

    threading.Thread(target=monitor, daemon=True).start()

    failures: list[tuple[FileTask, int]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for ft in tasks:
            for i in range(ft.n_chunks):
                s, e = ft.chunk_bounds(i)
                p = ft.part(i)
                if p.exists() and p.stat().st_size == e - s + 1:
                    ft.done += 0  # already counted
                    continue
                futs[pool.submit(worker, ft, i)] = (ft, i)
        log(f"submitted {len(futs)} chunk jobs")
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                failures.append((*futs[fut], exc))
                log(f"  FAILED {futs[fut][0].rel} chunk {futs[fut][1]}: {exc}")

    if failures:
        log(f"{len(failures)} chunk(s) failed; rerun the script to resume.")
        sys.exit(1)
    log(f"Done in {(time.time()-_start_time[0])/60:.1f} min -> {root}")


if __name__ == "__main__":
    main()
