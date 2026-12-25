"""Structured experiment logging, artifact integrity hashing, and data provenance tracking."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
    }
    try:
        import numpy as np
        info["numpy"] = np.__version__
    except ImportError:
        pass
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        info["torch"] = None
        info["cuda_available"] = False
    try:
        import timm
        info["timm"] = timm.__version__
    except ImportError:
        pass
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["git_commit"] = sha
    except Exception:
        info["git_commit"] = None
    return info


class RunLogger:
    """Structured run logger emitting manifests, JSONL events, metrics, and SHA-256 checksums.

    Creates inside `output_dir`:
      - `run_manifest.json`: runtime, config SHA-256, seeds, CLI args, timestamps, status.
      - `events.jsonl`: append-only structured event log (stage/calibration/metric/warning/artifact).
      - `metrics_summary.json`: final structured metric dictionary.
      - `per_patient_metrics.csv`: optional flat patient-level table.
      - `artifacts_sha256.json`: SHA-256 digest of every emitted file in `output_dir`.
    """

    def __init__(
        self,
        run_name: str,
        output_dir: Path | str,
        *,
        config_path: Path | str | None = None,
        seeds: Sequence[int] | None = None,
        cli_args: Mapping[str, Any] | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_name = str(run_name)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "events.jsonl"
        self.manifest_path = self.output_dir / "run_manifest.json"
        self.checksums_path = self.output_dir / "artifacts_sha256.json"
        self._t0 = time.monotonic()

        cfg_sha = None
        cfg_str = None
        if config_path is not None:
            cp = Path(config_path)
            cfg_str = str(cp)
            if cp.is_file():
                cfg_sha = sha256_file(cp)

        self.manifest: dict[str, Any] = {
            "run_name": self.run_name,
            "status": "running",
            "started_at_utc": utc_now_iso(),
            "finished_at_utc": None,
            "duration_sec": None,
            "config_path": cfg_str,
            "config_sha256": cfg_sha,
            "seeds": [int(s) for s in seeds] if seeds is not None else None,
            "cli_args": {str(k): str(v) for k, v in (cli_args or {}).items()},
            "runtime": collect_runtime_info(),
            "extra": dict(extra_meta or {}),
        }
        self._write_manifest()
        self.event("run_start", run_name=self.run_name, config_sha256=cfg_sha)

    def _write_manifest(self) -> None:
        self.manifest_path.write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def event(self, kind: str, **payload: Any) -> None:
        rec = {
            "ts_utc": utc_now_iso(),
            "elapsed_sec": round(time.monotonic() - self._t0, 3),
            "event": kind,
            **payload,
        }
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def log_metrics(self, data: Mapping[str, Any], filename: str = "metrics_summary.json") -> Path:
        out = self.output_dir / filename
        out.write_text(json.dumps(dict(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.event("metrics_written", file=filename, sha256=sha256_file(out))
        return out

    def log_csv(self, rows: Sequence[Mapping[str, Any]], filename: str = "per_patient_metrics.csv") -> Path:
        out = self.output_dir / filename
        if rows:
            fieldnames = list(rows[0].keys())
            with out.open("w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fieldnames)
                wr.writeheader()
                wr.writerows(rows)
        else:
            out.write_text("", encoding="utf-8")
        self.event("csv_written", file=filename, rows=len(rows), sha256=sha256_file(out))
        return out

    def finalize(self, status: str = "completed", **extra: Any) -> dict[str, Any]:
        self.manifest["status"] = status
        self.manifest["finished_at_utc"] = utc_now_iso()
        self.manifest["duration_sec"] = round(time.monotonic() - self._t0, 3)
        if extra:
            self.manifest["extra"].update(extra)
        self.event("run_finish", status=status, duration_sec=self.manifest["duration_sec"])
        self._write_manifest()

        checksums: dict[str, dict[str, Any]] = {}
        for p in sorted(self.output_dir.rglob("*")):
            if p.is_file() and p.resolve() != self.checksums_path.resolve():
                rel = str(p.relative_to(self.output_dir))
                checksums[rel] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        self.checksums_path.write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
        return self.manifest


class DataProvenanceLogger:
    """Tracks dataset archive integrity hashes and enforces zero patient overlap across splits."""

    def __init__(self, log_path: Path | str = "logs/data_provenance.json") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_path.with_suffix(".jsonl")
        self.records: dict[str, Any] = {
            "schema": "ig_align_data_provenance_v1",
            "updated_at_utc": utc_now_iso(),
            "datasets": {},
            "split_disjointness_checks": [],
        }
        if self.log_path.is_file():
            try:
                loaded = json.loads(self.log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.records = loaded
            except json.JSONDecodeError:
                pass

    def _save(self, event_payload: Mapping[str, Any]) -> None:
        self.records["updated_at_utc"] = utc_now_iso()
        self.log_path.write_text(json.dumps(self.records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts_utc": utc_now_iso(), **event_payload}, ensure_ascii=False) + "\n")

    def verify_archive(
        self,
        dataset_name: str,
        archive_path: Path | str,
        *,
        expected_md5: str | None = None,
        expected_sha256: str | None = None,
        official_doi: str | None = None,
    ) -> dict[str, Any]:
        p = Path(archive_path)
        exists = p.is_file()
        entry: dict[str, Any] = {
            "dataset": dataset_name,
            "archive_name": p.name,
            "official_doi": official_doi,
            "exists": exists,
            "size_bytes": p.stat().st_size if exists else 0,
            "md5": md5_file(p) if exists else None,
            "sha256": sha256_file(p) if exists else None,
            "md5_match": None,
            "sha256_match": None,
        }
        if exists and expected_md5:
            entry["md5_match"] = entry["md5"].lower() == expected_md5.lower()
        if exists and expected_sha256:
            entry["sha256_match"] = entry["sha256"].lower() == expected_sha256.lower()
        entry["verified"] = bool(
            exists
            and (entry["md5_match"] is not False)
            and (entry["sha256_match"] is not False)
        )
        self.records["datasets"][dataset_name] = entry
        self._save({"event": "archive_verified", **entry})
        return entry

    def verify_disjoint_splits(self, name: str, split_to_patients: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        sets = {k: set(str(p) for p in v) for k, v in split_to_patients.items()}
        keys = sorted(sets.keys())
        overlaps: dict[str, list[str]] = {}
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                inter = sorted(sets[a] & sets[b])
                if inter:
                    overlaps[f"{a}_vs_{b}"] = inter
        check = {
            "check_name": name,
            "counts": {k: len(sets[k]) for k in keys},
            "overlap_pairs": overlaps,
            "passed": len(overlaps) == 0,
        }
        self.records.setdefault("split_disjointness_checks", []).append(check)
        self._save({"event": "split_disjointness", **check})
        if not check["passed"]:
            raise ValueError(f"Patient split leakage detected in '{name}': {overlaps}")
        return check


def verify_sha256_manifest(root_dir: Path, manifest_path: Path) -> tuple[bool, list[str]]:
    """Verify every file listed in a JSON SHA-256 manifest exists and matches its digest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, meta in sorted(manifest.items()):
        fp = root_dir / rel
        if not fp.is_file():
            errors.append(f"MISSING: {rel}")
            continue
        expected = meta["sha256"] if isinstance(meta, dict) else str(meta)
        actual = sha256_file(fp)
        if actual.lower() != expected.lower():
            errors.append(f"SHA256_MISMATCH: {rel} (expected={expected[:12]}, actual={actual[:12]})")
    return len(errors) == 0, errors
