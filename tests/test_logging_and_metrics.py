"""CPU unit tests for RunLogger, DataProvenanceLogger, and SHA-256 verification."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ig_align.logging_utils import DataProvenanceLogger, RunLogger, verify_sha256_manifest


def test_run_logger_emits_manifest_events_and_checksums(tmp_path: Path) -> None:
    logger = RunLogger("unit_test_run", tmp_path / "run1", seeds=[521809], cli_args={"mode": "test"})
    logger.log_metrics({"auprc": 0.5829})
    logger.log_csv([{"patient_id": "P1", "auprc": 0.5829}])
    logger.finalize(status="completed")

    assert (tmp_path / "run1" / "run_manifest.json").is_file()
    assert (tmp_path / "run1" / "events.jsonl").is_file()
    assert (tmp_path / "run1" / "artifacts_sha256.json").is_file()

    ok, errs = verify_sha256_manifest(tmp_path / "run1", tmp_path / "run1" / "artifacts_sha256.json")
    assert ok and not errs

    manifest = json.loads((tmp_path / "run1" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["seeds"] == [521809]


def test_data_provenance_logger_blocks_split_leakage(tmp_path: Path) -> None:
    prov = DataProvenanceLogger(tmp_path / "prov.json")
    ok = prov.verify_disjoint_splits("clean", {"train": ["P1", "P2"], "val": ["P3"], "test": ["P4"]})
    assert ok["passed"] is True

    with pytest.raises(ValueError, match="leakage"):
        prov.verify_disjoint_splits("leaky", {"train": ["P1", "P2"], "test": ["P2", "P4"]})
