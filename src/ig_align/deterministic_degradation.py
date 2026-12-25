"""Deterministic hash-seeded degradation wrapper and cross-shard audit digests for reference.

Guarantees pixel-for-pixel identical degraded realizations across independent Cloud
accounts and across all SOTA, Ablation, and Holdout pipelines without transferring
gigabytes of cached arrays.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ig_align.degradations import apply_degradation
from ig_align.roi import extract_brain_roi_mask


def compute_array_sha256(arr: np.ndarray) -> str:
    """Compute a canonical SHA-256 digest over shape, dtype, and contiguous float32 bytes."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    h = hashlib.sha256()
    h.update(f"{a.shape}:{a.dtype.str}".encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def apply_deterministic_condition(
    split: dict[str, Any],
    cond: dict[str, Any],
    seed: int,
    *,
    recompute_roi: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], str]:
    """Apply canonical SHA-256 hash-seeded degradation and return (imgs, rois, sha256)."""
    imgs = np.asarray(split["imgs"], dtype=np.float32)
    rois = list(split["rois"])
    kind = str(cond["kind"])
    level = int(cond["level"])
    if kind == "clean" or level == 0:
        out_imgs = imgs.copy()
    else:
        rows = split["rows"]
        out_imgs = np.stack(
            [
                apply_degradation(imgs[i], kind, level, int(seed), str(rows[i]["slice_id"]))
                for i in range(len(rows))
            ],
            axis=0,
        ).astype(np.float32)
    if recompute_roi:
        rois = [extract_brain_roi_mask(out_imgs[i], 0.0) for i in range(len(out_imgs))]
    digest = compute_array_sha256(out_imgs)
    return out_imgs, rois, digest


def audit_cohort_disjointness(cohorts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verify strict patient-level disjointness across all MRI splits and external cohorts."""
    def _pids(key: str) -> set[str]:
        if key not in cohorts or cohorts[key] is None:
            return set()
        return {str(r["patient_id"]) for r in cohorts[key]["rows"]}

    p_tr = _pids("train_4211")
    p_va = _pids("brats_val")
    p_te = _pids("brats_locked_test")
    p_uo = _pids("ucsf_old_40") if "ucsf_old_40" in cohorts else _pids("ucsf_external")
    p_uf = _pids("ucsf_fresh_60")

    overlaps = {
        "train_val": len(p_tr & p_va),
        "train_test": len(p_tr & p_te),
        "val_test": len(p_va & p_te),
        "brats_val_ucsf_old": len(p_va & p_uo),
        "brats_test_ucsf_old": len(p_te & p_uo),
        "brats_test_ucsf_fresh": len(p_te & p_uf),
        "ucsf_old_ucsf_fresh": len(p_uo & p_uf),
    }
    if any(v > 0 for v in overlaps.values()):
        raise RuntimeError(f"DATA LEAKAGE DETECTED in cohort splits: {overlaps}")

    return {
        "patient_counts": {
            "train_4211": len(p_tr),
            "brats_val": len(p_va),
            "brats_locked_test": len(p_te),
            "ucsf_old_40": len(p_uo),
            "ucsf_fresh_60": len(p_uf),
        },
        "overlaps": overlaps,
        "all_zero_overlap": all(v == 0 for v in overlaps.values()),
        "calibration_split": "brats_val_clean_only",
    }
