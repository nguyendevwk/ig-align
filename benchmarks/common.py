"""Shared evaluation helpers for IG-Align reproducible benchmarks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ig_align.conformal import (
    compute_patient_loss_matrices,
    evaluate_patient_risk_at_threshold,
    select_crc_threshold,
    select_rcps_threshold,
)
from ig_align.deterministic_degradation import apply_deterministic_condition
from ig_align.memory_bank import AnomalyDINODetector
from ig_align.metrics import (
    compute_reg_f1_at_iso_fp,
    evaluate_v5_complete,
    select_validation_thresholds_dual_head,
)
from ig_align.pillars import (
    batch_0d_superlevel_persistence_maps,
    compute_contralateral_geodesic_asymmetry_map,
    modulate_with_contralateral_symmetry,
)
from ig_align.postprocess import NestedPatientOOFCalibrator, apply_edge_only_guided_filter

CONDITIONS_MRI_11: list[dict[str, Any]] = [
    {"name": "clean", "kind": "clean", "level": 0},
    {"name": "rician_level_1", "kind": "rician", "level": 1},
    {"name": "rician_level_2", "kind": "rician", "level": 2},
    {"name": "rician_level_3", "kind": "rician", "level": 3},
    {"name": "poisson_gaussian_level_2", "kind": "poisson_gaussian", "level": 2},
    {"name": "poisson_gaussian_level_3", "kind": "poisson_gaussian", "level": 3},
    {"name": "speckle_level_2", "kind": "speckle", "level": 2},
    {"name": "kspace_rician_level_3", "kind": "kspace_rician", "level": 3},
    {"name": "kspace_motion_level_2", "kind": "kspace_motion", "level": 2},
    {"name": "kspace_motion_level_3", "kind": "kspace_motion", "level": 3},
    {"name": "bias_level_3", "kind": "bias", "level": 3},
]


def pack_samples_with_meta(split_data: dict[str, Any], scores: np.ndarray) -> list[dict[str, Any]]:
    samples = []
    for i, r in enumerate(split_data["rows"]):
        samples.append({
            "patient_id": str(r["patient_id"]),
            "slice_id": str(r.get("slice_id", f"s_{i}")),
            "mask": np.asarray(split_data["masks"][i], dtype=bool),
            "roi": np.asarray(split_data["rois"][i], dtype=bool),
            "score": np.asarray(scores[i], dtype=np.float32),
        })
    return samples


def fit_bank_and_oof(
    extractor: Any,
    train_sp: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    device: str,
) -> tuple[AnomalyDINODetector, NestedPatientOOFCalibrator]:
    bb_cfg = cfg["backbone"]
    cal_cfg = cfg["calibration"]
    input_size = tuple(int(x) for x in cfg["input_size"])
    fg_thr = float(cfg["foreground_threshold"]) / float(cfg["intensity_scale"])
    batch_size = int(cfg["batch_size"])
    train_pids = [str(r["patient_id"]) for r in train_sp["rows"]]

    bank = AnomalyDINODetector(
        extractor=extractor,
        input_size=input_size,
        fg_thresh=fg_thr,
        k_neighbors=int(bb_cfg["k_neighbors"]),
        max_bank_patches=bb_cfg.get("max_bank_patches"),
        patches_per_slice=bb_cfg.get("patches_per_slice"),
        device=device,
        seed=seed,
    )
    bank.fit(train_sp["imgs"], rois=train_sp["rois"], batch_size=batch_size)
    oof = NestedPatientOOFCalibrator(n_folds=int(cal_cfg["nested_oof_folds"]), seed=seed)
    oof_maps, _, _ = bank.predict_out_of_fold_train(
        train_sp["imgs"],
        rois=train_sp["rois"],
        n_folds=int(cal_cfg["nested_oof_folds"]),
        batch_size=batch_size,
        patient_ids=train_pids,
    )
    roi_stack = np.stack(train_sp["rois"], axis=0)
    oof.mu_oof = float(oof_maps[roi_stack].mean())
    oof.sd_oof = max(float(oof_maps[roi_stack].std()), 1e-6)
    return bank, oof


def apply_postprocess(
    raw_scores: np.ndarray,
    feats: np.ndarray | None,
    images: np.ndarray,
    rois: list[np.ndarray],
    cfg: dict[str, Any],
    oof: NestedPatientOOFCalibrator | None = None,
    *,
    use_p2: bool = True,
    use_p3: bool = True,
    use_p4: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    pp = cfg["postprocess"]
    z_off = float(cfg["calibration"]["z_offset"])
    if oof is not None:
        z_maps = np.maximum(0.0, (raw_scores - oof.mu_oof) / max(oof.sd_oof, 1e-6) + z_off).astype(np.float32)
    else:
        z_maps = raw_scores.astype(np.float32).copy()

    seg_maps = np.empty_like(z_maps, dtype=np.float32)
    for i in range(len(z_maps)):
        roi_i = np.asarray(rois[i], dtype=bool)
        s = np.where(roi_i, z_maps[i], 0.0).astype(np.float32)
        if use_p2 and feats is not None and bool(pp.get("use_contralateral_sym", True)):
            asym = compute_contralateral_geodesic_asymmetry_map(
                feats[i], roi_i, search_radius=int(pp.get("contra_search_radius", 1))
            )
            s = modulate_with_contralateral_symmetry(
                s,
                asym,
                roi_i,
                lambda0=float(pp["sym_lambda0"]),
                beta=float(pp["sym_beta"]),
                center=float(pp["sym_center"]),
                midline_thr=float(pp["sym_midline_thr"]),
                midline_eta=float(pp.get("sym_midline_eta", 1.5)),
            )
        if use_p3:
            s = apply_edge_only_guided_filter(
                images[i], s, roi_i,
                radius=int(pp["guided_radius"]),
                eps=float(pp["guided_eps"]),
            )
        seg_maps[i] = np.where(roi_i, s, 0.0).astype(np.float32)

    if use_p4 and bool(pp.get("use_topological_persistence", True)):
        det_maps = batch_0d_superlevel_persistence_maps(
            seg_maps,
            rois,
            sigma=float(pp["det_gaussian_sigma"]),
            h_pers=float(pp["h_pers"]),
        )
    else:
        det_maps = seg_maps.copy()
    return det_maps, seg_maps


def lock_all_thresholds(
    val_det_samples: list[dict[str, Any]],
    val_seg_samples: list[dict[str, Any]],
    fp_cap: float = 0.25,
) -> dict[str, float]:
    """Lock operating thresholds strictly on clean validation data (zero test access)."""
    emp = select_validation_thresholds_dual_head(val_det_samples, val_seg_samples, fp_cap=fp_cap)
    all_scores = np.concatenate([s["score"][s["roi"]] for s in val_det_samples])
    lo, hi = float(np.percentile(all_scores, 80.0)), float(np.max(all_scores)) + 0.1
    grid = np.linspace(lo, hi, 200, dtype=np.float64)
    lm_crc = compute_patient_loss_matrices(val_det_samples, grid, fp_cap_bound_b=2.0)
    lm_rcps = compute_patient_loss_matrices(val_det_samples, grid, fp_cap_bound_b=1.0)
    tau_crc = select_crc_threshold(lm_crc["thresholds"], lm_crc["l_fp_monotone"], alpha=0.125)
    tau_rcps = select_rcps_threshold(lm_rcps["thresholds"], lm_rcps["l_fp_monotone"], alpha=0.25, delta=0.10, bound="wsr")
    return {
        "tau_det_emp": float(emp["thr_det"]),
        "tau_seg": float(emp["thr_seg"]),
        "tau_split_crc_b2_a0125": float(tau_crc["threshold"]),
        "tau_rcps_wsr_b1_a025": float(tau_rcps["threshold"]),
    }


def score_split_with_condition(
    bank: AnomalyDINODetector,
    oof: NestedPatientOOFCalibrator | None,
    split_sp: dict[str, Any],
    condition: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    *,
    use_p2: bool = True,
    use_p3: bool = True,
    use_p4: bool = True,
) -> dict[str, Any]:
    imgs, rois, sha = apply_deterministic_condition(split_sp, condition, seed)
    res = bank.predict_maps(imgs, rois=rois, batch_size=int(cfg["batch_size"]), return_features=use_p2)
    if use_p2:
        raw_maps, feats, _ = res
    else:
        raw_maps = res
        feats = None
    det_maps, seg_maps = apply_postprocess(
        raw_maps, feats, imgs, rois, cfg, oof=oof, use_p2=use_p2, use_p3=use_p3, use_p4=use_p4
    )
    return {"det_maps": det_maps, "seg_maps": seg_maps, "input_sha256": sha}


def load_brats_cohorts(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from ig_align.datasets import (
        _load_medianomaly_from_tar,
        _load_medianomaly_png_dir,
        _load_prepared_split,
        read_table,
        select_rows,
    )

    med_root = Path(cfg["med_brats_root"])
    med_archive = Path(cfg["med_brats_archive"])
    cohort_dir = Path(cfg["cohort_v2_dir"])
    if (med_root / "train").is_dir():
        train_sp = _load_medianomaly_png_dir(sorted((med_root / "train").glob("*.png")))
    elif med_archive.is_file():
        train_sp = _load_medianomaly_from_tar(med_archive, "BraTS2021/train/")
    else:
        raise FileNotFoundError(
            f"BraTS2021 training data not found at {med_root / 'train'} or {med_archive}. "
            "Run `python scripts/prepare_datasets.py` first."
        )
    rows = read_table(cohort_dir / "slices.csv")
    val_rows = select_rows([r for r in rows if r["split"] == "validation"], None)
    test_rows = select_rows([r for r in rows if r["split"] == "test"], None)
    return {
        "train_normal": train_sp,
        "validation": _load_prepared_split(cohort_dir, val_rows, area_unit="px", spacing_mm=None),
        "test": _load_prepared_split(cohort_dir, test_rows, area_unit="px", spacing_mm=None),
    }


__all__ = [
    "CONDITIONS_MRI_11",
    "apply_postprocess",
    "evaluate_patient_risk_at_threshold",
    "evaluate_v5_complete",
    "fit_bank_and_oof",
    "load_brats_cohorts",
    "lock_all_thresholds",
    "pack_samples_with_meta",
    "score_split_with_condition",
    "compute_reg_f1_at_iso_fp",
]
