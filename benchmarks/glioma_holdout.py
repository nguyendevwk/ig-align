#!/usr/bin/env python3
"""Tier 1 Glioma MRI Holdout Benchmark (BraTS2021 & UCSF-PDGM, 11 conditions, 5 seeds)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from benchmarks.common import (
    CONDITIONS_MRI_11,
    evaluate_patient_risk_at_threshold,
    evaluate_v5_complete,
    fit_bank_and_oof,
    load_brats_cohorts,
    lock_all_thresholds,
    pack_samples_with_meta,
    score_split_with_condition,
)
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.logging_utils import RunLogger
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    fit_closed_form_procrustes_so384,
)


def run_seed(cfg: dict[str, Any], cohorts: dict[str, Any], seed: int, device: str) -> dict[str, Any]:
    train_sp = cohorts["train_normal"]
    val_sp = cohorts["validation"]
    test_sp = cohorts["test"]
    train_ids = [str(r.get("slice_id", i)) for i, r in enumerate(train_sp["rows"])]

    bb = cfg["backbone"]
    vit = DinoV2PatchFeatureExtractor(
        model_name=str(bb["model_name"]),
        resize_to_size=int(bb["resize_to_size"]),
        l2_normalize=bool(bb["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=device,
    )
    p2s = cfg["proposed_two_stage"]
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s["clean_quantile"])).fit(train_sp["imgs"], train_sp["rois"])
    wav = TIWaveletShrinkage2D(
        levels=int(p2s["wavelet_levels"]), use_nlf=bool(p2s["use_nlf"]), learnable=False, n_shifts=int(p2s["n_shifts"])
    ).to(device).eval()
    proc = fit_closed_form_procrustes_so384(
        vit, cal, wav, train_sp["imgs"], train_sp["rois"], train_ids,
        deg_kind=str(p2s["procrustes_deg_kind"]), deg_level=int(p2s["procrustes_deg_level"]),
        seed=seed, device=device, use_nlf=bool(p2s["use_nlf"]),
        max_slices=int(p2s["procrustes_max_slices"]),
    )
    proposed = TwoStageWaveletSO384Extractor(vit, cal, wav, use_nlf=bool(p2s["use_nlf"]), procrustes=proc, device=device)

    out: dict[str, Any] = {"seed": seed, "q98_sigma_clean_floor": float(cal.sigma_clean_floor), "models": {}}
    fp_cap = float(cfg["calibration"]["fp_budget_cap"])
    for m_name, ext in [("DINOv2-Frozen", vit), ("IG-Align", proposed)]:
        bank, oof = fit_bank_and_oof(ext, train_sp, cfg, seed, device)
        v_res = score_split_with_condition(bank, oof, val_sp, CONDITIONS_MRI_11[0], cfg, seed)
        thrs = lock_all_thresholds(
            pack_samples_with_meta(val_sp, v_res["det_maps"]),
            pack_samples_with_meta(val_sp, v_res["seg_maps"]),
            fp_cap=fp_cap,
        )
        m_conds: dict[str, Any] = {}
        for cond in CONDITIONS_MRI_11:
            t_res = score_split_with_condition(bank, oof, test_sp, cond, cfg, seed)
            det_s = pack_samples_with_meta(test_sp, t_res["det_maps"])
            seg_s = pack_samples_with_meta(test_sp, t_res["seg_maps"])
            ev = evaluate_v5_complete(
                det_s, seg_s, thr_det=thrs["tau_det_emp"], thr_seg=thrs["tau_seg"], fp_cap=fp_cap
            )
            rcps_ev = evaluate_patient_risk_at_threshold(det_s, thrs["tau_rcps_wsr_b1_a025"])
            m_conds[cond["name"]] = {
                "input_sha256": t_res["input_sha256"],
                "pixel_level_auprc": float(ev["pixel_ap"]),
                "blind_threshold_dsc": float(ev["blind_dice"]),
                "lesion_f1_emp": float(ev["reg_f1_iou25"]),
                "rcps_fp_per_slice": float(rcps_ev["fp_per_slice"]),
                "rcps_neg_spec": float(rcps_ev["neg_spec"]),
            }
        out["models"][m_name] = {"locked_thresholds": thrs, "brats2021_test_40": m_conds}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="IG-Align Tier 1 Glioma MRI Holdout.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/glioma_holdout"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["seeds"]]
    logger = RunLogger("glioma_holdout", args.output_dir, config_path=args.config, seeds=seeds, cli_args=vars(args))

    cohorts = load_brats_cohorts(cfg)
    results = []
    for seed in seeds:
        logger.event("seed_start", seed=seed)
        res = run_seed(cfg, cohorts, seed, args.device)
        results.append(res)
        logger.event("seed_done", seed=seed, q98=res["q98_sigma_clean_floor"])

    logger.log_metrics({"protocol": cfg["protocol_name"], "seeds": seeds, "runs": results})
    logger.finalize("completed")


if __name__ == "__main__":
    main()
