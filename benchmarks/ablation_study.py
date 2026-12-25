#!/usr/bin/env python3
"""14-variant orthogonal ablation & competitive controls benchmark for IG-Align."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from benchmarks.common import (
    CONDITIONS_MRI_11,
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

ABLATION_VARIANTS = [
    ("A0_DINOv2_Frozen_Raw", False, False, False, False, False, False),
    ("A1_DINOv2_Frozen_OOF", True, False, False, False, False, False),
    ("A2a_DINOv2_Frozen_OOF_P2", True, True, False, False, False, False),
    ("A2b_DINOv2_Frozen_OOF_P3", True, True, True, False, False, False),
    ("A2c_DINOv2_Frozen_OOF_P4", True, True, True, True, False, False),
    ("B3_TI_db2_Homo_Only", True, True, True, True, True, False),
    ("B9_IG_Align_Locked", True, True, True, True, True, True),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="IG-Align orthogonal component ablation suite.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/ablation"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["seeds"]]
    logger = RunLogger("ablation_study", args.output_dir, config_path=args.config, seeds=seeds, cli_args=vars(args))

    cohorts = load_brats_cohorts(cfg)
    train_sp, val_sp, test_sp = cohorts["train_normal"], cohorts["validation"], cohorts["test"]
    train_ids = [str(r.get("slice_id", i)) for i, r in enumerate(train_sp["rows"])]
    bb, p2s = cfg["backbone"], cfg["proposed_two_stage"]

    vit = DinoV2PatchFeatureExtractor(
        model_name=str(bb["model_name"]),
        resize_to_size=int(bb["resize_to_size"]),
        l2_normalize=bool(bb["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=args.device,
    )
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s["clean_quantile"])).fit(train_sp["imgs"], train_sp["rois"])

    out = {"seeds": seeds, "variants": {}}
    cond_clean = CONDITIONS_MRI_11[0]
    cond_ric3 = CONDITIONS_MRI_11[3]

    for vname, use_oof, use_p2, use_p3, use_p4, use_wav, use_proc in ABLATION_VARIANTS:
        logger.event("variant_start", variant=vname)
        v_runs = []
        for seed in seeds:
            if use_wav:
                wav = TIWaveletShrinkage2D(
                    levels=int(p2s["wavelet_levels"]), use_nlf=use_proc, learnable=False, n_shifts=int(p2s["n_shifts"])
                ).to(args.device).eval()
                proc = (
                    fit_closed_form_procrustes_so384(
                        vit, cal, wav, train_sp["imgs"], train_sp["rois"], train_ids,
                        deg_kind=str(p2s["procrustes_deg_kind"]), deg_level=int(p2s["procrustes_deg_level"]),
                        seed=seed, device=args.device, use_nlf=True, max_slices=int(p2s["procrustes_max_slices"]),
                    )
                    if use_proc
                    else None
                )
                ext = TwoStageWaveletSO384Extractor(vit, cal, wav, use_nlf=use_proc, procrustes=proc, device=args.device)
            else:
                ext = vit
            bank, oof = fit_bank_and_oof(ext, train_sp, cfg, seed, args.device)
            oof_eff = oof if use_oof else None
            vr = score_split_with_condition(bank, oof_eff, val_sp, cond_clean, cfg, seed, use_p2=use_p2, use_p3=use_p3, use_p4=use_p4)
            thrs = lock_all_thresholds(
                pack_samples_with_meta(val_sp, vr["det_maps"]),
                pack_samples_with_meta(val_sp, vr["seg_maps"]),
                fp_cap=float(cfg["calibration"]["fp_budget_cap"]),
            )
            tr = score_split_with_condition(bank, oof_eff, test_sp, cond_ric3, cfg, seed, use_p2=use_p2, use_p3=use_p3, use_p4=use_p4)
            v_runs.append({"seed": seed, "tau_rcps": thrs["tau_rcps_wsr_b1_a025"], "rician3_sha256": tr["input_sha256"]})
        out["variants"][vname] = v_runs
        logger.event("variant_done", variant=vname)

    logger.log_metrics(out)
    logger.finalize("completed")


if __name__ == "__main__":
    main()
