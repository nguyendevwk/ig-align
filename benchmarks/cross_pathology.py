#!/usr/bin/env python3
"""[MULTISEED] Multi-seed Tier 2 Cross-Pathology Non-Glioma MRI (0-retrain, 0-retune) Evaluation.

Evaluates DINOv2_Frozen vs IG-Align (Proposed, 100% locked on BraTS2021 train_4211 + brats_val Clean)
across the remaining 4 pre-registered SHA-256 seeds `[700307, 369651, 472893, 204814]` on:
  1. ISLES 2022 Ischemic Stroke FLAIR MRI (`n=40`, `2,413` slices, Zenodo DOI: 10.5281/zenodo.7153326)
  2. MICCAI WMH 2017 White Matter Hyperintensities (`n=40` HD-BET upright, `1,588` slices, DOI: 10.34894/AECRSD)
across `{clean, rician_level_3, poisson_gaussian_level_3}`.

"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import (
    fit_bank_and_oof,
    lock_all_thresholds_all,
    pack_samples_with_meta,
    score_split_configurable,
)
from benchmarks.tier2_loaders import compute_wmh_per_patient, load_wmh2017_pil
from benchmarks.tier2_loaders import compute_per_patient, load_isles2022_cohort
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    fit_closed_form_procrustes_so384,
)




def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[700307, 369651, 472893, 204814])
    ap.add_argument("--isles-zip", type=Path, default=Path("data/isles2022/ISLES-2022.zip"))
    ap.add_argument("--wmh-dir", type=Path, default=ROOT / "data" / "prepared_wmh2017_hdbet_upright_v1")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/multiseed"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    in_size = int(cfg["input_size"][0])

    print("[MULTISEED-Tier2] Loading BraTS2021 train/val + ISLES 2022 (n=40) + WMH 2017 (n=40)...", flush=True)
    cohorts_raw = load_glioma_cohorts(cfg)
    train_sp, val_sp = cohorts_raw["train_4211"], cohorts_raw["brats_val"]
    isles_sp, isles_prov = load_isles2022_cohort(args.isles_zip, max_patients=40, input_size=in_size)
    wmh_sp = load_wmh2017_pil(args.wmh_dir, input_size=(in_size, in_size))
    print(
        f"[MULTISEED-Tier2] Loaded ISLES={len(isles_sp['imgs'])} sl ({isles_prov['n_patients']} pts) | "
        f"WMH={len(wmh_sp['imgs'])} sl ({len(set(r['patient_id'] for r in wmh_sp['rows']))} pts)",
        flush=True,
    )

    vit_cfg = cfg["backbone"]
    vit_ext = DinoV2PatchFeatureExtractor(
        model_name=str(vit_cfg["model_name"]),
        resize_to_size=int(vit_cfg["resize_to_size"]),
        l2_normalize=bool(vit_cfg["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=device,
    )
    p2s = cfg["proposed_two_stage"]
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s["clean_quantile"])).fit(train_sp["imgs"], train_sp["rois"])
    train_ids = [str(r.get("slice_id", str(i))) for i, r in enumerate(train_sp["rows"])]

    conds = [
        {"name": "clean", "kind": "clean", "level": 0},
        {"name": "rician_level_3", "kind": "rician", "level": 3},
        {"name": "poisson_gaussian_level_3", "kind": "poisson_gaussian", "level": 3},
    ]

    for seed in args.seeds:
        out_p = args.out_dir / f"multiseed_tier2_seed{seed}.json"
        if out_p.exists():
            print(f"[MULTISEED-Tier2] Skipping already-completed seed {seed}", flush=True)
            continue
        t_s = time.perf_counter()
        res: dict[str, Any] = {
            "module": "multiseed_tier2_cross_pathology_5seed",
            "seed": int(seed),
            "config": args.config,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "q98_sigma_clean_floor": float(cal.sigma_clean_floor),
            "isles_n_patients": int(isles_prov["n_patients"]),
            "isles_n_slices": int(len(isles_sp["imgs"])),
            "wmh_n_patients": int(len(set(r["patient_id"] for r in wmh_sp["rows"]))),
            "wmh_n_slices": int(len(wmh_sp["imgs"])),
            "models": {},
        }
        for model_name in ("DINOv2_Frozen", "Proposed"):
            if model_name == "Proposed":
                wav = TIWaveletShrinkage2D(
                    levels=int(p2s["wavelet_levels"]),
                    use_nlf=bool(p2s["use_nlf"]),
                    learnable=False,
                    n_shifts=int(p2s["n_shifts"]),
                ).to(device).eval()
                proc = fit_closed_form_procrustes_so384(
                    vit_ext, cal, wav, train_sp["imgs"], train_sp["rois"], train_ids,
                    deg_kind=str(p2s["procrustes_deg_kind"]),
                    deg_level=int(p2s["procrustes_deg_level"]),
                    seed=int(seed),
                    device=device,
                    use_nlf=bool(p2s["use_nlf"]),
                    max_slices=int(p2s["procrustes_max_slices"]),
                )
                extractor: Any = TwoStageWaveletSO384Extractor(
                    vit_ext, cal, wav, use_nlf=bool(p2s["use_nlf"]), procrustes=proc, device=device
                )
            else:
                extractor = vit_ext

            bank, oof = fit_bank_and_oof(extractor, train_sp, cfg, seed=int(seed), device=device)
            val_out = score_split_configurable(bank, oof, val_sp, {"name": "clean", "kind": "clean", "level": 0}, cfg, int(seed), device)
            thrs = lock_all_thresholds_all(
                pack_samples_with_meta(val_sp, val_out["det_maps"]),
                pack_samples_with_meta(val_sp, val_out["seg_maps"]),
                fp_cap=float(cfg["calibration"]["fp_budget_cap"]),
            )
            tau_rcps, tau_seg = float(thrs["tau_rcps_wsr_b1_a025"]), float(thrs["tau_seg"])
            print(f"[MULTISEED-Tier2 s{seed}] {model_name} locked: tau_rcps={tau_rcps:.4f} tau_seg={tau_seg:.4f}", flush=True)

            isles_res: dict[str, Any] = {}
            wmh_res: dict[str, Any] = {}
            for cond in conds:
                cn = cond["name"]
                # ISLES 2022
                o_is = score_split_configurable(bank, oof, isles_sp, cond, cfg, int(seed), device)
                pp_is, sum_is = compute_per_patient(
                    pack_samples_with_meta(isles_sp, o_is["det_maps"]),
                    pack_samples_with_meta(isles_sp, o_is["seg_maps"]),
                    tau_rcps, tau_seg,
                )
                isles_res[cn] = {"summary": sum_is, "per_patient": pp_is, "deg_sha256": o_is["deg_sha256"]}
                print(
                    f"[MULTISEED-Tier2 s{seed}] ISLES {model_name:13s} {cn:24s} | "
                    f"ptAUPRC={sum_is['patient_mean_auprc']:.4f} ptF1={sum_is['patient_mean_lesion_f1']:.4f} "
                    f"FP={sum_is['patient_mean_fp_per_slice']:.3f} Rec1={sum_is['patient_recall_ge1']*100:.1f}%",
                    flush=True,
                )
                # WMH 2017
                o_wm = score_split_configurable(bank, oof, wmh_sp, cond, cfg, int(seed), device)
                pp_wm, sum_wm = compute_wmh_per_patient(
                    pack_samples_with_meta(wmh_sp, o_wm["det_maps"]),
                    pack_samples_with_meta(wmh_sp, o_wm["seg_maps"]),
                    tau_rcps, tau_seg, wmh_sp["rows"],
                )
                wmh_res[cn] = {"summary": sum_wm, "per_patient": pp_wm, "deg_sha256": o_wm["deg_sha256"]}
                print(
                    f"[MULTISEED-Tier2 s{seed}] WMH17 {model_name:13s} {cn:24s} | "
                    f"ptAUPRC={sum_wm['patient_mean_auprc']:.4f} ptF1={sum_wm['patient_mean_lesion_f1']:.4f} "
                    f"FP={sum_wm['patient_mean_fp_per_slice']:.3f} Rec1={sum_wm['patient_recall_ge1']*100:.1f}%",
                    flush=True,
                )

            res["models"][model_name] = {
                "oof_mu": float(oof.mu_oof),
                "oof_sd": float(oof.sd_oof),
                "thresholds": thrs,
                "isles2022": isles_res,
                "wmh2017": wmh_res,
            }
            del bank, oof
            torch.cuda.empty_cache()

        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[MULTISEED-Tier2] Seed {seed} DONE in {time.perf_counter()-t_s:.1f}s -> {out_p}", flush=True)

    print("[MULTISEED-Tier2] ALL_SEEDS_DONE!", flush=True)


if __name__ == "__main__":
    main()
