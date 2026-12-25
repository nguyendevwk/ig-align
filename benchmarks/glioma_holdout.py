#!/usr/bin/env python3
"""benchmark Module C: 5-Seed Symmetric Holdout + 3D UCSF + Unseen HF OOD + Direct Qualitative Export.

Evaluates `Proposed` vs. `DINOv2_Frozen` across 5 pre-registered SHA-256 seeds on:
  - `brats_locked_test` (n=40, 2D px)
  - `ucsf_old_40` (n=40, 2D mm^2 + 3D volumetric Dice/HD95/Lesion-F1)
  - `ucsf_fresh_60` (n=60 untouched blind lock, 2D mm^2 + 3D volumetric)
  - `ucsf_pooled_100` (descriptive n=100, 2D + 3D)
across ALL 11 MRI conditions (Clean, Rician L1-L3, Unseen Poisson-Gaussian L2-L3,
Unseen Speckle L2, Unseen k-space Rician L3, Unseen k-space Motion L2-L3, Unseen Bias L3).

Saves COMPLETE per-patient records for zero-pseudo-replication Wilcoxon/Bootstrap tests,
full 1 Hz compute/power/energy/CO2eq profiles, and direct `benchmark` positive+negative
qualitative binary mask panels (eliminating Figure 5's reference mismatch).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import (
    CONDITIONS_MRI_11,
    BENCHMARK_SEEDS_5,
    evaluate_benchmark_complete,
    fit_bank_and_oof,
    load_ucsf_split_with_axial,
    lock_all_thresholds_all,
    pack_samples_with_meta,
    score_split_configurable,
)
from ig_align.deterministic_degradation import audit_cohort_disjointness
from ig_align.profiler import ComputeEnergyProfiler
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    fit_closed_form_procrustes_so384,
)


def _select_pos_and_neg_qualitative(sp: dict[str, Any], det_maps: np.ndarray, tau_rcps: float) -> dict[str, Any]:
    """Deterministically pick 1 medium-tumor positive slice and 1 negative slice for qualitative panels."""
    best_pos = 0
    best_area = -1
    first_neg = None
    for i, mk in enumerate(sp["masks"]):
        area = int(np.asarray(mk, dtype=bool).sum())
        if area == 0 and first_neg is None:
            first_neg = i
        if 150 <= area <= 900 and area > best_area:
            best_area = area
            best_pos = i
    if best_area < 0:
        best_pos = int(np.argmax([int(np.asarray(m, dtype=bool).sum()) for m in sp["masks"]]))
    if first_neg is None:
        first_neg = 0

    def _pack_one(idx: int) -> dict[str, Any]:
        roi = np.asarray(sp["rois"][idx], dtype=bool)
        pred = (det_maps[idx] >= float(tau_rcps)) & roi
        return {
            "slice_idx": int(idx),
            "slice_id": str(sp["rows"][idx]["slice_id"]),
            "patient_id": str(sp["rows"][idx]["patient_id"]),
            "gt_mask": np.asarray(sp["masks"][idx], dtype=bool),
            "roi": roi,
            "det_map": np.asarray(det_maps[idx], dtype=np.float32),
            "pred_rcps_mask": pred.astype(bool),
            "tau_rcps": float(tau_rcps),
        }

    return {"pos": _pack_one(best_pos), "neg": _pack_one(first_neg)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", choices=["Proposed", "DINOv2_Frozen"], required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=BENCHMARK_SEEDS_5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qual-out", default="")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cohorts_raw = load_glioma_cohorts(cfg)
    _fdir = Path(cfg["external_ucsf_fresh_dir"])
    ucsf_fresh = (
        load_ucsf_split_with_axial(_fdir, float(cfg["intensity_scale"]))
        if (_fdir / "slices.csv").is_file()
        else None
    )
    train_sp = cohorts_raw["train_4211"]
    val_sp = cohorts_raw["brats_val"]
    cohorts = {
        "train_4211": train_sp,
        "brats_val": val_sp,
        "brats_locked_test": cohorts_raw["brats_locked_test"],
    }
    if "ucsf_external" in cohorts_raw:
        cohorts["ucsf_old_40"] = cohorts_raw["ucsf_external"]
    if ucsf_fresh is not None:
        cohorts["ucsf_fresh_60"] = ucsf_fresh
    eval_cohorts = [c for c in ("brats_locked_test", "ucsf_old_40", "ucsf_fresh_60") if c in cohorts]
    leakage_audit = audit_cohort_disjointness(cohorts)

    vit_cfg = cfg["backbone"]
    vit_ext = DinoV2PatchFeatureExtractor(
        model_name=str(vit_cfg["model_name"]),
        resize_to_size=int(vit_cfg["resize_to_size"]),
        l2_normalize=bool(vit_cfg["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=args.device,
    )
    p2s = cfg.get("proposed_two_stage", {})
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s.get("clean_quantile", 0.98))).fit(
        train_sp["imgs"], train_sp["rois"]
    )
    train_ids = [str(r.get("slice_id", str(i))) for i, r in enumerate(train_sp["rows"])]

    total_base_params = sum(p.numel() for p in vit_ext.model.parameters()) if hasattr(vit_ext, "model") else 22_056_576
    dz_mm = float(cfg.get("profiling", {}).get("ucsf_3d_dz_mm", 5.0))
    primary_seed = int(cfg.get("primary_single_seed", BENCHMARK_SEEDS_5[0]))

    out_p = Path(args.out)
    if out_p.exists():
        try:
            out_data = json.loads(out_p.read_text(encoding="utf-8"))
            print(f"[benchmark-modC] Resuming {out_p} with seeds: {list(out_data.get('runs', {}).keys())}", flush=True)
        except Exception:
            out_data = None
    else:
        out_data = None

    if out_data is None:
        out_data = {
            "module": "C_5seed_holdout_3d_and_unseen_hf",
            "model": args.model,
            "architecture": str(cfg.get("model_id", "NLF_TI_db2_Procrustes_SO384")) if args.model == "Proposed" else "DINOv2_Frozen",
            "config": args.config,
            "seeds": args.seeds,
            "leakage_audit": leakage_audit,
            "degradation_digests": {},
            "runs": {},
        }
    qual_payload: dict[str, Any] = {}

    for seed in args.seeds:
        if str(seed) in out_data.get("runs", {}):
            print(f"[benchmark-modC] Skipping already-completed seed={seed}", flush=True)
            continue
        t_seed = time.perf_counter()
        n_params = 0
        with ComputeEnergyProfiler(device_index=0) as prof_fit:
            if args.model == "Proposed":
                wav = TIWaveletShrinkage2D(
                    levels=int(p2s.get("wavelet_levels", 4)),
                    use_nlf=bool(p2s.get("use_nlf", True)),
                    learnable=False,
                    n_shifts=int(p2s.get("n_shifts", 4)),
                ).to(args.device).eval()
                proc = fit_closed_form_procrustes_so384(
                    vit_ext, cal, wav,
                    train_sp["imgs"], train_sp["rois"], train_ids,
                    deg_kind=str(p2s.get("procrustes_deg_kind", "rician")),
                    deg_level=int(p2s.get("procrustes_deg_level", 3)),
                    seed=int(seed), device=args.device,
                    use_nlf=bool(p2s.get("use_nlf", True)),
                    max_slices=int(p2s.get("procrustes_max_slices", 512)),
                )
                extractor: Any = TwoStageWaveletSO384Extractor(
                    vit_ext, cal, wav,
                    use_nlf=bool(p2s.get("use_nlf", True)),
                    procrustes=proc, device=args.device,
                )
                n_params = int(p2s.get("lie_algebra_dof", 384 * 383 // 2))
            else:
                extractor = vit_ext
            bank, oof = fit_bank_and_oof(extractor, train_sp, cfg, seed, args.device)
        fit_prof = prof_fit.summary()

        val_clean_out = score_split_configurable(bank, oof, val_sp, CONDITIONS_MRI_11[0], cfg, seed, args.device)
        val_det_s = pack_samples_with_meta(val_sp, val_clean_out["det_maps"])
        val_seg_s = pack_samples_with_meta(val_sp, val_clean_out["seg_maps"])
        thrs = lock_all_thresholds_all(val_det_s, val_seg_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))
        out_data["degradation_digests"][f"brats_val::clean::s{seed}"] = val_clean_out["deg_sha256"]

        seed_rec: dict[str, Any] = {
            "trainable_params": int(n_params),
            "total_params": int(total_base_params + n_params),
            "fit_profile": fit_prof,
            "thresholds": thrs,
            "cohorts": {
                "brats_locked_test": {"metrics": {}, "per_patient": {}},
                "ucsf_old_40": {"metrics": {}, "per_patient": {}},
                "ucsf_fresh_60": {"metrics": {}, "per_patient": {}},
                "ucsf_pooled_100": {"metrics": {}, "per_patient": {}},
            },
        }

        for cond in CONDITIONS_MRI_11:
            cname = cond["name"]
            pooled_det_s: list[dict[str, Any]] = []
            pooled_seg_s: list[dict[str, Any]] = []
            pooled_ms = []

            for ckey in eval_cohorts:
                sp = cohorts[ckey]
                is_ucsf = ckey.startswith("ucsf_")
                with ComputeEnergyProfiler(device_index=0) as prof_inf:
                    sc_out = score_split_configurable(bank, oof, sp, cond, cfg, seed, args.device)
                inf_prof = prof_inf.summary(n_slices=len(sp["imgs"]))
                out_data["degradation_digests"][f"{ckey}::{cname}::s{seed}"] = sc_out["deg_sha256"]

                det_s = pack_samples_with_meta(sp, sc_out["det_maps"])
                seg_s = pack_samples_with_meta(sp, sc_out["seg_maps"])

                met, pp = evaluate_benchmark_complete(
                    det_s, seg_s, val_det_s, thrs,
                    compute_aupro_flag=(cname in ("clean", "rician_level_3", "poisson_gaussian_level_3", "kspace_motion_level_2")),
                    compute_3d_flag=is_ucsf,
                    dz_mm=dz_mm,
                    ms_per_slice=inf_prof["ms_per_slice"],
                    peak_vram_mb=inf_prof["peak_vram_mb"],
                    energy_profile=inf_prof,
                )
                seed_rec["cohorts"][ckey]["metrics"][cname] = met
                seed_rec["cohorts"][ckey]["per_patient"][cname] = pp

                if is_ucsf:
                    pooled_det_s.extend(det_s)
                    pooled_seg_s.extend(seg_s)
                    pooled_ms.append(inf_prof["ms_per_slice"])

                if (
                    seed == primary_seed
                    and cname in ("rician_level_3", "poisson_gaussian_level_3")
                    and ckey in ("brats_locked_test", "ucsf_fresh_60")
                ):
                    q = _select_pos_and_neg_qualitative(sp, sc_out["det_maps"], thrs["tau_rcps_wsr_b1_a025"])
                    q["pos"]["degraded_img"] = sc_out["c_imgs"][q["pos"]["slice_idx"]]
                    q["neg"]["degraded_img"] = sc_out["c_imgs"][q["neg"]["slice_idx"]]
                    qual_payload[f"{ckey}__{cname}"] = q

                d3_str = f" 3D_DSC={met['dice_3d_rcps']:.3f} HD95={met['hd95_mm_rcps']:.1f}mm" if is_ucsf else ""
                print(
                    f"[benchmark-modC] {args.model:13s} s={seed} | {ckey:17s} | {cname:24s} | "
                    f"AUPRC={met['pixel_level_auprc']:.4f} DSC={met['blind_threshold_dsc']:.4f} "
                    f"RCPS_F1={met['rcps_wsr_b1_lesion_f1']:.4f} RCPS_FP={met['rcps_wsr_b1_fp_per_slice']:.3f} "
                    f"Spec={met['rcps_wsr_b1_neg_spec']*100:.1f}% W1={met['w1_neg_patient_max']:.3f}{d3_str}",
                    flush=True,
                )

            if pooled_det_s:
                p_met, p_pp = evaluate_benchmark_complete(
                    pooled_det_s, pooled_seg_s, val_det_s, thrs,
                    compute_aupro_flag=False, compute_3d_flag=True, dz_mm=dz_mm,
                    ms_per_slice=float(np.mean(pooled_ms)), peak_vram_mb=fit_prof["peak_vram_mb"],
                )
                seed_rec["cohorts"]["ucsf_pooled_100"]["metrics"][cname] = p_met
                seed_rec["cohorts"]["ucsf_pooled_100"]["per_patient"][cname] = p_pp

        seed_rec["elapsed_sec"] = float(time.perf_counter() - t_seed)
        out_data["runs"][str(seed)] = seed_rec

        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print(f"[benchmark-modC] Flushed {out_p} after seed={seed} ({seed_rec['elapsed_sec']:.1f}s)", flush=True)

    if args.qual_out and qual_payload:
        qpath = Path(args.qual_out)
        qpath.parent.mkdir(parents=True, exist_ok=True)
        save_dict, meta_q = {}, {}
        for k, pair in qual_payload.items():
            meta_q[k] = {}
            for kind_pn in ("pos", "neg"):
                q = pair[kind_pn]
                for arr_k in ("degraded_img", "gt_mask", "roi", "det_map", "pred_rcps_mask"):
                    save_dict[f"{k}__{kind_pn}__{arr_k}"] = q[arr_k]
                meta_q[k][kind_pn] = {
                    "slice_idx": q["slice_idx"],
                    "slice_id": q["slice_id"],
                    "patient_id": q["patient_id"],
                    "tau_rcps": q["tau_rcps"],
                }
        np.savez_compressed(qpath, **save_dict)
        qpath.with_suffix(".json").write_text(json.dumps(meta_q, indent=2), encoding="utf-8")
        print(f"[benchmark-modC] Saved direct benchmark qualitative panel to {qpath}", flush=True)


if __name__ == "__main__":
    main()
