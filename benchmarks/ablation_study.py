#!/usr/bin/env python3
"""benchmark Module A: 100% Orthogonal Disentangled Ablation Ladder (5 SHA-256 Seeds).

Isolates every single factor cleanly on `brats_val` and `brats_locked_test` across 7 core conditions
(including unseen high-frequency OOD `poisson_gaussian_level_3` & `speckle_level_2`), storing full
per-patient records and 1 Hz compute/energy telemetry:
  - Post-processing isolation (on Frozen DINOv2): A0_Raw, A1_OOF, A2a_P2, A2b_P3, A2c_P4
  - Geometry & Gate isolation (on A2): B1_Euclidean_LoRA, B2_Rotation_Only, B3_Tangent_Only, B4_Unconditional_Gate
  - Loss isolation (on Proposed geometry): L1_Inv_Only, L2_Inv_Loc, L3_Inv_Loc_Scale, L4a_PertPreserve, L4b_TailNormal
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import _InvGeomExtractor
from benchmarks.common import (
    CONDITIONS_MRI_7_CORE,
    BENCHMARK_SEEDS_5,
    _EuclideanAdapterExtractor,
    evaluate_benchmark_complete,
    fit_bank_and_oof,
    lock_all_thresholds_all,
    pack_samples_with_meta,
    score_split_configurable,
    train_benchmark_adapter,
)
from ig_align.deterministic_degradation import audit_cohort_disjointness
from ig_align.profiler import ComputeEnergyProfiler
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.postprocess import SiteInvariantDegradationDescriptor
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    fit_closed_form_procrustes_so384,
    train_single_loss_cayley_so384,
)


def build_ablation_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    g = cfg["geometric_peft"]
    b_max = float(g["beta_max"])
    t_max = float(g["theta_max"])
    w_pert = float(g.get("lambda_dist_preserve_pert", 2.0))
    w_tn = float(g.get("lambda_tail_normal", 0.0))
    return [
        # 1. Post-processing isolation (Frozen DINOv2)
        {"id": "A0_Frozen_Raw", "group": "postproc", "kind": "frozen", "oof": False, "p2": False, "p3": False, "p4": False},
        {"id": "A1_Frozen_OOF", "group": "postproc", "kind": "frozen", "oof": True, "p2": False, "p3": False, "p4": False},
        {"id": "A2a_Frozen_OOF_P2", "group": "postproc", "kind": "frozen", "oof": True, "p2": True, "p3": False, "p4": False},
        {"id": "A2b_Frozen_OOF_P3", "group": "postproc", "kind": "frozen", "oof": True, "p2": False, "p3": True, "p4": False},
        {"id": "A2c_Frozen_OOF_P4", "group": "postproc", "kind": "frozen", "oof": True, "p2": False, "p3": False, "p4": True},
        # 2. Zero-Manual-Weight Two-Stage Disentangled Ablation Ladder (100% orthogonal!)
        {"id": "B1_Euclidean_LoRA_161K", "group": "two_stage", "kind": "euclidean_lora"},
        {"id": "B2_Legacy_M4E4_PostViT", "group": "two_stage", "kind": "geom", "beta_max": b_max, "theta_max": t_max, "uncond": False, "w_inv": 1.0, "w_loc": 0.8, "w_scale": 1.0, "w_pert": w_pert, "w_tn": w_tn},
        {"id": "B3_TI_db2_Homo_Only", "group": "two_stage", "kind": "two_stage", "use_wavelet": True, "use_nlf": False, "stage2": "none", "uncond": False},
        {"id": "B4_TI_db2_NLF_Only", "group": "two_stage", "kind": "two_stage", "use_wavelet": True, "use_nlf": True, "stage2": "none", "uncond": False},
        {"id": "B5_Procrustes_SO384_Only_NoWavelet", "group": "two_stage", "kind": "two_stage", "use_wavelet": False, "use_nlf": False, "stage2": "procrustes", "uncond": False},
        {"id": "B6_Homo_TI_db2_Plus_Procrustes", "group": "two_stage", "kind": "two_stage", "use_wavelet": True, "use_nlf": False, "stage2": "procrustes", "uncond": False},
        {"id": "B7_NLF_TI_db2_Plus_Cayley_SingleLoss", "group": "two_stage", "kind": "two_stage", "use_wavelet": True, "use_nlf": True, "stage2": "cayley", "uncond": False},
        {"id": "B8_Unconditional_NoFloorGate", "group": "two_stage", "kind": "two_stage", "use_wavelet": True, "use_nlf": True, "stage2": "procrustes", "uncond": True},
        {"id": "B9_NLF_TI_db2_Plus_Procrustes_Proposed", "group": "two_stage", "kind": "two_stage", "use_wavelet": True, "use_nlf": True, "stage2": "procrustes", "uncond": False},
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=BENCHMARK_SEEDS_5)
    ap.add_argument("--groups", nargs="+", default=["postproc", "two_stage"])
    ap.add_argument("--variants", nargs="+", default=None, help="Optional subset of variant IDs to run")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cohorts_raw = load_glioma_cohorts(cfg)
    train_sp = cohorts_raw["train_4211"]
    val_sp = cohorts_raw["brats_val"]
    test_sp = cohorts_raw["brats_locked_test"]
    leakage_audit = audit_cohort_disjointness(
        {"train_4211": train_sp, "brats_val": val_sp, "brats_locked_test": test_sp}
    )

    vit_cfg = cfg["backbone"]
    vit_ext = DinoV2PatchFeatureExtractor(
        model_name=str(vit_cfg["model_name"]),
        resize_to_size=int(vit_cfg["resize_to_size"]),
        l2_normalize=bool(vit_cfg["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=args.device,
    )
    desc_stats = SiteInvariantDegradationDescriptor(
        clip_max=float(cfg["site_invariant_descriptor"]["clip_max"]),
    ).fit(train_sp["imgs"], train_sp["rois"])
    p2s = cfg.get("proposed_two_stage", {})
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s.get("clean_quantile", 0.98))).fit(
        train_sp["imgs"], train_sp["rois"]
    )
    train_ids = [str(r.get("slice_id", str(i))) for i, r in enumerate(train_sp["rows"])]

    specs = [s for s in build_ablation_specs(cfg) if s["group"] in set(args.groups)]
    if args.variants:
        vset = set(args.variants)
        specs = [s for s in specs if s["id"] in vset]
    out_p = Path(args.out)
    if out_p.exists():
        try:
            out_data = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            out_data = None
    else:
        out_data = None
    if out_data is None:
        out_data = {
            "module": "A_orthogonal_ablation_ladder",
            "config": args.config,
            "seeds": args.seeds,
            "leakage_audit": leakage_audit,
            "degradation_digests": {},
            "variants": {},
        }

    # Cache frozen bank/oof per seed across A0..A2c to avoid redundant work
    frozen_cache: dict[int, tuple[Any, Any, dict[str, Any]]] = {}

    for spec in specs:
        vid = spec["id"]
        if vid not in out_data["variants"]:
            out_data["variants"][vid] = {"spec": spec, "runs": {}}
        for seed in args.seeds:
            if str(seed) in out_data["variants"][vid]["runs"]:
                print(f"[benchmark-modA] Skipping completed {vid} seed={seed}", flush=True)
                continue
            t0 = time.perf_counter()
            n_params = 0
            use_oof = bool(spec.get("oof", True))
            use_p2 = bool(spec.get("p2", True))
            use_p3 = bool(spec.get("p3", True))
            use_p4 = bool(spec.get("p4", True))

            if spec["kind"] == "frozen":
                if seed not in frozen_cache:
                    with ComputeEnergyProfiler(device_index=0) as pf:
                        bk, oo = fit_bank_and_oof(vit_ext, train_sp, cfg, seed, args.device)
                    frozen_cache[seed] = (bk, oo, pf.summary())
                bank, oof, fit_prof = frozen_cache[seed]
            elif spec["kind"] == "euclidean_lora":
                with ComputeEnergyProfiler(device_index=0) as pf:
                    ad, n_params = train_benchmark_adapter(
                        vit_ext, desc_stats, train_sp, cfg, seed, args.device, adapter_type="euclidean_lora"
                    )
                    ext = _EuclideanAdapterExtractor(vit_ext, ad)
                    bank, oof = fit_bank_and_oof(ext, train_sp, cfg, seed, args.device)
                fit_prof = pf.summary()
            elif spec["kind"] == "two_stage":
                with ComputeEnergyProfiler(device_index=0) as pf:
                    wav = (
                        TIWaveletShrinkage2D(
                            levels=int(p2s.get("wavelet_levels", 4)),
                            use_nlf=bool(spec["use_nlf"]),
                            learnable=False,
                            n_shifts=int(p2s.get("n_shifts", 4)),
                        ).to(args.device).eval()
                        if spec["use_wavelet"]
                        else None
                    )
                    proc = None
                    cay = None
                    if spec["stage2"] == "procrustes":
                        proc = fit_closed_form_procrustes_so384(
                            vit_ext, cal, wav,
                            train_sp["imgs"], train_sp["rois"], train_ids,
                            deg_kind=str(p2s.get("procrustes_deg_kind", "rician")),
                            deg_level=int(p2s.get("procrustes_deg_level", 3)),
                            seed=int(seed), device=args.device,
                            use_nlf=bool(spec["use_nlf"]),
                            max_slices=int(p2s.get("procrustes_max_slices", 512)),
                        )
                        n_params = int(p2s.get("lie_algebra_dof", 73536))
                    elif spec["stage2"] == "cayley":
                        cay, n_params = train_single_loss_cayley_so384(
                            vit_ext, cal, wav,
                            train_sp["imgs"], train_sp["rois"], train_ids,
                            deg_pool=[("rician", 1), ("rician", 2), ("rician", 3), ("blur", 1)],
                            seed=int(seed), device=args.device,
                            use_nlf=bool(spec["use_nlf"]),
                        )
                    ext = TwoStageWaveletSO384Extractor(
                        vit_ext, cal, wav,
                        use_nlf=bool(spec["use_nlf"]),
                        cayley=cay, procrustes=proc,
                        unconditional_gate=bool(spec["uncond"]),
                        device=args.device,
                    )
                    bank, oof = fit_bank_and_oof(ext, train_sp, cfg, seed, args.device)
                fit_prof = pf.summary()
            else:
                with ComputeEnergyProfiler(device_index=0) as pf:
                    ad, n_params = train_benchmark_adapter(
                        vit_ext, desc_stats, train_sp, cfg, seed, args.device,
                        adapter_type="geometric",
                        beta_max=spec["beta_max"],
                        theta_max=spec["theta_max"],
                        unconditional_gate=bool(spec["uncond"]),
                        lambda_inv=spec["w_inv"],
                        lambda_loc=spec["w_loc"],
                        lambda_scale=spec["w_scale"],
                        lambda_dist_preserve_pert=spec["w_pert"],
                        lambda_tail_normal=spec["w_tn"],
                    )
                    ext = _InvGeomExtractor(vit_ext, ad, desc_stats)
                    bank, oof = fit_bank_and_oof(ext, train_sp, cfg, seed, args.device)
                fit_prof = pf.summary()

            val_clean_out = score_split_configurable(
                bank, oof, val_sp, CONDITIONS_MRI_7_CORE[0], cfg, seed, args.device,
                use_oof=use_oof, use_p2=use_p2, use_p3=use_p3, use_p4=use_p4,
            )
            val_det_s = pack_samples_with_meta(val_sp, val_clean_out["det_maps"])
            val_seg_s = pack_samples_with_meta(val_sp, val_clean_out["seg_maps"])
            thrs = lock_all_thresholds_all(val_det_s, val_seg_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))

            rec: dict[str, Any] = {
                "trainable_params": int(n_params),
                "fit_profile": fit_prof,
                "thresholds": thrs,
                "brats_locked_test": {"metrics": {}, "per_patient": {}},
            }

            for cond in CONDITIONS_MRI_7_CORE:
                cname = cond["name"]
                with ComputeEnergyProfiler(device_index=0) as pi:
                    sc_out = score_split_configurable(
                        bank, oof, test_sp, cond, cfg, seed, args.device,
                        use_oof=use_oof, use_p2=use_p2, use_p3=use_p3, use_p4=use_p4,
                    )
                inf_prof = pi.summary(n_slices=len(test_sp["imgs"]))
                out_data["degradation_digests"][f"brats_locked_test::{cname}::s{seed}"] = sc_out["deg_sha256"]
                det_s = pack_samples_with_meta(test_sp, sc_out["det_maps"])
                seg_s = pack_samples_with_meta(test_sp, sc_out["seg_maps"])
                met, pp = evaluate_benchmark_complete(
                    det_s, seg_s, val_det_s, thrs,
                    compute_aupro_flag=(cname in ("clean", "rician_level_3", "poisson_gaussian_level_3")),
                    compute_3d_flag=False,
                    ms_per_slice=inf_prof["ms_per_slice"],
                    peak_vram_mb=inf_prof["peak_vram_mb"],
                    energy_profile=inf_prof,
                )
                rec["brats_locked_test"]["metrics"][cname] = met
                rec["brats_locked_test"]["per_patient"][cname] = pp
                print(
                    f"[benchmark-modA] {vid:25s} s={seed} | {cname:24s} | "
                    f"AUPRC={met['pixel_level_auprc']:.4f} DSC={met['blind_threshold_dsc']:.4f} "
                    f"RCPS_F1={met['rcps_wsr_b1_lesion_f1']:.4f} RCPS_FP={met['rcps_wsr_b1_fp_per_slice']:.3f} "
                    f"W1={met['w1_neg_patient_max']:.3f}",
                    flush=True,
                )

            rec["elapsed_sec"] = float(time.perf_counter() - t0)
            out_data["variants"][vid]["runs"][str(seed)] = rec

            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
            print(f"[benchmark-modA] Flushed {out_p} after {vid} seed={seed}", flush=True)


if __name__ == "__main__":
    main()
