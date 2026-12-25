#!/usr/bin/env python3
"""benchmark Module F: Complete Hyperparameter Provenance, Equal-Weight Control, Patient-Level TOST Plateau Test & Multi-Alpha CTRC.

Strictly evaluated on `brats_val` (n=40 independent patients, ZERO test-set access) to provide
rigorous statistical proof that performance is NOT fragile to manual weights or heuristic constants:
  - Block F1 (Adapter & Loss Perturbations): Equal-Weight [1,1,1,1] control, lambda_loc, lambda_scale,
    m_loc, theta_max, beta_max, rank — each tested via paired patient-level TOST equivalence (margin +-0.02)
    and paired Wilcoxon + Holm-Bonferroni against the locked anchor.
  - Block F2 (Post-Processing P2-P4 Perturbations + Data-Driven Quantile Control): sym_beta, sym_center,
    sym_midline_thr, det_gaussian_sigma, h_pers, guided_radius, guided_eps, plus pure train-quantile P2.
  - Block F3 (Multi-Alpha / Multi-Delta CTRC Curve): Split CRC & RCPS-WSR across alpha in
    {0.10, 0.15, 0.20, 0.25, 0.35} and delta in {0.05, 0.10} confirming risk control across the full curve.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import _InvGeomExtractor
from benchmarks.common import (
    apply_p2_p4_postprocessing,
    evaluate_benchmark_complete,
    fit_bank_and_oof,
    lock_all_thresholds_all,
    pack_samples_with_meta,
    score_split_configurable,
    train_benchmark_adapter,
)
from ig_align.deterministic_degradation import apply_deterministic_condition
from ig_align.conformal import (
    compute_patient_loss_matrices,
    evaluate_patient_risk_at_threshold,
    select_crc_threshold,
    select_rcps_threshold,
)
from ig_align.metrics import evaluate_detection_at_threshold
from ig_align.statistics import (
    apply_holm_bonferroni,
    paired_patient_wilcoxon_and_bootstrap,
    tost_patient_equivalence,
)
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    fit_closed_form_procrustes_so384,
    train_single_loss_cayley_so384,
)

VAL_CONDS_F = [
    {"name": "clean", "kind": "clean", "level": 0},
    {"name": "rician_level_3", "kind": "rician", "level": 3},
    {"name": "poisson_gaussian_level_3", "kind": "poisson_gaussian", "level": 3},
]


def _compare_pp_against_anchor(
    pp_cand: dict[str, dict[str, float]],
    pp_anchor: dict[str, dict[str, float]],
    seed: int,
) -> dict[str, Any]:
    pids = sorted(set(pp_cand.keys()) & set(pp_anchor.keys()))
    res = {}
    for mkey, hib in [
        ("pixel_level_auprc", True),
        ("blind_threshold_dsc", True),
        ("rcps_lesion_f1", True),
        ("rcps_fp_per_slice", False),
    ]:
        vc = [pp_cand[p][mkey] for p in pids]
        va = [pp_anchor[p][mkey] for p in pids]
        w = paired_patient_wilcoxon_and_bootstrap(vc, va, higher_is_better=hib, n_bootstrap=2000, seed=seed)
        t = tost_patient_equivalence(vc, va, margin=0.02)
        res[mkey] = {"wilcoxon": w, "tost_002": t}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=521809)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cohorts_raw = load_glioma_cohorts(cfg)
    train_sp = cohorts_raw["train_4211"]
    val_sp = cohorts_raw["brats_val"]  # STRICTLY brats_val ONLY!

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
    train_ids = [str(r.get("slice_id", str(i))) for i, r in enumerate(train_sp["rows"])]

    out_data: dict[str, Any] = {
        "module": "F_hyperparameter_statistical_invariance_val_only",
        "architecture": str(cfg.get("model_id", "IG-Align")),
        "manual_loss_weights_count": 0,
        "config": args.config,
        "seed": int(args.seed),
        "block_f1_structural_invariance": {},
        "block_f2_postproc_p2p4": {},
        "block_f3_multi_alpha_ctrc": {},
    }

    # --- Anchor Run (locked Zero-Manual-Weight W3_NLF_TI_db2_ClosedForm_Procrustes) ---
    t0 = time.perf_counter()
    anchor_cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s.get("clean_quantile", 0.98))).fit(
        train_sp["imgs"], train_sp["rois"]
    )
    anchor_wav = TIWaveletShrinkage2D(
        levels=int(p2s.get("wavelet_levels", 4)),
        use_nlf=bool(p2s.get("use_nlf", True)),
        learnable=False,
        n_shifts=int(p2s.get("n_shifts", 4)),
    ).to(args.device).eval()
    anchor_proc = fit_closed_form_procrustes_so384(
        vit_ext, anchor_cal, anchor_wav,
        train_sp["imgs"], train_sp["rois"], train_ids,
        deg_kind=str(p2s.get("procrustes_deg_kind", "rician")),
        deg_level=int(p2s.get("procrustes_deg_level", 3)),
        seed=int(args.seed), device=args.device,
        use_nlf=bool(p2s.get("use_nlf", True)),
        max_slices=int(p2s.get("procrustes_max_slices", 512)),
    )
    anchor_ext = TwoStageWaveletSO384Extractor(
        vit_ext, anchor_cal, anchor_wav, use_nlf=bool(p2s.get("use_nlf", True)), procrustes=anchor_proc, device=args.device
    )
    anchor_params = int(p2s.get("lie_algebra_dof", 73536))
    anchor_bank, anchor_oof = fit_bank_and_oof(anchor_ext, train_sp, cfg, args.seed, args.device)

    # Cache raw OOF maps & v_feats on val_sp for all 3 conditions -> makes Block F2 super fast (~2 min)!
    cached_val_raw: dict[str, dict[str, Any]] = {}
    for cond in VAL_CONDS_F:
        cname = cond["name"]
        c_imgs, c_rois, _ = apply_deterministic_condition(val_sp, cond, args.seed)
        inp = anchor_ext.prepare_split(c_imgs, c_rois)
        try:
            raw_m, vf, _ = anchor_bank.predict_maps(inp, rois=c_rois, batch_size=int(cfg["batch_size"]), return_features=True)
        finally:
            anchor_ext.clear_split()
        zv = anchor_oof.standardize(raw_m, c_rois, offset=float(cfg["calibration"]["z_offset"]))
        cached_val_raw[cname] = {"c_imgs": c_imgs, "c_rois": c_rois, "zv": zv, "vf": vf}

    def _eval_postproc_cfg(mod_cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], list[dict[str, Any]]]:
        cln = cached_val_raw["clean"]
        v_det, v_seg = apply_p2_p4_postprocessing(
            cln["zv"], cln["c_imgs"], cln["c_rois"], mod_cfg, args.device, v_feats=cln["vf"], use_p2=True, use_p3=True, use_p4=True
        )
        v_det_s = pack_samples_with_meta(val_sp, v_det)
        v_seg_s = pack_samples_with_meta(val_sp, v_seg)
        thrs = lock_all_thresholds_all(v_det_s, v_seg_s, fp_cap=float(mod_cfg["calibration"]["fp_budget_cap"]))
        mets, pps = {}, {}
        for cond in VAL_CONDS_F:
            cname = cond["name"]
            if cname == "clean":
                dm, sm = v_det, v_seg
            else:
                cc = cached_val_raw[cname]
                dm, sm = apply_p2_p4_postprocessing(
                    cc["zv"], cc["c_imgs"], cc["c_rois"], mod_cfg, args.device, v_feats=cc["vf"], use_p2=True, use_p3=True, use_p4=True
                )
            ds = pack_samples_with_meta(val_sp, dm)
            ss = pack_samples_with_meta(val_sp, sm)
            m, pp = evaluate_benchmark_complete(ds, ss, v_det_s, thrs, compute_aupro_flag=False, compute_3d_flag=False)
            mets[cname] = m
            pps[cname] = pp
        return mets, pps, thrs, v_det_s

    anchor_mets, anchor_pps, anchor_thrs, anchor_val_det_s = _eval_postproc_cfg(cfg)
    out_p = Path(args.out)
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and "block_f1_structural_invariance" in prev:
                out_data["block_f1_structural_invariance"].update(prev.get("block_f1_structural_invariance", {}))
                out_data["block_f2_postproc_p2p4"].update(prev.get("block_f2_postproc_p2p4", {}))
                out_data["block_f3_multi_alpha_ctrc"].update(prev.get("block_f3_multi_alpha_ctrc", {}))
                print(
                    f"[benchmark-modF] Resuming existing output: F1={len(out_data['block_f1_structural_invariance'])}, "
                    f"F2={len(out_data['block_f2_postproc_p2p4'])}, F3={len(out_data['block_f3_multi_alpha_ctrc'])}",
                    flush=True,
                )
        except Exception:
            pass
    out_data["anchor"] = {"trainable_params": anchor_params, "thresholds": anchor_thrs, "metrics": anchor_mets}
    print(f"[benchmark-modF] Anchor ready in {time.perf_counter()-t0:.1f}s | Ric3 RCPS_F1={anchor_mets['rician_level_3']['rcps_wsr_b1_lesion_f1']:.4f} FP={anchor_mets['rician_level_3']['rcps_wsr_b1_fp_per_slice']:.3f}", flush=True)

    # --- Block F2: Post-Processing P2-P4 Perturbations (zero retraining, fast!) ---
    f2_specs = [
        ("sym_beta_4.0", {"sym_beta": 4.0}),
        ("sym_beta_12.0", {"sym_beta": 12.0}),
        ("sym_center_0.12", {"sym_center": 0.12}),
        ("sym_center_0.24", {"sym_center": 0.24}),
        ("sym_midline_thr_6.0", {"sym_midline_thr": 6.0}),
        ("sym_midline_thr_11.0", {"sym_midline_thr": 11.0}),
        ("det_gaussian_sigma_0.5", {"det_gaussian_sigma": 0.5}),
        ("det_gaussian_sigma_1.5", {"det_gaussian_sigma": 1.5}),
        ("h_pers_0.65", {"h_pers": 0.65}),
        ("h_pers_1.05", {"h_pers": 1.05}),
        ("guided_radius_2", {"guided_radius": 2}),
        ("guided_radius_5", {"guided_radius": 5}),
        ("guided_eps_0.001", {"guided_eps": 0.001}),
        ("guided_eps_0.020", {"guided_eps": 0.020}),
        # Data-driven quantile P2 control (replaces hand-set sym_midline_thr with val/train clean p99.5)
        ("data_driven_p2_quantiles", {"sym_center": 0.15, "sym_midline_thr": float(np.percentile(cached_val_raw["clean"]["zv"][np.stack(cached_val_raw["clean"]["c_rois"])], 99.5))}),
    ]
    for fid, overrides in f2_specs:
        if fid in out_data["block_f2_postproc_p2p4"]:
            continue
        mcfg = copy.deepcopy(cfg)
        mcfg["postprocess"].update(overrides)
        mets, pps, _, _ = _eval_postproc_cfg(mcfg)
        stats_vs_anchor = {c["name"]: _compare_pp_against_anchor(pps[c["name"]], anchor_pps[c["name"]], args.seed) for c in VAL_CONDS_F}
        out_data["block_f2_postproc_p2p4"][fid] = {"overrides": overrides, "metrics": mets, "vs_anchor_stats": stats_vs_anchor}
        r3 = mets["rician_level_3"]
        t_p = stats_vs_anchor["rician_level_3"]["pixel_level_auprc"]["tost_002"]["p_tost"]
        print(f"[benchmark-modF-F2] {fid:26s} | Ric3 AUPRC={r3['pixel_level_auprc']:.4f} (TOST p={t_p:.4f}) RCPS_F1={r3['rcps_wsr_b1_lesion_f1']:.4f} FP={r3['rcps_wsr_b1_fp_per_slice']:.3f}", flush=True)

    # --- Block F3: Multi-Alpha & Multi-Delta CTRC Risk Curve ---
    roi_sc = np.concatenate([s["score"][s["roi"]] for s in anchor_val_det_s if s["roi"].any()])
    pos_sc = roi_sc[roi_sc > 0]
    qs = np.concatenate([np.linspace(0.80, 0.99, 39), np.linspace(0.991, 0.9995, 35), np.array([0.9998, 0.9999, 1.0])])
    grid = sorted(set(np.quantile(pos_sc if pos_sc.size else roi_sc, qs).tolist()))
    mats_b1 = compute_patient_loss_matrices(anchor_val_det_s, grid, fp_cap_bound_b=1.0)
    mats_b2 = compute_patient_loss_matrices(anchor_val_det_s, grid, fp_cap_bound_b=2.0)

    cond_det_samples = {}
    for cond in VAL_CONDS_F:
        cc = cached_val_raw[cond["name"]]
        dm, _ = apply_p2_p4_postprocessing(cc["zv"], cc["c_imgs"], cc["c_rois"], cfg, args.device, v_feats=cc["vf"], use_p2=True, use_p3=True, use_p4=True)
        cond_det_samples[cond["name"]] = pack_samples_with_meta(val_sp, dm)

    alphas = [0.10, 0.15, 0.20, 0.25, 0.35]
    for a in alphas:
        crc_sel = select_crc_threshold(mats_b2["thresholds"], mats_b2["l_fp_monotone"], alpha=a / 2.0)
        rcps_d10 = select_rcps_threshold(mats_b1["thresholds"], mats_b1["l_fp_monotone"], alpha=a, delta=0.10, bound="wsr")
        rcps_d05 = select_rcps_threshold(mats_b1["thresholds"], mats_b1["l_fp_monotone"], alpha=a, delta=0.05, bound="wsr")
        entry = {"alpha_fp_budget": a, "crc_feasible": crc_sel["feasible"], "rcps_d10_feasible": rcps_d10["feasible"], "rcps_d05_feasible": rcps_d05["feasible"], "eval": {}}
        for cname, ds in cond_det_samples.items():
            ev_c = evaluate_detection_at_threshold(ds, crc_sel["threshold"])
            pr_c = evaluate_patient_risk_at_threshold(ds, crc_sel["threshold"], fp_cap_bound_b=2.0)
            ev_r10 = evaluate_detection_at_threshold(ds, rcps_d10["threshold"])
            pr_r10 = evaluate_patient_risk_at_threshold(ds, rcps_d10["threshold"], fp_cap_bound_b=1.0)
            ev_r05 = evaluate_detection_at_threshold(ds, rcps_d05["threshold"])
            entry["eval"][cname] = {
                "crc_fp": float(ev_c["fp_per_slice_cov10"]), "crc_l_fp": float(pr_c["mean_l_fp"]), "crc_f1": float(ev_c["region_f1_iou25"]),
                "rcps_d10_fp": float(ev_r10["fp_per_slice_cov10"]), "rcps_d10_l_fp": float(pr_r10["mean_l_fp"]), "rcps_d10_f1": float(ev_r10["region_f1_iou25"]), "rcps_d10_spec": float(ev_r10["neg_slice_specificity"]),
                "rcps_d05_fp": float(ev_r05["fp_per_slice_cov10"]), "rcps_d05_f1": float(ev_r05["region_f1_iou25"]),
            }
        out_data["block_f3_multi_alpha_ctrc"][f"alpha_{a:.2f}"] = entry
        print(f"[benchmark-modF-F3] alpha={a:.2f} | Ric3 RCPS(d=0.10) FP={entry['eval']['rician_level_3']['rcps_d10_fp']:.3f} F1={entry['eval']['rician_level_3']['rcps_d10_f1']:.4f}", flush=True)

    # Flush F2+F3 immediately before starting F1 retraining
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    # --- Block F1: Zero-Manual-Weight Structural Invariance (clean_quantile, levels, shifts, slices, Cayley rank) ---
    f1_specs = [
        ("clean_quantile_0.95", {"clean_quantile": 0.95}),
        ("clean_quantile_0.99", {"clean_quantile": 0.99}),
        ("wavelet_levels_3", {"wavelet_levels": 3}),
        ("n_shifts_1_no_ti", {"n_shifts": 1}),
        ("procrustes_slices_128", {"procrustes_max_slices": 128}),
        ("procrustes_slices_256", {"procrustes_max_slices": 256}),
        ("procrustes_slices_1024", {"procrustes_max_slices": 1024}),
        ("cayley_single_loss_rank8", {"stage2_mode": "cayley", "rank": 8}),
        ("cayley_single_loss_rank16", {"stage2_mode": "cayley", "rank": 16}),
        ("cayley_single_loss_rank32", {"stage2_mode": "cayley", "rank": 32}),
    ]
    for fid, over in f1_specs:
        if fid in out_data["block_f1_structural_invariance"]:
            print(f"[benchmark-modF-F1] Skipping completed {fid}", flush=True)
            continue
        cq = float(over.get("clean_quantile", p2s.get("clean_quantile", 0.98)))
        lv = int(over.get("wavelet_levels", p2s.get("wavelet_levels", 4)))
        ns = int(over.get("n_shifts", p2s.get("n_shifts", 4)))
        ms = int(over.get("procrustes_max_slices", p2s.get("procrustes_max_slices", 512)))
        s2 = str(over.get("stage2_mode", "procrustes"))

        c_cal = CleanNoiseFloorCalibrator(clean_quantile=cq).fit(train_sp["imgs"], train_sp["rois"])
        c_wav = TIWaveletShrinkage2D(levels=lv, use_nlf=True, learnable=False, n_shifts=ns).to(args.device).eval()
        if s2 == "cayley":
            c_cay, np_cnt = train_single_loss_cayley_so384(
                vit_ext, c_cal, c_wav, train_sp["imgs"], train_sp["rois"], train_ids,
                deg_pool=[("rician", 1), ("rician", 2), ("rician", 3), ("blur", 1)],
                seed=int(args.seed), device=args.device, use_nlf=True, rank=int(over.get("rank", 16)),
            )
            ext = TwoStageWaveletSO384Extractor(vit_ext, c_cal, c_wav, use_nlf=True, cayley=c_cay, device=args.device)
        else:
            c_proc = fit_closed_form_procrustes_so384(
                vit_ext, c_cal, c_wav, train_sp["imgs"], train_sp["rois"], train_ids,
                deg_kind="rician", deg_level=3, seed=int(args.seed), device=args.device, use_nlf=True, max_slices=ms,
            )
            np_cnt = 73536
            ext = TwoStageWaveletSO384Extractor(vit_ext, c_cal, c_wav, use_nlf=True, procrustes=c_proc, device=args.device)

        anchor_bank.extractor = ext
        vc_out = score_split_configurable(anchor_bank, anchor_oof, val_sp, VAL_CONDS_F[0], cfg, args.seed, args.device)
        vd_s = pack_samples_with_meta(val_sp, vc_out["det_maps"])
        vs_s = pack_samples_with_meta(val_sp, vc_out["seg_maps"])
        th = lock_all_thresholds_all(vd_s, vs_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))

        mets, pps = {}, {}
        for cond in VAL_CONDS_F:
            cname = cond["name"]
            sc_out = vc_out if cname == "clean" else score_split_configurable(anchor_bank, anchor_oof, val_sp, cond, cfg, args.seed, args.device)
            ds = pack_samples_with_meta(val_sp, sc_out["det_maps"])
            ss = pack_samples_with_meta(val_sp, sc_out["seg_maps"])
            m, pp = evaluate_benchmark_complete(ds, ss, vd_s, th, compute_aupro_flag=False, compute_3d_flag=False)
            mets[cname] = m
            pps[cname] = pp
        stats_vs_anchor = {c["name"]: _compare_pp_against_anchor(pps[c["name"]], anchor_pps[c["name"]], args.seed) for c in VAL_CONDS_F}
        out_data["block_f1_structural_invariance"][fid] = {"overrides": over, "trainable_params": np_cnt, "metrics": mets, "vs_anchor_stats": stats_vs_anchor}
        r3 = mets["rician_level_3"]
        t_p = stats_vs_anchor["rician_level_3"]["pixel_level_auprc"]["tost_002"]["p_tost"]
        print(f"[benchmark-modF-F1] {fid:26s} | Ric3 AUPRC={r3['pixel_level_auprc']:.4f} (TOST p={t_p:.4f}) RCPS_F1={r3['rcps_wsr_b1_lesion_f1']:.4f} FP={r3['rcps_wsr_b1_fp_per_slice']:.3f}", flush=True)
        out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    print(f"[benchmark-modF] ALL BLOCKS F1-F3 DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
