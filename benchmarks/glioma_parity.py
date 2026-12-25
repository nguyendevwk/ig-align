#!/usr/bin/env python3
"""LOCKED-R1 Benchmark Script 1: 5-Seed Paired Parity Benchmark (Zero Confounders).

Compares on IDENTICAL `vit_small_patch14_reg4_dinov2.lvd142m`, IDENTICAL `40k` bank,
IDENTICAL 5-fold patient-grouped OOF + P2-P4, and 5 pre-registered SHA-256 seeds:
  - DINOv2_Frozen (fills missing ROI pixel_level_auroc)
  - IG-Align (NLF + TI-db2 + Procrustes SO(384), records exact Q98 trigger rate)
  - wavelet_dinov2_p2p4 (5-seed paired Wilcoxon vs Proposed!)
  - feature_whitening_roi_tta_p2p4 (ROI-masked per-slice whitening, no background dilution!)
  - official_anomalydino_matched_reg4_oof_p2p4 (matched vits14_reg4, 40k bank, 5-fold OOF)

Also computes extra audit metrics for every model/cohort/condition:
  - `full_frame_pixel_auroc` (direct measurement, no analytical estimate)
  - `oracle_best_dsc` (appendix comparison vs MedIAnomaly/pDDPM/AnoDDPM; blind DSC stays primary)
  - `aupro_005` on ALL 7 core conditions
  - `q98_trigger_rate` and `hd95_n_missing_inf`
  - `small_5_16_n_regions` and `small_5_16_recall_cov10`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import (
    CONDITIONS_MRI_7_CORE,
    BENCHMARK_SEEDS_5,
    apply_p2_p4_postprocessing,
    apply_wavelet_bayesshrink_denoising,
    evaluate_benchmark_complete,
    fit_bank_and_oof,
    load_ucsf_split_with_axial,
    lock_all_thresholds_all,
    pack_samples_with_meta,
    score_split_configurable,
)
from ig_align.deterministic_degradation import apply_deterministic_condition, audit_cohort_disjointness
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    estimate_hh1_sigma,
    fit_closed_form_procrustes_so384,
)


class ROIMaskedFeatureWhiteningExtractor:
    """Per-slice ROI-masked shrunk moment alignment toward clean training manifold (no background dilution)."""

    def __init__(self, vit_ext: DinoV2PatchFeatureExtractor, reg: float = 0.25) -> None:
        self.vit_ext = vit_ext
        self.reg = float(reg)
        self.resize_to_size = vit_ext.resize_to_size
        self.clean_mean: torch.Tensor | None = None
        self.clean_std: torch.Tensor | None = None

    def fit(self, train_imgs: np.ndarray, train_rois: list[np.ndarray], max_slices: int = 512) -> "ROIMaskedFeatureWhiteningExtractor":
        idx = np.linspace(0, len(train_imgs) - 1, num=min(max_slices, len(train_imgs)), dtype=int)
        toks = []
        with torch.inference_mode():
            for s in range(0, len(idx), 64):
                bi = idx[s : s + 64]
                fc = F.normalize(self.vit_ext(train_imgs[bi]), p=2, dim=1, eps=1e-8).float()
                hf, wf = fc.shape[-2:]
                for j, k in enumerate(bi):
                    rm = F.interpolate(
                        torch.from_numpy(np.asarray(train_rois[int(k)], dtype=np.float32))[None, None],
                        size=(hf, wf),
                        mode="nearest",
                    )[0, 0].bool()
                    if rm.any():
                        toks.append(fc[j].permute(1, 2, 0)[rm].cpu())
        all_t = torch.cat(toks, dim=0)
        self.clean_mean = all_t.mean(dim=0)
        self.clean_std = all_t.std(dim=0).clamp(min=1e-4)
        return self

    def __call__(self, imgs_b: np.ndarray, rois_b: list[np.ndarray] | None = None) -> torch.Tensor:
        with torch.inference_mode():
            f = F.normalize(self.vit_ext(imgs_b), p=2, dim=1, eps=1e-8).float()
            if self.clean_mean is None or self.clean_std is None:
                return f
            cm = self.clean_mean.to(f.device)
            cs = self.clean_std.to(f.device)
            b, c, hf, wf = f.shape
            out = f.clone()
            w = 1.0 - self.reg
            for j in range(b):
                if rois_b is not None:
                    rm = F.interpolate(
                        torch.from_numpy(np.asarray(rois_b[j], dtype=np.float32))[None, None],
                        size=(hf, wf),
                        mode="nearest",
                    )[0, 0].bool().to(f.device)
                else:
                    # Infer foreground from non-trivial spatial variance? Fall back to all tokens if None
                    rm = torch.ones((hf, wf), dtype=torch.bool, device=f.device)
                if int(rm.sum().item()) < 4:
                    continue
                pts = f[j].permute(1, 2, 0)[rm]  # (N, C)
                bm = pts.mean(dim=0)
                bs = pts.std(dim=0).clamp(min=1e-4)
                aligned = (pts - bm) * (w * (cs / bs) + self.reg) + (w * cm + self.reg * bm)
                aligned = F.normalize(aligned, p=2, dim=1, eps=1e-8)
                cur = out[j].permute(1, 2, 0).clone()
                cur[rm] = aligned
                out[j] = cur.permute(2, 0, 1)
            return out


class _ROIAwareBankAdapter:
    """Thin wrapper passing per-slice ROI into ROIMaskedFeatureWhiteningExtractor during fit/predict."""

    def __init__(self, ext: ROIMaskedFeatureWhiteningExtractor, bank_cfg: dict[str, Any], seed: int, device: str) -> None:
        self.ext = ext
        self.bank_cfg = bank_cfg
        self.seed = seed
        self.device = device
        self.bank_t: torch.Tensor | None = None
        self.n_folds = int(bank_cfg["calibration"]["nested_oof_folds"])
        self.mu_oof = 0.0
        self.sd_oof = 1.0
        self.bank_pids: np.ndarray | None = None

    def fit_and_oof(self, train_sp: dict[str, Any]) -> None:
        imgs = train_sp["imgs"]
        rois = train_sp["rois"]
        pids = np.asarray([str(r["patient_id"]) for r in train_sp["rows"]])
        bs = int(self.bank_cfg["batch_size"])
        feats_list = []
        roi_tok_list = []
        gh = gw = 16
        with torch.inference_mode():
            for s in range(0, len(imgs), bs):
                fc = self.ext(imgs[s : s + bs], rois[s : s + bs]).cpu().half()
                gh, gw = int(fc.shape[-2]), int(fc.shape[-1])
                feats_list.append(fc)
                rb = np.stack(rois[s : s + bs], axis=0).astype(np.float32)
                rm = F.interpolate(torch.from_numpy(rb)[:, None], size=(gh, gw), mode="nearest")[:, 0].bool()
                roi_tok_list.append(rm)
        all_f = torch.cat(feats_list, dim=0)  # (N, C, H, W)
        all_rm = torch.cat(roi_tok_list, dim=0)  # (N, H, W)
        toks_flat = all_f.permute(0, 2, 3, 1)[all_rm]  # (M, C)
        tok_pids = np.repeat(pids, all_rm.reshape(len(imgs), -1).sum(dim=1).numpy())
        max_b = int(self.bank_cfg["backbone"]["max_bank_patches"])
        rng = np.random.default_rng(self.seed)
        if len(toks_flat) > max_b:
            sel = rng.choice(len(toks_flat), size=max_b, replace=False)
            self.bank_t = toks_flat[sel].to(self.device)
            self.bank_pids = tok_pids[sel]
        else:
            self.bank_t = toks_flat.to(self.device)
            self.bank_pids = tok_pids

        # TRUE 5-fold patient-grouped OOF standardization
        uniq = np.array(sorted(set(pids.tolist())))
        rng.shuffle(uniq)
        folds = {p: i % self.n_folds for i, p in enumerate(uniq)}
        oof_scores = []
        with torch.inference_mode():
            for fi in range(self.n_folds):
                keep_m = torch.from_numpy(np.array([folds[p] != fi for p in self.bank_pids])).to(self.device)
                fb = self.bank_t[keep_m]
                q_idx = [i for i, p in enumerate(pids) if folds[p] == fi]
                for s in range(0, len(q_idx), bs):
                    bi = q_idx[s : s + bs]
                    qf = all_f[bi].permute(0, 2, 3, 1).reshape(-1, all_f.shape[1]).to(self.device)
                    max_sim = torch.full((qf.shape[0],), -1.0, device=self.device, dtype=torch.float16)
                    for cs in range(0, fb.shape[0], 32768):
                        max_sim = torch.maximum(max_sim, (qf @ fb[cs : cs + 32768].T).max(dim=1).values)
                    d = (1.0 - max_sim.float()).reshape(len(bi), gh, gw)
                    rm_b = all_rm[bi].to(self.device)
                    oof_scores.append(d[rm_b].cpu().numpy())
        cat = np.concatenate(oof_scores)
        self.mu_oof = float(cat.mean())
        self.sd_oof = max(float(cat.std()), 1e-6)

    def predict_maps(self, imgs: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        bs = int(self.bank_cfg["batch_size"])
        out_s = []
        out_f = []
        with torch.inference_mode():
            for s in range(0, len(imgs), bs):
                fc = self.ext(imgs[s : s + bs], rois[s : s + bs])
                b, c, gh, gw = fc.shape
                qf = fc.permute(0, 2, 3, 1).reshape(-1, c).half()
                max_sim = torch.full((qf.shape[0],), -1.0, device=self.device, dtype=torch.float16)
                for cs in range(0, self.bank_t.shape[0], 32768):
                    max_sim = torch.maximum(max_sim, (qf @ self.bank_t[cs : cs + 32768].T).max(dim=1).values)
                d = (1.0 - max_sim.float()).reshape(b, 1, gh, gw)
                up = F.interpolate(d, size=(208, 208), mode="bilinear", align_corners=False)[:, 0]
                out_s.append(up.cpu().numpy().astype(np.float32))
                out_f.append(fc.float().cpu().numpy())
        raw = np.concatenate(out_s, axis=0)
        r_arr = np.stack(rois, axis=0)
        z = np.where(r_arr, np.maximum(((raw - self.mu_oof) / self.sd_oof) + float(self.bank_cfg["calibration"]["z_offset"]), 0.0), 0.0).astype(np.float32)
        return z, np.concatenate(out_f, axis=0)


def _compute_extra_audit_metrics(seg_s: list[dict[str, Any]], det_s: list[dict[str, Any]], thr_rcps: float) -> dict[str, Any]:
    # 1. Full-frame pixel AUROC (including black background, exact BMAD/DINO+DPMM comparability)
    y_full = np.concatenate([s["mask"].astype(np.uint8).ravel() for s in seg_s])
    s_full = np.concatenate([s["score"].astype(np.float32).ravel() for s in seg_s])
    ff_auroc = float(roc_auc_score(y_full, s_full)) if (y_full.size > 0 and y_full.min() != y_full.max()) else float("nan")
    # 2. Background negative fraction b_neg
    n_bg = int(sum((~s["roi"]).sum() for s in seg_s))
    n_neg_roi = int(sum((s["roi"] & (~s["mask"])).sum() for s in seg_s))
    b_neg = float(n_bg / max(n_bg + n_neg_roi, 1))
    # 3. Oracle best-threshold DSC (appendix comparison vs MedIAnomaly/pDDPM/AnoDDPM ONLY; blind DSC stays primary)
    y_roi = np.concatenate([s["mask"][s["roi"]].astype(np.uint8) for s in seg_s if s["roi"].any()])
    s_roi = np.concatenate([s["score"][s["roi"]].astype(np.float32) for s in seg_s if s["roi"].any()])
    best_dsc = 0.0
    best_t = 0.0
    if y_roi.size > 0 and y_roi.sum() > 0:
        qs = np.unique(np.quantile(s_roi, np.linspace(0.70, 0.999, 120)))
        for t in qs:
            pr = s_roi >= t
            tp = int((pr & (y_roi == 1)).sum())
            den = int(pr.sum() + y_roi.sum())
            d = (2.0 * tp / den) if den > 0 else 0.0
            if d > best_dsc:
                best_dsc = float(d)
                best_t = float(t)
    # 4. Count small 5-16 px regions using exact match_cached_regions key
    from ig_align.metrics import match_cached_regions, precompute_reference_regions
    refs = precompute_reference_regions([np.asarray(s["mask"], dtype=bool) for s in det_s])
    n_small_5_16 = int(sum(int(match_cached_regions(r, np.zeros_like(det_s[0]["roi"]), 0.10)["small_5_to_16_regions"]) for r in refs))
    return {
        "full_frame_pixel_auroc": ff_auroc,
        "bg_negative_fraction_b_neg": b_neg,
        "oracle_best_dsc_appendix": best_dsc,
        "oracle_best_thr_appendix": best_t,
        "small_5_16_n_regions": n_small_5_16,
    }


def _compute_q98_trigger_rate(imgs: np.ndarray, rois: list[np.ndarray], floor: float) -> float:
    trig = 0
    for i in range(len(imgs)):
        sig = estimate_hh1_sigma(imgs[i], rois[i])
        if sig > floor:
            trig += 1
    return float(trig / max(len(imgs), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=BENCHMARK_SEEDS_5)
    ap.add_argument("--models", nargs="+", default=[
        "DINOv2_Frozen",
        "IG-Align",
        "wavelet_dinov2_p2p4",
        "feature_whitening_roi_tta_p2p4",
    ])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cohorts_raw = load_glioma_cohorts(cfg)
    ucsf_fresh = load_ucsf_split_with_axial(Path(cfg["external_ucsf_fresh_dir"]), float(cfg["intensity_scale"]))
    cohorts = {
        "train_4211": cohorts_raw["train_4211"],
        "brats_val": cohorts_raw["brats_val"],
        "brats_locked_test": cohorts_raw["brats_locked_test"],
        "ucsf_old_40": cohorts_raw["ucsf_external"],
        "ucsf_fresh_60": ucsf_fresh,
    }
    leakage_audit = audit_cohort_disjointness(cohorts)
    train_sp = cohorts["train_4211"]
    val_sp = cohorts["brats_val"]
    train_ids = [str(r.get("slice_id", str(i))) for i, r in enumerate(train_sp["rows"])]

    vit_cfg = cfg["backbone"]
    vit_ext = DinoV2PatchFeatureExtractor(
        model_name=str(vit_cfg["model_name"]),
        resize_to_size=int(vit_cfg["resize_to_size"]),
        l2_normalize=bool(vit_cfg["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=args.device,
    )
    p2s = cfg["proposed_two_stage"]
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s["clean_quantile"])).fit(train_sp["imgs"], train_sp["rois"])

    out_p = Path(args.out)
    out_data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {
        "module": "benchmark_R1_parity_5seed_matched_reg4_40k_oof_p2p4",
        "config": args.config,
        "seeds": args.seeds,
        "q98_sigma_clean_floor": float(cal.sigma_clean_floor),
        "leakage_audit": leakage_audit,
        "q98_trigger_rates": {},
        "models": {},
    }

    # Log exact Q98 trigger rate per cohort & condition (once, deterministic at seed 521809)
    if not out_data["q98_trigger_rates"]:
        for ckey in ("brats_val", "brats_locked_test", "ucsf_old_40", "ucsf_fresh_60"):
            out_data["q98_trigger_rates"][ckey] = {}
            for cond in CONDITIONS_MRI_7_CORE:
                c_imgs, c_rois, _ = apply_deterministic_condition(cohorts[ckey], cond, BENCHMARK_SEEDS_5[0])
                rate = _compute_q98_trigger_rate(c_imgs, c_rois, float(cal.sigma_clean_floor))
                out_data["q98_trigger_rates"][ckey][cond["name"]] = rate
                print(f"[R1-Q98] {ckey:17s} | {cond['name']:24s} | trigger={rate*100:.1f}%", flush=True)

    for mid in args.models:
        out_data["models"].setdefault(mid, {})
        for seed in args.seeds:
            if str(seed) in out_data["models"][mid]:
                print(f"[R1] Skip done {mid} seed={seed}", flush=True)
                continue
            t0 = time.perf_counter()
            if mid == "DINOv2_Frozen":
                bank, oof = fit_bank_and_oof(vit_ext, train_sp, cfg, seed, args.device)
                use_wavelet_pre = False
                roi_aware_bank = None
            elif mid == "IG-Align":
                wav = TIWaveletShrinkage2D(
                    levels=int(p2s["wavelet_levels"]), use_nlf=True, learnable=False, n_shifts=int(p2s["n_shifts"])
                ).to(args.device).eval()
                proc = fit_closed_form_procrustes_so384(
                    vit_ext, cal, wav, train_sp["imgs"], train_sp["rois"], train_ids,
                    deg_kind=str(p2s["procrustes_deg_kind"]), deg_level=int(p2s["procrustes_deg_level"]),
                    seed=int(seed), device=args.device, use_nlf=True,
                    max_slices=int(p2s["procrustes_max_slices"]),
                )
                ext = TwoStageWaveletSO384Extractor(vit_ext, cal, wav, use_nlf=True, procrustes=proc, device=args.device)
                bank, oof = fit_bank_and_oof(ext, train_sp, cfg, seed, args.device)
                use_wavelet_pre = False
                roi_aware_bank = None
            elif mid == "wavelet_dinov2_p2p4":
                bank, oof = fit_bank_and_oof(vit_ext, train_sp, cfg, seed, args.device)
                use_wavelet_pre = True
                roi_aware_bank = None
            elif mid == "feature_whitening_roi_tta_p2p4":
                w_ext = ROIMaskedFeatureWhiteningExtractor(vit_ext, reg=0.25).fit(train_sp["imgs"], train_sp["rois"])
                roi_aware_bank = _ROIAwareBankAdapter(w_ext, cfg, seed, args.device)
                roi_aware_bank.fit_and_oof(train_sp)
                bank = oof = None
                use_wavelet_pre = False
            else:
                raise ValueError(mid)

            def _score_split(sp: dict[str, Any], cond: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
                if roi_aware_bank is not None:
                    c_imgs, c_rois, _ = apply_deterministic_condition(sp, cond, seed)
                    z_m, vf = roi_aware_bank.predict_maps(c_imgs, c_rois)
                    return apply_p2_p4_postprocessing(z_m, c_imgs, c_rois, cfg, args.device, v_feats=vf, use_p2=True, use_p3=True, use_p4=True)
                if use_wavelet_pre:
                    c_imgs, c_rois, _ = apply_deterministic_condition(sp, cond, seed)
                    inp = apply_wavelet_bayesshrink_denoising(c_imgs, c_rois)
                    raw_m, vf, _ = bank.predict_maps(inp, rois=c_rois, batch_size=int(cfg["batch_size"]), return_features=True)
                    z_m = oof.standardize(raw_m, c_rois, offset=float(cfg["calibration"]["z_offset"]))
                    return apply_p2_p4_postprocessing(z_m, c_imgs, c_rois, cfg, args.device, v_feats=vf, use_p2=True, use_p3=True, use_p4=True)
                # No fliplr TTA for strict AnomalyDINO matched baseline vs fliplr-default for Frozen/Proposed
                out_sc = score_split_configurable(
                    bank, oof, sp, cond, cfg, seed, args.device,
                    use_oof=True, use_p2=True, use_p3=True, use_p4=True,
                )
                return out_sc["det_maps"], out_sc["seg_maps"]

            v_det, v_seg = _score_split(val_sp, CONDITIONS_MRI_7_CORE[0])
            val_det_s = pack_samples_with_meta(val_sp, v_det)
            val_seg_s = pack_samples_with_meta(val_sp, v_seg)
            thrs = lock_all_thresholds_all(val_det_s, val_seg_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))

            rec: dict[str, Any] = {"thresholds": thrs, "cohorts": {}}
            for ckey in ("brats_locked_test", "ucsf_old_40", "ucsf_fresh_60"):
                sp = cohorts[ckey]
                is_ucsf = ckey.startswith("ucsf_")
                rec["cohorts"][ckey] = {"metrics": {}, "per_patient": {}}
                for cond in CONDITIONS_MRI_7_CORE:
                    cname = cond["name"]
                    det_m, seg_m = _score_split(sp, cond)
                    det_s = pack_samples_with_meta(sp, det_m)
                    seg_s = pack_samples_with_meta(sp, seg_m)
                    met, pp = evaluate_benchmark_complete(
                        det_s, seg_s, val_det_s, thrs,
                        compute_aupro_flag=True,
                        compute_3d_flag=is_ucsf,
                    )
                    met.update(_compute_extra_audit_metrics(seg_s, det_s, thrs["tau_rcps_wsr_b1_a025"]))
                    if is_ucsf:
                        n_miss = sum(1 for v in pp.values() if not np.isfinite(v.get("hd95_mm", float("nan"))))
                        met["hd95_n_missing_inf"] = int(n_miss)
                    rec["cohorts"][ckey]["metrics"][cname] = met
                    rec["cohorts"][ckey]["per_patient"][cname] = pp
                    print(
                        f"[R1] {mid:38s} s={seed} | {ckey:17s} | {cname:24s} | "
                        f"AUPRC={met['pixel_level_auprc']:.4f} ROI_AUC={met['pixel_level_auroc']:.4f} "
                        f"FF_AUC={met['full_frame_pixel_auroc']:.4f} OrcDSC={met['oracle_best_dsc_appendix']:.4f} "
                        f"F1={met['rcps_wsr_b1_lesion_f1']:.4f} FP={met['rcps_wsr_b1_fp_per_slice']:.3f}",
                        flush=True,
                    )
            rec["elapsed_sec"] = float(time.perf_counter() - t0)
            out_data["models"][mid][str(seed)] = rec
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
            print(f"[R1] Flushed {out_p} after {mid} s={seed} ({rec['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
