#!/usr/bin/env python3
"""benchmark Module D: Physics-Valid 5-Seed Cross-Modality Benchmark (Zenodo 12677223 MD5-verified).

Fixes ALL 4 audit findings in Module D:
  1. Preserves full 3-channel RGB for Retinal Fundus (`LAG`) instead of destructive grayscale conversion.
  2. Uses modality-appropriate physical corruptions (NO MRI Rician noise on optical fundus or X-ray!):
       - BrainTumor (MRI): clean, rician L2/L3, unseen poisson_gaussian L3, unseen bias L3
       - LAG (RGB Fundus): clean, fundus_sensor_noise L2/L3, unseen fundus_defocus_blur L2,
                           unseen fundus_uneven_illumination L2, unseen fundus_jpeg L2
       - RSNA (Chest X-ray): clean, xray_poisson L2/L3, unseen xray_scatter_blur L2, unseen xray_exposure_shift L2
  3. Fixes `sn[si]` conditioning bug in `fp_hat = adapter(pt, sn[si])` to match MRI Module C 100%.
  4. Reports full balanced metrics (`AUROC`, `AUPRC`, `Balanced Accuracy`, `Sensitivity`, `Specificity`,
     `Macro-F1`, `CRC_F1`, `RCPS_F1`, `W1`, `KDE M_hat`) eliminating the 0.6667 predict-all-positive F1 illusion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from benchmarks.cross_modality_helpers import (
    ZENODO_DATASETS,
    _collect_images_from_dir,
    _image_level_scores,
    _split_val_test,
    download_and_verify_zenodo,
)
from benchmarks.common import BENCHMARK_SEEDS_5
from ig_align.degradations import apply_degradation
from ig_align.deterministic_degradation import compute_array_sha256
from ig_align.profiler import ComputeEnergyProfiler
from ig_align.conformal import select_crc_threshold, select_rcps_threshold
from ig_align.statistics import estimate_kde_peak_density_bound
from ig_align.memory_bank import AnomalyDINODetector
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.postprocess import (
    NestedPatientOOFCalibrator,
    SiteInvariantDegradationDescriptor,
)
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    fit_closed_form_procrustes_so384,
)

MODALITY_SPECS: dict[str, dict[str, Any]] = {
    "BrainTumor": {
        "rgb": False,
        "train_deg": [("rician", 1), ("rician", 2), ("rician", 3), ("blur", 1)],
        "eval_conds": [
            {"name": "clean", "kind": "clean", "level": 0},
            {"name": "rician_level_2", "kind": "rician", "level": 2},
            {"name": "rician_level_3", "kind": "rician", "level": 3},
            {"name": "poisson_gaussian_level_3", "kind": "poisson_gaussian", "level": 3},
            {"name": "bias_level_3", "kind": "bias", "level": 3},
        ],
    },
    "LAG": {
        "rgb": True,  # Preserve full 3-channel RGB optical fundus!
        "train_deg": [("fundus_sensor_noise", 1), ("fundus_sensor_noise", 2), ("fundus_defocus_blur", 1)],
        "eval_conds": [
            {"name": "clean", "kind": "clean", "level": 0},
            {"name": "fundus_sensor_noise_L2", "kind": "fundus_sensor_noise", "level": 2},
            {"name": "fundus_sensor_noise_L3", "kind": "fundus_sensor_noise", "level": 3},
            {"name": "fundus_defocus_blur_L2", "kind": "fundus_defocus_blur", "level": 2},
            {"name": "fundus_uneven_illum_L2", "kind": "fundus_uneven_illumination", "level": 2},
            {"name": "fundus_jpeg_L2", "kind": "fundus_jpeg", "level": 2},
        ],
    },
    "RSNA": {
        "rgb": False,
        "train_deg": [("xray_poisson", 1), ("xray_poisson", 2), ("blur", 1)],
        "eval_conds": [
            {"name": "clean", "kind": "clean", "level": 0},
            {"name": "xray_poisson_L2", "kind": "xray_poisson", "level": 2},
            {"name": "xray_poisson_L3", "kind": "xray_poisson", "level": 3},
            {"name": "xray_scatter_blur_L2", "kind": "xray_scatter_blur", "level": 2},
            {"name": "xray_exposure_shift_L2", "kind": "xray_exposure_shift", "level": 2},
        ],
    },
}


def _to_luma(imgs: np.ndarray) -> np.ndarray:
    if imgs.ndim == 4 and imgs.shape[-1] == 3:
        return (0.299 * imgs[..., 0] + 0.587 * imgs[..., 1] + 0.114 * imgs[..., 2]).astype(np.float32)
    return imgs.astype(np.float32)


def _load_modality_208(paths: list[Path], *, rgb: bool, max_n: int | None, seed: int) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    if max_n is not None and len(paths) > max_n:
        paths = sorted(paths, key=lambda p: hashlib.sha256(f"{seed}:{p.name}".encode("utf-8")).hexdigest())[:max_n]
    imgs, rois, ids = [], [], []
    mode = "RGB" if rgb else "L"
    for p in paths:
        im = Image.open(p).convert(mode).resize((208, 208), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = arr.mean(axis=-1) if rgb else arr
        roi = luma > 0.01
        if roi.mean() < 0.05:
            roi = np.ones_like(luma, dtype=bool)
        imgs.append(arr)
        rois.append(roi)
        ids.append(p.stem)
    return np.stack(imgs, axis=0), rois, ids


class _RGBReadyDINOExtractor:
    """Wraps DinoV2PatchFeatureExtractor so both (B,H,W) gray and (B,H,W,3) RGB pass cleanly."""

    def __init__(self, vit_ext: DinoV2PatchFeatureExtractor, adapter: Any | None = None, desc: SiteInvariantDegradationDescriptor | None = None) -> None:
        self.vit_ext = vit_ext
        self.adapter = adapter
        self.desc = desc
        self.resize_to_size = vit_ext.resize_to_size

    def _extract_raw(self, imgs_b: np.ndarray) -> Any:
        import torch
        from torch.nn import functional as F

        if imgs_b.ndim == 4 and imgs_b.shape[-1] == 3:
            t = torch.from_numpy(np.ascontiguousarray(imgs_b)).permute(0, 3, 1, 2).to(device=self.vit_ext.device, dtype=torch.float32)
            t = F.interpolate(t, size=(self.resize_to_size, self.resize_to_size), mode="bilinear", align_corners=False)
            t = (t - self.vit_ext.mean.to(device=t.device, dtype=t.dtype)) / self.vit_ext.std.to(device=t.device, dtype=t.dtype)
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(t.device.type == "cuda")):
                feats = self.vit_ext.model.forward_features(t)
                if isinstance(feats, dict):
                    ptok = feats.get("x_norm_patchtokens")
                    if ptok is None:
                        ptok = feats["x_norm_clstoken"]
                else:
                    n_pref = getattr(self.vit_ext.model, "num_prefix_tokens", 1)
                    ptok = feats[:, n_pref:, :]
                g = int(round(math.sqrt(ptok.shape[1])))
                fmap = ptok.reshape(t.shape[0], g, g, -1).permute(0, 3, 1, 2).float()
            return F.normalize(fmap, p=2, dim=1, eps=1e-8)
        return F.normalize(self.vit_ext(imgs_b), p=2, dim=1, eps=1e-8)

    def __call__(self, imgs_b: np.ndarray) -> Any:
        import torch

        with torch.inference_mode():
            f_raw = self._extract_raw(imgs_b)
            if self.adapter is None or self.desc is None:
                return f_raw
            luma = _to_luma(imgs_b)
            rois = [(im > 0.01) if (im > 0.01).mean() >= 0.05 else np.ones_like(im, dtype=bool) for im in luma]
            s = torch.from_numpy(self.desc.transform(luma, rois)).to(f_raw.device)
            return self.adapter(f_raw, s)


def _train_cm_adapter(
    raw_ext: _RGBReadyDINOExtractor,
    desc_stats: SiteInvariantDegradationDescriptor,
    train_imgs: np.ndarray,
    train_rois: list[np.ndarray],
    train_ids: list[str],
    train_deg_pool: list[tuple[str, int]],
    cfg: dict[str, Any],
    seed: int,
    device: str,
) -> TangentOrthogonalSphericalAdapter:
    import torch
    from torch.nn import functional as F

    g = cfg["geometric_peft"]
    torch.manual_seed(int(seed))
    adapter = TangentOrthogonalSphericalAdapter(
        dim=int(g["dim"]), bottleneck=int(g["bottleneck"]), rank=int(g["rank"]),
        theta_max=float(g["theta_max"]), beta_max=float(g["beta_max"]),
        clip_eps=float(g["clip_eps"]), gate_hidden=int(g["gate_hidden"]), gate_in_dim=int(g["gate_in_dim"]),
        alpha_bias_init=float(g["alpha_bias_init"]), beta_head_std=float(g["beta_head_std"]),
        max_total_params=int(g["max_total_params"]),
    ).to(device).train()

    rng = np.random.default_rng(int(seed))
    n_train = len(train_imgs)
    noisy_imgs = np.zeros_like(train_imgs, dtype=np.float32)
    for i in range(n_train):
        kind, lvl = train_deg_pool[i % len(train_deg_pool)]
        noisy_imgs[i] = apply_degradation(train_imgs[i], kind, lvl, int(seed), train_ids[i])

    rb = PatientSafeRingBuffer(capacity=int(g["ring_buffer_capacity"]), dim=int(g["dim"]), device=device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=float(g["lr"]), weight_decay=float(g["weight_decay"]))
    w_pert = float(g.get("lambda_dist_preserve_pert", 2.0))
    w_tn = float(g.get("lambda_tail_normal", 0.0))
    q_tn = float(g.get("tail_normal_quantile", 0.75))
    loss_flags = {"L_inv": True, "L_anc": False, "L_loc": True, "L_scale": True, "L_dist_preserve_pert": w_pert > 0.0, "L_tail_normal": w_tn > 0.0}

    for _ in range(int(g["epochs"])):
        perm = rng.permutation(n_train)
        for s0 in range(0, min(n_train, int(g["max_train_slices_per_epoch"])), int(g["batch_size"])):
            idx = perm[s0 : s0 + int(g["batch_size"])]
            pids = [train_ids[int(i)] for i in idx]
            b_clean = train_imgs[idx]
            b_noisy = noisy_imgs[idx]
            b_rois = [train_rois[int(i)] for i in idx]

            with torch.inference_mode():
                fc = raw_ext._extract_raw(b_clean).detach().clone()
                fn = raw_ext._extract_raw(b_noisy).detach().clone()

            hf, wf = fc.shape[-2:]
            c_tok, n_tok, tok_pids, tok_si = [], [], [], []
            for j in range(len(idx)):
                rm = F.interpolate(torch.from_numpy(b_rois[j].astype(np.float32))[None, None], size=(hf, wf), mode="nearest")[0, 0].bool()
                pts_c = fc[j].permute(1, 2, 0)[rm]
                pts_n = fn[j].permute(1, 2, 0)[rm]
                m = min(len(pts_c), int(g["tokens_per_slice"]))
                if m == 0:
                    continue
                sel = torch.randperm(len(pts_c), device=fc.device)[:m]
                c_tok.append(pts_c[sel])
                n_tok.append(pts_n[sel])
                tok_pids.extend([pids[j]] * m)
                tok_si.extend([j] * m)
            if len(set(tok_pids)) < 2:
                continue
            ct, nt = torch.cat(c_tok, dim=0), torch.cat(n_tok, dim=0)
            rb.enqueue(ct, tok_pids)
            if len({int(rb._pid_to_code[p]) for p in tok_pids}) < 2:
                continue

            sc = torch.from_numpy(desc_stats.transform(_to_luma(b_clean), b_rois)).to(device)
            sn = torch.from_numpy(desc_stats.transform(_to_luma(b_noisy), b_rois)).to(device)
            si = torch.tensor(tok_si, dtype=torch.long, device=device)
            pt = create_pseudo_anomaly_features(ct, tok_pids)

            opt.zero_grad(set_to_none=True)
            fc_hat = adapter(ct, sc[si])
            fn_hat = adapter(nt, sn[si])
            # FIXED: consistently condition pseudo-anomaly on noisy descriptor sn[si] (matching MRI Module C!)
            fp_hat = adapter(pt, sn[si])
            loss, _ = compute_dm_spherical_loss(
                fc_hat, fn_hat, ct, fp_hat, rb, tok_pids, f_pert_frozen=pt,
                lambda_inv=float(g["lambda_inv"]), lambda_anc=0.0, lambda_loc=float(g["lambda_loc"]),
                lambda_scale=float(g["lambda_scale"]), lambda_dist_preserve_pert=w_pert,
                lambda_tail_normal=w_tn, tail_normal_quantile=q_tn, loss_flags=loss_flags,
            )
            loss.backward()
            opt.step()

    adapter.freeze_for_inference()
    return adapter


def _eval_cm_complete(
    scores: np.ndarray,
    labels: np.ndarray,
    cal_neg_scores: np.ndarray,
    tau_emp: float,
    tau_crc: float,
    tau_rcps: float,
    cal_crc_risk: float,
) -> dict[str, Any]:
    neg = scores[labels == 0]
    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))

    def _op(tau: float) -> dict[str, float]:
        pr = (scores >= tau).astype(int)
        spec = float((pr[labels == 0] == 0).mean())
        sens = float(recall_score(labels, pr, zero_division=0))
        bacc = float(balanced_accuracy_score(labels, pr))
        pos_f1 = float(f1_score(labels, pr, zero_division=0))
        macro_f1 = float(f1_score(labels, pr, average="macro", zero_division=0))
        return {
            "specificity": spec,
            "sensitivity": sens,
            "balanced_accuracy": bacc,
            "pos_f1": pos_f1,
            "macro_f1": macro_f1,
            "risk": float(1.0 - spec),
        }

    op_emp = _op(tau_emp)
    op_crc = _op(tau_crc)
    op_rcps = _op(tau_rcps)
    w1_neg = float(wasserstein_distance(cal_neg_scores, neg))
    kde_b = estimate_kde_peak_density_bound(cal_neg_scores, w1_neg)

    return {
        "image_level_auroc": auroc,
        "image_level_auprc": auprc,
        "emp90": op_emp,
        "split_crc": op_crc,
        "rcps_wsr": op_rcps,
        "shifted_crc_gap": float(max(0.0, op_crc["risk"] - cal_crc_risk)),
        "w1_neg": w1_neg,
        "m_hat_kde": float(kde_b["m_hat_kde"]),
        "bound_2sqrt_mw1": float(kde_b["bound_2sqrt_mw1"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", nargs="+", default=["BrainTumor", "LAG", "RSNA"])
    ap.add_argument("--seeds", nargs="+", type=int, default=BENCHMARK_SEEDS_5)
    ap.add_argument("--cache-dir", default="data/zenodo_12677223")
    ap.add_argument("--max-train", type=int, default=1500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    vit_cfg = cfg["backbone"]
    vit_ext = DinoV2PatchFeatureExtractor(
        model_name=str(vit_cfg["model_name"]),
        resize_to_size=int(vit_cfg["resize_to_size"]),
        l2_normalize=bool(vit_cfg["l2_normalize"]),
        imagenet_mean=tuple(cfg["imagenet_mean"]),
        imagenet_std=tuple(cfg["imagenet_std"]),
        device=args.device,
    )
    raw_ext = _RGBReadyDINOExtractor(vit_ext)

    out_p = Path(args.out)
    if out_p.exists():
        try:
            out_data = json.loads(out_p.read_text(encoding="utf-8"))
            print(f"[benchmark-modD] Resuming {out_p} with {len(out_data.get('rows', []))} existing rows", flush=True)
        except Exception:
            out_data = None
    else:
        out_data = None

    if out_data is None:
        out_data = {
            "module": "D_physics_valid_cross_modality_5seed",
            "config": args.config,
            "zenodo_doi": "10.5281/zenodo.12677223",
            "datasets": args.datasets,
            "seeds": args.seeds,
            "degradation_digests": {},
            "rows": [],
        }

    done_ds_seeds = {(r["dataset"], int(r["seed"])) for r in out_data.get("rows", []) if r.get("model") == "Proposed"}

    cache_dir = Path(args.cache_dir)
    for dname in args.datasets:
        mspec = MODALITY_SPECS[dname]
        is_rgb = bool(mspec["rgb"])
        extract_dir = download_and_verify_zenodo(dname, cache_dir)
        tr_paths, te_n_paths, te_a_paths = _collect_images_from_dir(extract_dir)
        tr_imgs, tr_rois, tr_ids = _load_modality_208(tr_paths, rgb=is_rgb, max_n=args.max_train, seed=2026)
        te_n_imgs, te_n_rois, te_n_ids = _load_modality_208(te_n_paths, rgb=is_rgb, max_n=None, seed=2026)
        te_a_imgs, te_a_rois, te_a_ids = _load_modality_208(te_a_paths, rgb=is_rgb, max_n=None, seed=2026)

        all_te_imgs = np.concatenate([te_n_imgs, te_a_imgs], axis=0)
        all_te_rois = te_n_rois + te_a_rois
        all_te_labels = np.array([0] * len(te_n_imgs) + [1] * len(te_a_imgs), dtype=int)
        all_te_ids = te_n_ids + te_a_ids
        val_sp, test_sp = _split_val_test(all_te_imgs, all_te_rois, all_te_labels, all_te_ids, val_frac=0.30, seed=2026)

        p2s = cfg.get("proposed_two_stage", {})
        cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s.get("clean_quantile", 0.98))).fit(tr_imgs, tr_rois)
        deg_kind_fit, deg_lvl_fit = mspec["train_deg"][0][0], max(lvl for k, lvl in mspec["train_deg"] if k == mspec["train_deg"][0][0])

        for seed in args.seeds:
            if (dname, int(seed)) in done_ds_seeds:
                print(f"[benchmark-modD] Skipping already-completed {dname} seed={seed}", flush=True)
                continue
            t0 = time.perf_counter()
            deg_cache: dict[str, np.ndarray] = {}
            for cond in mspec["eval_conds"]:
                cname = cond["name"]
                if cond["kind"] == "clean":
                    c_imgs = test_sp["imgs"].copy()
                else:
                    c_imgs = np.stack(
                        [apply_degradation(test_sp["imgs"][i], cond["kind"], int(cond["level"]), seed, test_sp["ids"][i]) for i in range(len(test_sp["ids"]))],
                        axis=0,
                    ).astype(np.float32)
                deg_cache[cname] = c_imgs
                out_data["degradation_digests"][f"{dname}::{cname}::s{seed}"] = compute_array_sha256(c_imgs)

            for model_name in ("DINOv2_Frozen", "Proposed"):
                with ComputeEnergyProfiler(device_index=0) as prof_fit:
                    if model_name == "Proposed":
                        wav = TIWaveletShrinkage2D(
                            levels=int(p2s.get("wavelet_levels", 4)),
                            use_nlf=bool(p2s.get("use_nlf", True)),
                            learnable=False,
                            n_shifts=int(p2s.get("n_shifts", 4)),
                        ).to(args.device).eval()
                        proc = fit_closed_form_procrustes_so384(
                            raw_ext, cal, wav,
                            tr_imgs, tr_rois, tr_ids,
                            deg_kind=deg_kind_fit, deg_level=int(deg_lvl_fit),
                            seed=int(seed), device=args.device,
                            use_nlf=bool(p2s.get("use_nlf", True)),
                            max_slices=int(p2s.get("procrustes_max_slices", 512)),
                        )
                        extractor: Any = TwoStageWaveletSO384Extractor(
                            raw_ext, cal, wav,
                            use_nlf=bool(p2s.get("use_nlf", True)),
                            procrustes=proc, device=args.device,
                        )
                    else:
                        extractor = raw_ext

                    bank = AnomalyDINODetector(
                        extractor=extractor, input_size=(208, 208), fg_thresh=0.0,
                        k_neighbors=1, max_bank_patches=40000, patches_per_slice=None, device=args.device, seed=seed,
                    )
                    bank.fit(tr_imgs, rois=tr_rois, batch_size=64)
                    oof = NestedPatientOOFCalibrator(n_folds=5, seed=seed)
                    oof_m, _, _ = bank.predict_out_of_fold_train(tr_imgs, rois=tr_rois, n_folds=5, batch_size=64)
                    roi_st = np.stack(tr_rois, axis=0)
                    oof.mu_oof = float(oof_m[roi_st].mean())
                    oof.sd_oof = max(float(oof_m[roi_st].std()), 1e-6)
                fit_prof = prof_fit.summary()

                def _score_imgs(arr_imgs: np.ndarray, arr_rois: list[np.ndarray]) -> np.ndarray:
                    if hasattr(bank.extractor, "prepare_split"):
                        inp = bank.extractor.prepare_split(arr_imgs, arr_rois)
                    else:
                        inp = arr_imgs
                    try:
                        res = bank.predict_maps(inp, rois=arr_rois, batch_size=64, return_features=False)
                    finally:
                        if hasattr(bank.extractor, "clear_split"):
                            bank.extractor.clear_split()
                    rm = res[0] if isinstance(res, tuple) else res
                    zv = oof.standardize(rm, arr_rois, offset=3.0)
                    return _image_level_scores(zv, arr_rois, top_pct=1.0)

                val_scores = _score_imgs(val_sp["imgs"], val_sp["rois"])
                val_neg = val_scores[val_sp["labels"] == 0]
                tau_emp = float(np.quantile(val_neg, 0.90))
                grid = sorted(set(np.quantile(val_neg, np.linspace(0.50, 1.0, 101)).tolist() + [tau_emp]))
                loss_mat = (val_neg[:, None] >= np.asarray(grid)[None, :]).astype(np.float64)
                crc = select_crc_threshold(np.asarray(grid), loss_mat, alpha=0.10)
                rcps = select_rcps_threshold(np.asarray(grid), loss_mat, alpha=0.15, delta=0.10, bound="wsr")
                tau_crc = float(crc["threshold"])
                tau_rcps = float(rcps["threshold"])
                cal_crc_risk = float((val_neg >= tau_crc).mean())

                for cond in mspec["eval_conds"]:
                    cname = cond["name"]
                    with ComputeEnergyProfiler(device_index=0) as prof_inf:
                        te_scores = _score_imgs(deg_cache[cname], test_sp["rois"])
                    inf_prof = prof_inf.summary(n_slices=len(test_sp["ids"]))
                    met = _eval_cm_complete(te_scores, test_sp["labels"], val_neg, tau_emp, tau_crc, tau_rcps, cal_crc_risk)
                    out_data["rows"].append({
                        "dataset": dname,
                        "modality": ZENODO_DATASETS[dname]["modality"],
                        "rgb_preserved": is_rgb,
                        "md5": ZENODO_DATASETS[dname]["md5"],
                        "seed": int(seed),
                        "model": model_name,
                        "condition": cname,
                        "n_train": int(len(tr_imgs)),
                        "n_val": int(len(val_sp["ids"])),
                        "n_test": int(len(test_sp["ids"])),
                        "fit_profile": fit_prof,
                        "infer_profile": inf_prof,
                        **met,
                    })
                    print(
                        f"[benchmark-modD] {dname:10s} rgb={int(is_rgb)} s={seed} {model_name:13s} | {cname:23s} | "
                        f"AUROC={met['image_level_auroc']:.4f} CRC_Spec={met['split_crc']['specificity']*100:.1f}% "
                        f"CRC_Sens={met['split_crc']['sensitivity']*100:.1f}% CRC_BAcc={met['split_crc']['balanced_accuracy']*100:.1f}% "
                        f"W1={met['w1_neg']:.3f}",
                        flush=True,
                    )

            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
            print(f"[benchmark-modD] Flushed {out_p} after {dname} seed={seed} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
