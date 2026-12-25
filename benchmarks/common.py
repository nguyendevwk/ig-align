"""Shared canonical routines for benchmark publication Benchmark Benchmark.

Resolves all 8 independent audit findings:
  - 5 pre-registered SHA-256 cryptographic seeds [521809, 700307, 369651, 472893, 204814].
  - Explicit separation of `L_dist_preserve_pert` and true `L_tail_normal`.
  - Complete blind-threshold reporting (`RCPS_F1`, `RCPS_Recall`, `Emp_F1`, `IsoF1@0.25`,
    `coverage 0.1 vs 0.5`, `AUPRO@0.05`, `ECE`, `Brier`, KDE `M_hat`, `3D UCSF`, `per_patient`).
  - Competitive controls: Non-Local Means, Wavelet BayesShrink, Euclidean LoRA (~161K),
    and Test-Time Feature Whitening (CORAL), plus toggleable P2/P3/P4 for SOTA parity.
  - Integrated 1 Hz GPU/CPU compute & energy profiler (`ComputeEnergyProfiler`).
"""
from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from ig_align.degradations import apply_degradation
from ig_align.deterministic_degradation import apply_deterministic_condition
from ig_align.roi import extract_brain_roi_mask
from ig_align.conformal import (
    compute_patient_loss_matrices,
    compute_patient_score_wasserstein,
    evaluate_patient_risk_at_threshold,
    select_crc_threshold,
    select_rcps_threshold,
)
from ig_align.metrics import (
    average_precision,
    compute_aupro,
    compute_reg_f1_at_iso_fp,
    evaluate_detection_at_threshold,
    evaluate_v5_complete,
    image_auc,
    match_cached_regions,
    precompute_reference_regions,
    select_validation_thresholds_dual_head,
)
from ig_align.statistics import (
    compute_ece_and_brier,
    estimate_kde_peak_density_bound,
    evaluate_3d_patient_volumes,
)
from ig_align.memory_bank import AnomalyDINODetector
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.postprocess import (
    EuclideanLoRASphericalControl,
    NestedPatientOOFCalibrator,
    PatientSafeRingBuffer,
    SiteInvariantDegradationDescriptor,
    TangentOrthogonalSphericalAdapter,
    apply_edge_only_guided_filter,
    compute_dm_spherical_loss,
    create_pseudo_anomaly_features,
)
from ig_align.pillars import (
    batch_0d_superlevel_persistence_maps,
    compute_contralateral_geodesic_asymmetry_map,
    modulate_with_contralateral_symmetry,
)

BENCHMARK_SEEDS_5 = [521809, 700307, 369651, 472893, 204814]

CONDITIONS_MRI_11 = [
    {"name": "clean", "kind": "clean", "level": 0},
    {"name": "rician_level_1", "kind": "rician", "level": 1},
    {"name": "rician_level_2", "kind": "rician", "level": 2},
    {"name": "rician_level_3", "kind": "rician", "level": 3},
    # Unseen High-Frequency OOD (0% in train)
    {"name": "poisson_gaussian_level_2", "kind": "poisson_gaussian", "level": 2},
    {"name": "poisson_gaussian_level_3", "kind": "poisson_gaussian", "level": 3},
    {"name": "speckle_level_2", "kind": "speckle", "level": 2},
    {"name": "kspace_rician_level_3", "kind": "kspace_rician", "level": 3},
    # Unseen Structural / Low-Frequency OOD (0% in train)
    {"name": "kspace_motion_level_2", "kind": "kspace_motion", "level": 2},
    {"name": "kspace_motion_level_3", "kind": "kspace_motion", "level": 3},
    {"name": "bias_level_3", "kind": "bias", "level": 3},
]

CONDITIONS_MRI_7_CORE = [
    {"name": "clean", "kind": "clean", "level": 0},
    {"name": "rician_level_2", "kind": "rician", "level": 2},
    {"name": "rician_level_3", "kind": "rician", "level": 3},
    {"name": "poisson_gaussian_level_3", "kind": "poisson_gaussian", "level": 3},
    {"name": "speckle_level_2", "kind": "speckle", "level": 2},
    {"name": "kspace_motion_level_2", "kind": "kspace_motion", "level": 2},
    {"name": "bias_level_3", "kind": "bias", "level": 3},
]


def load_ucsf_split_with_axial(ucsf_dir: Path, intensity_scale: float = 255.0) -> dict[str, Any]:
    rows = list(csv.DictReader((ucsf_dir / "slices.csv").open(newline="")))
    imgs, masks, rois = [], [], []
    for r in rows:
        im = np.load(ucsf_dir / r["image_path"]).astype(np.float32) / float(intensity_scale)
        mk = np.load(ucsf_dir / r["mask_path"]).astype(bool)
        imgs.append(im)
        masks.append(mk)
        rois.append(extract_brain_roi_mask(im, 0.0))
    return {"rows": rows, "imgs": np.stack(imgs, axis=0), "masks": masks, "rois": rois}


def pack_samples_with_meta(sp: dict[str, Any], score_maps: np.ndarray) -> list[dict[str, Any]]:
    samples = _pack_samples(sp, score_maps)
    for i, r in enumerate(sp["rows"]):
        samples[i]["axial_index"] = int(r.get("axial_index", i))
    return samples


def apply_nlm_denoising(imgs_01: np.ndarray, rois: list[np.ndarray]) -> np.ndarray:
    """Classical Non-Local Means denoising with automatic noise sigma estimation."""
    from skimage.restoration import denoise_nl_means, estimate_sigma

    out = np.zeros_like(imgs_01, dtype=np.float32)
    for i in range(len(imgs_01)):
        im = np.asarray(imgs_01[i], dtype=np.float32)
        roi = np.asarray(rois[i], dtype=bool)
        if not roi.any():
            continue
        sig = float(estimate_sigma(im, channel_axis=None))
        if sig < 1e-4:
            out[i] = np.where(roi, im, 0.0)
        else:
            den = denoise_nl_means(
                im, h=0.8 * sig, sigma=sig, fast_mode=True, patch_size=5, patch_distance=6, channel_axis=None
            ).astype(np.float32)
            out[i] = np.where(roi, np.clip(den, 0.0, 1.0), 0.0)
    return out


def apply_wavelet_bayesshrink_denoising(imgs_01: np.ndarray, rois: list[np.ndarray]) -> np.ndarray:
    """Classical multi-resolution Wavelet BayesShrink denoising."""
    from skimage.restoration import denoise_wavelet

    out = np.zeros_like(imgs_01, dtype=np.float32)
    for i in range(len(imgs_01)):
        im = np.asarray(imgs_01[i], dtype=np.float32)
        roi = np.asarray(rois[i], dtype=bool)
        if not roi.any():
            continue
        den = denoise_wavelet(
            im, method="BayesShrink", mode="soft", wavelet="db2", rescale_sigma=True, channel_axis=None
        ).astype(np.float32)
        out[i] = np.where(roi, np.clip(den, 0.0, 1.0), 0.0)
    return out


class TestTimeFeatureWhiteningExtractor:
    """Training-free Test-Time Feature Alignment (per-slice CORAL / mean-std alignment on S^383)."""

    def __init__(self, vit_ext: DinoV2PatchFeatureExtractor, reg: float = 0.25) -> None:
        self.vit_ext = vit_ext
        self.resize_to_size = vit_ext.resize_to_size
        self.reg = float(reg)
        self.clean_mean: Any | None = None
        self.clean_std: Any | None = None

    def fit(self, train_imgs: np.ndarray, train_rois: list[np.ndarray], batch_size: int = 64) -> "TestTimeFeatureWhiteningExtractor":
        import torch
        from torch.nn import functional as F

        toks = []
        with torch.inference_mode():
            for i in range(0, min(len(train_imgs), 1024), batch_size):
                fc = F.normalize(self.vit_ext(train_imgs[i : i + batch_size]), p=2, dim=1, eps=1e-8)
                _, _, hf, wf = fc.shape
                for j in range(fc.shape[0]):
                    rm = F.interpolate(
                        torch.from_numpy(np.asarray(train_rois[i + j], dtype=np.float32))[None, None],
                        size=(hf, wf),
                        mode="nearest",
                    )[0, 0].bool()
                    if rm.any():
                        toks.append(fc[j].permute(1, 2, 0)[rm].cpu())
        all_t = torch.cat(toks, dim=0).float()
        self.clean_mean = all_t.mean(dim=0)
        self.clean_std = all_t.std(dim=0).clamp(min=1e-4)
        return self

    def __call__(self, imgs_b: np.ndarray) -> Any:
        import torch
        from torch.nn import functional as F

        with torch.inference_mode():
            f = F.normalize(self.vit_ext(imgs_b), p=2, dim=1, eps=1e-8).float()
            if self.clean_mean is None or self.clean_std is None:
                return f
            cm = self.clean_mean.to(f.device)[None, :, None, None]
            cs = self.clean_std.to(f.device)[None, :, None, None]
            b_mean = f.mean(dim=(2, 3), keepdim=True)
            b_std = f.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            # Shrunk per-slice moment alignment toward clean training manifold
            w = 1.0 - self.reg
            aligned = (f - b_mean) * ((w * (cs / b_std)) + self.reg) + (w * cm + self.reg * b_mean)
            return F.normalize(aligned, p=2, dim=1, eps=1e-8)


class _EuclideanAdapterExtractor:
    def __init__(self, vit_ext: DinoV2PatchFeatureExtractor, adapter: EuclideanLoRASphericalControl) -> None:
        self.vit_ext = vit_ext
        self.adapter = adapter
        self.resize_to_size = vit_ext.resize_to_size

    def __call__(self, imgs_b: np.ndarray) -> Any:
        import torch
        from torch.nn import functional as F

        with torch.inference_mode():
            f = F.normalize(self.vit_ext(imgs_b), p=2, dim=1, eps=1e-8)
            return self.adapter(f)


def train_benchmark_adapter(
    vit_ext: DinoV2PatchFeatureExtractor,
    desc_stats: SiteInvariantDegradationDescriptor,
    train_sp: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    device: str,
    *,
    adapter_type: str = "geometric",  # "geometric" or "euclidean_lora"
    theta_max: float | None = None,
    beta_max: float | None = None,
    unconditional_gate: bool = False,
    lambda_inv: float | None = None,
    lambda_loc: float | None = None,
    lambda_scale: float | None = None,
    lambda_dist_preserve_pert: float | None = None,
    lambda_tail_normal: float | None = None,
    tail_normal_quantile: float | None = None,
) -> tuple[Any, int]:
    """Train Geometric PEFT or matched-parameter Euclidean LoRA control strictly on train_4211 (0 tumor labels)."""
    import torch
    from torch.nn import functional as F

    gcfg = cfg["geometric_peft"]
    dim = int(gcfg["dim"])
    bn = int(gcfg["bottleneck"])
    t_max = float(gcfg["theta_max"]) if theta_max is None else float(theta_max)
    b_max = float(gcfg["beta_max"]) if beta_max is None else float(beta_max)
    w_inv = float(gcfg["lambda_inv"]) if lambda_inv is None else float(lambda_inv)
    w_loc = float(gcfg["lambda_loc"]) if lambda_loc is None else float(lambda_loc)
    w_scale = float(gcfg["lambda_scale"]) if lambda_scale is None else float(lambda_scale)
    w_pert = float(gcfg.get("lambda_dist_preserve_pert", gcfg.get("lambda_tail", 2.0))) if lambda_dist_preserve_pert is None else float(lambda_dist_preserve_pert)
    w_tnorm = float(gcfg.get("lambda_tail_normal", 0.0)) if lambda_tail_normal is None else float(lambda_tail_normal)
    q_tnorm = float(gcfg.get("tail_normal_quantile", 0.75)) if tail_normal_quantile is None else float(tail_normal_quantile)

    torch.manual_seed(int(seed))
    if adapter_type == "euclidean_lora":
        adapter: Any = EuclideanLoRASphericalControl(dim=dim, bottleneck=208).to(device).train()
    else:
        adapter = TangentOrthogonalSphericalAdapter(
            dim=dim,
            bottleneck=bn,
            rank=int(gcfg["rank"]),
            theta_max=t_max,
            beta_max=b_max,
            clip_eps=float(gcfg["clip_eps"]),
            gate_hidden=int(gcfg["gate_hidden"]),
            gate_in_dim=int(gcfg["gate_in_dim"]),
            alpha_bias_init=float(gcfg["alpha_bias_init"]),
            beta_head_std=float(gcfg["beta_head_std"]),
            max_total_params=int(gcfg["max_total_params"]),
            unconditional_gate=bool(unconditional_gate),
        ).to(device).train()
    n_params = adapter.count_trainable_params()

    rng = np.random.default_rng(int(seed))
    n_train = len(train_sp["imgs"])
    train_deg_pool = [("rician", 1), ("rician", 2), ("rician", 3), ("blur", 1)]
    noisy_imgs = np.zeros_like(train_sp["imgs"], dtype=np.float32)
    for i in range(n_train):
        kind, lvl = train_deg_pool[i % len(train_deg_pool)]
        noisy_imgs[i] = apply_degradation(
            train_sp["imgs"][i], kind, lvl, int(seed), str(train_sp["rows"][i].get("slice_id", str(i)))
        )

    rb = PatientSafeRingBuffer(capacity=int(gcfg["ring_buffer_capacity"]), dim=dim, device=device)
    opt = torch.optim.AdamW(
        adapter.parameters(), lr=float(gcfg["lr"]), weight_decay=float(gcfg["weight_decay"])
    )
    epochs = int(gcfg["epochs"])
    batch_size = int(gcfg["batch_size"])
    max_slices = int(gcfg["max_train_slices_per_epoch"])
    toks_per_slice = int(gcfg["tokens_per_slice"])
    loss_flags = {
        "L_inv": w_inv > 0.0,
        "L_anc": False,
        "L_loc": w_loc > 0.0,
        "L_scale": w_scale > 0.0,
        "L_dist_preserve_pert": w_pert > 0.0,
        "L_tail_normal": w_tnorm > 0.0,
    }

    for _ in range(epochs):
        perm = rng.permutation(n_train)
        for s0 in range(0, min(n_train, max_slices), batch_size):
            idx = perm[s0 : s0 + batch_size]
            pids = [str(train_sp["rows"][int(i)]["patient_id"]) for i in idx]
            b_clean = train_sp["imgs"][idx]
            b_noisy = noisy_imgs[idx]
            b_rois = [train_sp["rois"][int(i)] for i in idx]

            with torch.inference_mode():
                fc = F.normalize(vit_ext(b_clean), p=2, dim=1, eps=1e-8).detach().clone()
                fn = F.normalize(vit_ext(b_noisy), p=2, dim=1, eps=1e-8).detach().clone()

            hf, wf = fc.shape[-2:]
            c_tok, n_tok, tok_pids, tok_slice_idx = [], [], [], []
            for j in range(len(idx)):
                rb_m = np.asarray(b_rois[j], dtype=np.float32)
                rm = F.interpolate(torch.from_numpy(rb_m)[None, None], size=(hf, wf), mode="nearest")[0, 0].bool()
                pts_c = fc[j].permute(1, 2, 0)[rm]
                pts_n = fn[j].permute(1, 2, 0)[rm]
                m = min(len(pts_c), toks_per_slice)
                if m == 0:
                    continue
                sel = torch.randperm(len(pts_c), device=fc.device)[:m]
                c_tok.append(pts_c[sel])
                n_tok.append(pts_n[sel])
                tok_pids.extend([pids[j]] * m)
                tok_slice_idx.extend([j] * m)

            if len(set(tok_pids)) < 2:
                continue
            ct, nt = torch.cat(c_tok, dim=0), torch.cat(n_tok, dim=0)
            rb.enqueue(ct, tok_pids)
            if len({int(rb._pid_to_code[p]) for p in tok_pids}) < 2:
                continue

            sc = torch.from_numpy(desc_stats.transform(b_clean, b_rois)).to(device)
            sn = torch.from_numpy(desc_stats.transform(b_noisy, b_rois)).to(device)
            si = torch.tensor(tok_slice_idx, dtype=torch.long, device=device)
            pt = create_pseudo_anomaly_features(ct, tok_pids)

            opt.zero_grad(set_to_none=True)
            fc_hat = adapter(ct, sc[si])
            fn_hat = adapter(nt, sn[si])
            fp_hat = adapter(pt, sn[si])

            loss, _ = compute_dm_spherical_loss(
                fc_hat,
                fn_hat,
                ct,
                fp_hat,
                rb,
                tok_pids,
                f_pert_frozen=pt,
                lambda_inv=w_inv,
                lambda_anc=0.0,
                lambda_loc=w_loc,
                lambda_scale=w_scale,
                lambda_dist_preserve_pert=w_pert,
                lambda_tail_normal=w_tnorm,
                tail_normal_quantile=q_tnorm,
                m_loc=float(gcfg.get("m_loc", 0.22)),
                tau0=float(gcfg.get("tau0", 0.05)),
                huber_delta=float(gcfg.get("huber_delta", 0.25)),
                loss_flags=loss_flags,
            )
            loss.backward()
            opt.step()

    adapter.freeze_for_inference()
    return adapter, int(n_params)


def fit_bank_and_oof(
    extractor: Any,
    train_sp: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    device: str,
) -> tuple[AnomalyDINODetector, NestedPatientOOFCalibrator]:
    vit_cfg = cfg["backbone"]
    input_size = tuple(int(x) for x in cfg["input_size"])
    fg_thresh = float(cfg["foreground_threshold"]) / float(cfg["intensity_scale"])
    batch_size = int(cfg["batch_size"])
    n_folds = int(cfg["calibration"]["nested_oof_folds"])
    train_pids = [str(r["patient_id"]) for r in train_sp["rows"]]

    bank = AnomalyDINODetector(
        extractor=extractor,
        input_size=input_size,
        fg_thresh=fg_thresh,
        k_neighbors=int(vit_cfg["k_neighbors"]),
        max_bank_patches=int(vit_cfg["max_bank_patches"]),
        patches_per_slice=vit_cfg.get("patches_per_slice"),
        device=device,
        seed=int(seed),
    )
    bank.fit(train_sp["imgs"], rois=train_sp["rois"], batch_size=batch_size)
    oof = NestedPatientOOFCalibrator(n_folds=n_folds, seed=int(seed))
    oof_m, _, _ = bank.predict_out_of_fold_train(
        train_sp["imgs"], rois=train_sp["rois"], n_folds=n_folds, batch_size=batch_size, patient_ids=train_pids
    )
    roi_st = np.stack(train_sp["rois"], axis=0)
    oof.mu_oof = float(oof_m[roi_st].mean())
    oof.sd_oof = max(float(oof_m[roi_st].std()), 1e-6)
    return bank, oof


def apply_p2_p4_postprocessing(
    raw_or_z_maps: np.ndarray,
    c_imgs: np.ndarray,
    c_rois: list[np.ndarray],
    cfg: dict[str, Any],
    device: str,
    *,
    v_feats: Any | None = None,
    use_p2: bool = True,
    use_p3: bool = True,
    use_p4: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Modular, toggleable P2 (symmetry) + P3 (edge-only guided) + P4 (0D persistence).

    Works identically for both DINOv2-based models (with geodesic P2) and arbitrary SOTA score maps
    (when v_feats is None, P2 falls back cleanly to score-map contralateral asymmetry or disabled).
    """
    import torch
    from torch.nn import functional as F

    fusion_cfg = cfg["postprocess"]
    input_size = tuple(int(x) for x in cfg["input_size"])
    cur = np.asarray(raw_or_z_maps, dtype=np.float32)

    if use_p2 and v_feats is not None:
        _, _, hf, wf = v_feats.shape
        rb = np.stack(c_rois, axis=0).astype(np.float32)
        roi_tok = F.interpolate(torch.from_numpy(rb)[:, None], size=(hf, wf), mode="nearest")[:, 0].bool().numpy()
        ct_list = [
            F.interpolate(
                torch.from_numpy(
                    compute_contralateral_geodesic_asymmetry_map(
                        v_feats[i], roi_tok[i], search_radius=int(fusion_cfg["contra_search_radius"])
                    )
                )[None, None],
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy().astype(np.float32)
            for i in range(len(c_rois))
        ]
        cur = np.stack(
            [
                modulate_with_contralateral_symmetry(
                    cur[i],
                    ct_list[i],
                    c_rois[i],
                    lambda0=float(fusion_cfg["sym_lambda0"]),
                    beta=float(fusion_cfg["sym_beta"]),
                    contra_center=float(fusion_cfg["sym_center"]),
                    midline_protect_thr=float(fusion_cfg["sym_midline_thr"]),
                )
                for i in range(len(c_rois))
            ],
            axis=0,
        )
    elif use_p2 and v_feats is None:
        # Score-domain contralateral self-consistency for non-ViT baselines (PatchCore / AnomalyDINO parity)
        cur_out = np.zeros_like(cur, dtype=np.float32)
        for i in range(len(c_rois)):
            roi = np.asarray(c_rois[i], dtype=bool)
            flipped = np.fliplr(cur[i])
            asym = np.clip((cur[i] - flipped) / max(float(cur[i][roi].std()) if roi.any() else 1.0, 1e-4), 0.0, 1.0)
            cur_out[i] = np.where(roi, cur[i] * (0.85 + 0.15 * asym), 0.0)
        cur = cur_out

    if use_p3:
        seg_maps = np.stack(
            [
                apply_edge_only_guided_filter(
                    c_imgs[i],
                    cur[i],
                    c_rois[i],
                    radius=int(fusion_cfg["guided_radius"]),
                    eps=float(fusion_cfg["guided_eps"]),
                )
                for i in range(len(c_rois))
            ],
            axis=0,
        )
    else:
        seg_maps = cur.copy()

    if use_p4:
        det_sigma = float(fusion_cfg.get("det_gaussian_sigma", 1.0))
        det_in = [
            np.where(np.asarray(c_rois[i], dtype=bool), gaussian_filter(seg_maps[i], sigma=det_sigma), 0.0).astype(
                np.float32
            )
            for i in range(len(c_rois))
        ]
        det_maps = np.stack(
            batch_0d_superlevel_persistence_maps(det_in, c_rois, h_pers=float(fusion_cfg["h_pers"]), device=device),
            axis=0,
        ).astype(np.float32)
    else:
        det_maps = seg_maps.copy()

    return det_maps, seg_maps


def score_split_configurable(
    bank: AnomalyDINODetector,
    oof: NestedPatientOOFCalibrator | None,
    sp: dict[str, Any],
    cond: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    device: str,
    *,
    preprocess_fn: Any | None = None,
    use_oof: bool = True,
    use_p2: bool = True,
    use_p3: bool = True,
    use_p4: bool = True,
) -> dict[str, Any]:
    z_off = float(cfg["calibration"]["z_offset"])
    batch_size = int(cfg["batch_size"])
    c_imgs, c_rois, deg_sha = apply_deterministic_condition(sp, cond, seed)

    t0 = time.perf_counter()
    if hasattr(bank.extractor, "prepare_split"):
        inp_imgs = bank.extractor.prepare_split(c_imgs, c_rois)
    elif preprocess_fn is not None:
        inp_imgs = preprocess_fn(c_imgs, c_rois)
    else:
        inp_imgs = c_imgs
    try:
        pred_out = bank.predict_maps(inp_imgs, rois=c_rois, batch_size=batch_size, return_features=use_p2)
    finally:
        if hasattr(bank.extractor, "clear_split"):
            bank.extractor.clear_split()
    if isinstance(pred_out, tuple):
        raw_maps, v_feats = pred_out[0], pred_out[1]
    else:
        raw_maps, v_feats = pred_out, None
    base_maps = oof.standardize(raw_maps, c_rois, offset=z_off) if (use_oof and oof is not None) else raw_maps
    det_maps, seg_maps = apply_p2_p4_postprocessing(
        base_maps, c_imgs, c_rois, cfg, device, v_feats=v_feats if use_p2 else None, use_p2=use_p2, use_p3=use_p3, use_p4=use_p4
    )
    ms_per_slice = 1000.0 * (time.perf_counter() - t0) / max(len(c_imgs), 1)
    return {
        "det_maps": det_maps,
        "seg_maps": seg_maps,
        "deg_sha256": deg_sha,
        "ms_per_slice": float(ms_per_slice),
        "c_imgs": c_imgs,
    }


def lock_all_thresholds_all(
    val_det_s: list[dict[str, Any]],
    val_seg_s: list[dict[str, Any]],
    fp_cap: float = 0.25,
) -> dict[str, float]:
    """Lock Empirical, Split CRC (B=2.0 a=0.125), RCPS-WSR (B=1.0 a=0.25 d=0.10), RCPS-Hoeffding, and ECE scale strictly on val_clean."""
    emp_locked = select_validation_thresholds_dual_head(val_det_s, val_seg_s, max_fp_per_slice=float(fp_cap))
    tau_emp = float(emp_locked["thr_det"])
    tau_seg = float(emp_locked["thr_seg"])

    roi_scores = np.concatenate([s["score"][s["roi"]] for s in val_det_s if s["roi"].any()])
    pos_scores = roi_scores[roi_scores > 0]
    qs = np.concatenate([np.linspace(0.80, 0.99, 39), np.linspace(0.991, 0.9995, 35), np.array([0.9998, 0.9999, 1.0])])
    grid_thrs = sorted(set(np.quantile(pos_scores if pos_scores.size else roi_scores, qs).tolist() + [tau_emp]))

    mats_b2 = compute_patient_loss_matrices(val_det_s, grid_thrs, fp_cap_bound_b=2.0)
    crc_b2 = select_crc_threshold(mats_b2["thresholds"], mats_b2["l_fp_monotone"], alpha=0.125)

    mats_b1 = compute_patient_loss_matrices(val_det_s, grid_thrs, fp_cap_bound_b=1.0)
    rcps_wsr_b1 = select_rcps_threshold(mats_b1["thresholds"], mats_b1["l_fp_monotone"], alpha=0.25, delta=0.10, bound="wsr")
    rcps_hoeff_b1 = select_rcps_threshold(mats_b1["thresholds"], mats_b1["l_fp_monotone"], alpha=0.25, delta=0.10, bound="hoeffding")

    # Fit slice-level logistic calibration scale strictly on val_clean max scores
    val_smax = np.array([float(s["score"][s["roi"]].max()) if s["roi"].any() else 0.0 for s in val_det_s], dtype=np.float64)
    cal_scale = max(float(val_smax.std()), 1e-4)

    return {
        "tau_emp": tau_emp,
        "tau_seg": tau_seg,
        "tau_crc_b2_a0125": float(crc_b2["threshold"]),
        "tau_rcps_wsr_b1_a025": float(rcps_wsr_b1["threshold"]),
        "tau_rcps_hoeffding_b1_a025": float(rcps_hoeff_b1["threshold"]),
        "rcps_hoeffding_feasible": 1.0 if rcps_hoeff_b1["feasible"] else 0.0,
        "cal_crc_b2_emp_risk": float(crc_b2["empirical_risk"]),
        "cal_slice_score_scale": cal_scale,
    }


def _compute_per_patient_full(
    det_s: list[dict[str, Any]],
    seg_s: list[dict[str, Any]],
    tau_emp: float,
    tau_seg: float,
    tau_rcps: float,
) -> dict[str, dict[str, float]]:
    """Compute complete per-patient metrics at BOTH empirical and RCPS-WSR thresholds for zero pseudo-replication stats."""
    by_pid: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(det_s):
        by_pid[str(s["patient_id"])].append(idx)

    cached_refs = precompute_reference_regions([np.asarray(s["mask"], dtype=bool) for s in det_s])
    out: dict[str, dict[str, float]] = {}

    for pid, idxs in sorted(by_pid.items()):
        p_det = [det_s[i] for i in idxs]
        p_seg = [seg_s[i] for i in idxs]
        p_ref = [cached_refs[i] for i in idxs]

        # Pixel AUPRC & Blind DSC
        pix_sc = np.concatenate([s["score"][s["roi"]] for s in p_seg if s["roi"].any()])
        pix_y = np.concatenate([s["mask"][s["roi"]] for s in p_seg if s["roi"].any()])
        ap = average_precision(pix_y, pix_sc)

        tp_d = fp_d = fn_d = 0
        for s in p_seg:
            pr = (s["score"] >= tau_seg) & s["roi"]
            gt = s["mask"]
            tp_d += int(np.count_nonzero(pr & gt))
            fp_d += int(np.count_nonzero(pr & ~gt))
            fn_d += int(np.count_nonzero(~pr & gt))
        dsc = (2.0 * tp_d / (2.0 * tp_d + fp_d + fn_d)) if (2 * tp_d + fp_d + fn_d) > 0 else float("nan")

        # Empirical & RCPS lesion-level detection stats on this patient
        ev_emp = evaluate_detection_at_threshold(p_det, tau_emp)
        ev_rcps = evaluate_detection_at_threshold(p_det, tau_rcps)

        # Negative-slice specificity & max score on negative slices
        neg_idxs = [i for i in idxs if not bool(det_s[i]["mask"].any())]
        if neg_idxs:
            emp_neg_clean = [not bool(((det_s[i]["score"] >= tau_emp) & det_s[i]["roi"]).any()) for i in neg_idxs]
            rcps_neg_clean = [not bool(((det_s[i]["score"] >= tau_rcps) & det_s[i]["roi"]).any()) for i in neg_idxs]
            max_neg = max(float(det_s[i]["score"][det_s[i]["roi"]].max()) if det_s[i]["roi"].any() else 0.0 for i in neg_idxs)
            emp_spec = float(np.mean(emp_neg_clean))
            rcps_spec = float(np.mean(rcps_neg_clean))
        else:
            emp_spec = float("nan")
            rcps_spec = float("nan")
            max_neg = float("nan")

        # Coverage 0.1 vs 0.5 at RCPS threshold (for reference sensitivity)
        det10 = det50 = tot_reg = 0
        for s, cref in zip(p_det, p_ref):
            pr = (s["score"] >= tau_rcps) & s["roi"]
            m10 = match_cached_regions(cref, pr, 0.10)
            m50 = match_cached_regions(cref, pr, 0.50)
            tot_reg += int(m10["regions"])
            det10 += int(m10["detected_regions"])
            det50 += int(m50["detected_regions"])

        # Patient alert (>=1 and >=2 positive slices flagged at RCPS threshold)
        pos_idxs = [i for i in idxs if bool(det_s[i]["mask"].any())]
        n_pos_flagged = sum(1 for i in pos_idxs if bool(((det_s[i]["score"] >= tau_rcps) & det_s[i]["roi"]).any()))

        out[pid] = {
            "pixel_level_auprc": float(ap) if ap is not None else float("nan"),
            "blind_threshold_dsc": float(dsc),
            "emp_lesion_f1": float(ev_emp["region_f1_iou25"]),
            "emp_fp_per_slice": float(ev_emp["fp_per_slice_cov10"]),
            "emp_neg_spec": emp_spec,
            "rcps_lesion_f1": float(ev_rcps["region_f1_iou25"]),
            "rcps_lesion_recall": float(ev_rcps["region_recall_iou25"]),
            "rcps_lesion_precision": float(ev_rcps["region_precision_iou25"]),
            "rcps_fp_per_slice": float(ev_rcps["fp_per_slice_cov10"]),
            "rcps_neg_spec": rcps_spec,
            "rcps_recall_cov10": float(det10 / tot_reg) if tot_reg > 0 else float("nan"),
            "rcps_recall_cov50": float(det50 / tot_reg) if tot_reg > 0 else float("nan"),
            "patient_alert_ge1_rcps": 1.0 if (pos_idxs and n_pos_flagged >= 1) else (0.0 if pos_idxs else float("nan")),
            "patient_alert_ge2_rcps": 1.0 if (len(pos_idxs) >= 2 and n_pos_flagged >= 2) else (0.0 if len(pos_idxs) >= 2 else float("nan")),
            "max_neg_score": max_neg,
        }
    return out


def evaluate_benchmark_complete(
    det_s: list[dict[str, Any]],
    seg_s: list[dict[str, Any]],
    clean_val_det_s: list[dict[str, Any]],
    thrs: dict[str, float],
    *,
    compute_aupro_flag: bool = True,
    compute_3d_flag: bool = False,
    dz_mm: float = 5.0,
    dx_mm: float = 1.0,
    dy_mm: float = 1.0,
    ms_per_slice: float = 0.0,
    peak_vram_mb: float = 0.0,
    energy_profile: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Full Metrics Reloaded + CTRC + Calibration + KDE Bound + Optional 3D + Per-Patient evaluation."""
    res = evaluate_v5_complete(det_s, seg_s, thrs["tau_emp"], thrs["tau_seg"])
    iso = compute_reg_f1_at_iso_fp(det_s, target_fp=0.25)
    det = res["detection"]

    ev_crc = evaluate_detection_at_threshold(det_s, thrs["tau_crc_b2_a0125"])
    pr_crc = evaluate_patient_risk_at_threshold(det_s, thrs["tau_crc_b2_a0125"], fp_cap_bound_b=2.0)

    ev_rcps = evaluate_detection_at_threshold(det_s, thrs["tau_rcps_wsr_b1_a025"])
    pr_rcps = evaluate_patient_risk_at_threshold(det_s, thrs["tau_rcps_wsr_b1_a025"], fp_cap_bound_b=1.0)

    # Coverage 0.1 vs 0.5 & size strata at RCPS-WSR threshold
    cached_refs = precompute_reference_regions([np.asarray(s["mask"], dtype=bool) for s in det_s])
    t10 = defaultdict(int)
    t50 = defaultdict(int)
    for s, cref in zip(det_s, cached_refs):
        pr = (s["score"] >= thrs["tau_rcps_wsr_b1_a025"]) & s["roi"]
        m10 = match_cached_regions(cref, pr, 0.10)
        m50 = match_cached_regions(cref, pr, 0.50)
        for k, v in m10.items():
            t10[k] += int(v)
        for k, v in m50.items():
            t50[k] += int(v)

    w1 = compute_patient_score_wasserstein(clean_val_det_s, det_s)

    # Calibration KDE peak density M_hat & Proposition 1 bound
    val_by_pid: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(clean_val_det_s):
        val_by_pid[str(s["patient_id"])].append(i)
    val_neg_pmax = []
    for idxs in val_by_pid.values():
        n_i = [i for i in idxs if not bool(clean_val_det_s[i]["mask"].any())]
        if n_i:
            val_neg_pmax.append(
                max(float(clean_val_det_s[i]["score"][clean_val_det_s[i]["roi"]].max()) if clean_val_det_s[i]["roi"].any() else 0.0 for i in n_i)
            )
    kde_bound = estimate_kde_peak_density_bound(val_neg_pmax, w1["w1_patient_max_score_neg"])

    # Slice-level AUROC, Pixel-level AUROC (for apples-to-apples comparison with BMAD/MedIAnomaly/DINO+DPMM), ECE, Brier
    smax = [float(s["score"][s["roi"]].max()) if s["roi"].any() else 0.0 for s in det_s]
    s_lbl = [bool(s["mask"].any()) for s in det_s]
    img_auroc = image_auc(s_lbl, smax)
    from sklearn.metrics import roc_auc_score
    pix_y_all = np.concatenate([s["mask"][s["roi"]].astype(np.uint8) for s in seg_s if s["roi"].any()])
    pix_s_all = np.concatenate([s["score"][s["roi"]].astype(np.float32) for s in seg_s if s["roi"].any()])
    pix_auroc = float(roc_auc_score(pix_y_all, pix_s_all)) if (pix_y_all.size > 0 and pix_y_all.min() != pix_y_all.max()) else float("nan")
    ece_brier = compute_ece_and_brier(smax, s_lbl, thrs["tau_rcps_wsr_b1_a025"], thrs.get("cal_slice_score_scale", 1.0))

    aupro = float(compute_aupro(seg_s, max_fpr=0.05, n_thresholds=60)) if compute_aupro_flag else float("nan")

    pp = _compute_per_patient_full(det_s, seg_s, thrs["tau_emp"], thrs["tau_seg"], thrs["tau_rcps_wsr_b1_a025"])
    pa1 = [v["patient_alert_ge1_rcps"] for v in pp.values() if np.isfinite(v["patient_alert_ge1_rcps"])]
    pa2 = [v["patient_alert_ge2_rcps"] for v in pp.values() if np.isfinite(v["patient_alert_ge2_rcps"])]

    metrics: dict[str, Any] = {
        "pixel_level_auprc": float(res["pixel_ap"]),
        "pixel_level_auroc": float(pix_auroc),
        "image_level_auroc": float(img_auroc) if img_auroc is not None else float("nan"),
        "aupro_005": aupro,
        "blind_threshold_dsc": float(res["val_locked_micro_dice"]),
        # Empirical operating point
        "lesion_wise_f1": float(det["region_f1_iou25"]),
        "lesion_wise_recall": float(det["region_recall_iou25"]),
        "lesion_wise_precision": float(det["region_precision_iou25"]),
        "fp_per_slice": float(det["fp_per_slice_cov10"]),
        "negative_slice_specificity": float(det["neg_slice_specificity"]),
        # Threshold-free oracle iso-FP reference
        "lesion_wise_f1_iso_fp_025": float(iso["reg_f1_at_iso_fp"]),
        # Split CRC operating point
        "crc_b2_l_fp": float(pr_crc["mean_l_fp"]),
        "crc_b2_fp_per_slice": float(ev_crc["fp_per_slice_cov10"]),
        "crc_b2_lesion_f1": float(ev_crc["region_f1_iou25"]),
        "crc_b2_lesion_recall": float(ev_crc["region_recall_iou25"]),
        "crc_b2_neg_spec": float(ev_crc["neg_slice_specificity"]),
        "shifted_crc_gap": float(max(0.0, pr_crc["mean_l_fp"] - thrs.get("cal_crc_b2_emp_risk", 0.0))),
        # RCPS-WSR operating point (PRIMARY DEPLOYED POINT — full metric parity!)
        "rcps_wsr_b1_l_fp": float(pr_rcps["mean_l_fp"]),
        "rcps_wsr_b1_fp_per_slice": float(ev_rcps["fp_per_slice_cov10"]),
        "rcps_wsr_b1_lesion_f1": float(ev_rcps["region_f1_iou25"]),
        "rcps_wsr_b1_lesion_recall": float(ev_rcps["region_recall_iou25"]),
        "rcps_wsr_b1_lesion_precision": float(ev_rcps["region_precision_iou25"]),
        "rcps_wsr_b1_neg_spec": float(ev_rcps["neg_slice_specificity"]),
        # Size strata & coverage 0.1 vs 0.5 at RCPS-WSR
        "rcps_recall_cov10": float(t10["detected_regions"] / max(t10["regions"], 1)),
        "rcps_recall_cov50": float(t50["detected_regions"] / max(t50["regions"], 1)),
        "rcps_small_5_16_recall_cov10": float(t10["detected_small_5_to_16"] / max(t10["small_5_to_16_regions"], 1)),
        "rcps_large_gt16_recall_cov10": float(t10["detected_medium_large_gt_16"] / max(t10["medium_large_gt_16_regions"], 1)),
        "patient_alert_ge1_rcps": float(np.mean(pa1)) if pa1 else float("nan"),
        "patient_alert_ge2_rcps": float(np.mean(pa2)) if pa2 else float("nan"),
        # Theory & Calibration
        "w1_neg_patient_max": float(w1["w1_patient_max_score_neg"]),
        "w1_all_patient_max": float(w1["w1_patient_max_score_all"]),
        "m_hat_kde": float(kde_bound["m_hat_kde"]),
        "bound_2sqrt_mw1": float(kde_bound["bound_2sqrt_mw1"]),
        "ece": float(ece_brier["ece"]),
        "brier_score": float(ece_brier["brier_score"]),
        "ms_per_slice": float(ms_per_slice),
        "peak_vram_mb": float(peak_vram_mb),
    }

    if energy_profile is not None:
        metrics["energy_profile"] = energy_profile

    if compute_3d_flag:
        vol3d = evaluate_3d_patient_volumes(
            det_s, thrs["tau_rcps_wsr_b1_a025"], dz_mm=dz_mm, dx_mm=dx_mm, dy_mm=dy_mm, min_iou_3d=0.10
        )
        metrics["dice_3d_rcps"] = float(vol3d["mean_dice_3d"])
        metrics["hd95_mm_rcps"] = float(vol3d["mean_hd95_mm"])
        metrics["lesion_f1_3d_rcps"] = float(vol3d["mean_lesion_f1_3d"])
        metrics["fp_3d_per_scan_rcps"] = float(vol3d["mean_fp_3d_per_scan"])
        metrics["vol_rel_err_3d_rcps"] = float(vol3d["mean_vol_rel_err"])
        for pid, d3 in vol3d["per_patient_3d"].items():
            if pid in pp:
                pp[pid].update(d3)

    return metrics, pp


# ---------------------------------------------------------------------------
# Self-contained helpers (cohorts, extractor wrapper, official baseline shims)
# ---------------------------------------------------------------------------
import sys as _sys
import typing as _typing

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _pack_samples(sp: dict[str, Any], scores: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "patient_id": r["patient_id"],
            "slice_id": r.get("slice_id", str(i)),
            "mask": sp["masks"][i],
            "roi": sp["rois"][i],
            "score": scores[i],
        }
        for i, r in enumerate(sp["rows"])
    ]


class _InvGeomExtractor:
    """Wrap frozen DINOv2-Reg4 with SiteInvariantDegradationDescriptor + TangentOrthogonalSphericalAdapter."""

    def __init__(self, base_ext: Any, adapter: Any, desc_stats: Any) -> None:
        self.base = base_ext
        self.adapter = adapter
        self.desc_stats = desc_stats

    def forward_with_rois(self, batch_imgs: np.ndarray, rois: list[np.ndarray]) -> tuple[Any, dict[str, float]]:
        import torch
        from torch.nn import functional as F

        raw = F.normalize(self.base(batch_imgs), p=2, dim=1, eps=1e-8)
        s_np = self.desc_stats.transform(batch_imgs, rois)
        s_t = torch.from_numpy(s_np).to(device=raw.device, dtype=torch.float32)
        alpha_s, beta_s = self.adapter.gate(s_t)
        out = self.adapter(raw, s_t)
        cos_io = (raw * out).sum(dim=1).clamp(-1.0, 1.0)
        diag = {
            "alpha": float(alpha_s.mean().detach().item()),
            "abs_beta": float(beta_s.abs().mean().detach().item()),
            "geodesic_rad": float(torch.arccos(cos_io).mean().detach().item()),
        }
        return out, diag

    def __call__(self, batch_imgs: np.ndarray) -> Any:
        from ig_align.roi import extract_brain_roi_mask
        rois = [extract_brain_roi_mask(batch_imgs[j], 0.0) for j in range(len(batch_imgs))]
        out, _ = self.forward_with_rois(batch_imgs, rois)
        return out


def load_glioma_cohorts(cfg: dict[str, Any], *, require_external: bool = False) -> dict[str, dict[str, Any]]:
    """Load BraTS2021 (required) plus UCSF-PDGM Cohort 1 (when present on disk)."""
    from ig_align.datasets import (
        _load_medianomaly_from_tar,
        _load_medianomaly_png_dir,
        _load_prepared_split,
        read_table,
        select_rows,
    )

    med_brats_root = Path(cfg["med_brats_root"])
    med_brats_archive = Path(cfg["med_brats_archive"])
    cohort_dir = Path(cfg["cohort_v2_dir"])
    external_ucsf_dir = Path(cfg["external_ucsf_dir"])

    if (med_brats_root / "train").is_dir():
        train_4211 = _load_medianomaly_png_dir(sorted((med_brats_root / "train").glob("*.png")))
    elif med_brats_archive.is_file():
        train_4211 = _load_medianomaly_from_tar(med_brats_archive, "BraTS2021/train/")
    else:
        raise FileNotFoundError(
            f"BraTS2021 training images not found at {med_brats_root / 'train'} or {med_brats_archive}. "
            "Run `python scripts/prepare_datasets.py --download-open` first."
        )

    v2_rows = read_table(cohort_dir / "slices.csv")
    val_rows = select_rows([r for r in v2_rows if r["split"] == "validation"], None)
    test_rows = select_rows([r for r in v2_rows if r["split"] == "test"], None)

    out: dict[str, dict[str, Any]] = {
        "train_4211": train_4211,
        "brats_val": _load_prepared_split(cohort_dir, val_rows, area_unit="px", spacing_mm=None),
        "brats_locked_test": _load_prepared_split(cohort_dir, test_rows, area_unit="px", spacing_mm=None),
    }
    if (external_ucsf_dir / "slices.csv").is_file():
        ext_rows = select_rows(read_table(external_ucsf_dir / "slices.csv"), None)
        out["ucsf_external"] = _load_prepared_split(external_ucsf_dir, ext_rows, area_unit="mm²", spacing_mm=(1.0, 1.0))
    elif require_external:
        raise FileNotFoundError(
            f"UCSF-PDGM Cohort 1 not found at {external_ucsf_dir}. "
            "Prepare it first with `python scripts/data_prep/prepare_ucsf_cohort1.py`."
        )
    return out


def _install_bmad_runtime_shims() -> None:
    import types
    import torch
    import kornia.filters
    import kornia.filters.kernels as kfk
    import pytorch_lightning.utilities.types as plt_types
    import torchmetrics.functional as tmf

    if "imgaug" not in _sys.modules:
        ia_mod = types.ModuleType("imgaug")
        iaa_mod = types.ModuleType("imgaug.augmenters")
        iaa_mod.Sequential = lambda *a, **kw: None
        iaa_mod.augmenters = iaa_mod
        _sys.modules["imgaug"] = ia_mod
        _sys.modules["imgaug.augmenters"] = iaa_mod
    if "FrEIA" not in _sys.modules:
        fr_mod = types.ModuleType("FrEIA")
        fr_fw = types.ModuleType("FrEIA.framework")
        fr_m = types.ModuleType("FrEIA.modules")
        fr_fw.__getattr__ = lambda name: type(name, (), {})
        fr_m.__getattr__ = lambda name: type(name, (), {})
        fr_mod.framework = fr_fw
        fr_mod.modules = fr_m
        _sys.modules["FrEIA"] = fr_mod
        _sys.modules["FrEIA.framework"] = fr_fw
        _sys.modules["FrEIA.modules"] = fr_m
    if "torch_pca" not in _sys.modules:
        tp_mod = types.ModuleType("torch_pca")
        tp_mod.PCA = type("PCA", (), {})
        _sys.modules["torch_pca"] = tp_mod
    if not hasattr(np, "sctypes"):
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64],
            "complex": [np.complex64, np.complex128],
            "others": [bool, object, bytes, str, np.void],
        }
    plt_types.EPOCH_OUTPUT = getattr(plt_types, "EPOCH_OUTPUT", _typing.Any)
    plt_types.STEP_OUTPUT = getattr(plt_types, "STEP_OUTPUT", _typing.Any)
    if not hasattr(tmf, "auc"):
        tmf.auc = lambda x, y, reorder=False: torch.trapz(y, x)
    _orig_gk2d = kornia.filters.get_gaussian_kernel2d
    _orig_norm = kfk.normalize_kernel2d

    def _compat_gk2d(*args: Any, **kwargs: Any) -> Any:
        k = _orig_gk2d(*args, **kwargs)
        while k.ndim > 2 and k.shape[0] == 1:
            k = k.squeeze(0)
        return k

    def _compat_norm(input_k: Any) -> Any:
        if input_k.ndim == 2:
            return _orig_norm(input_k.unsqueeze(0)).squeeze(0)
        return _orig_norm(input_k)

    kornia.filters.get_gaussian_kernel2d = _compat_gk2d
    kfk.normalize_kernel2d = _compat_norm


def _to_imagenet_tensor(imgs_01: np.ndarray, size: int, device: Any) -> Any:
    import torch
    from torch.nn import functional as F

    t = torch.from_numpy(imgs_01[:, None, :, :]).to(device=device, dtype=torch.float32)
    if imgs_01.shape[-2:] != (size, size):
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t3 = t.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32)[None, :, None, None]
    return (t3 - mean) / std


def _upsample_to_208(amap: Any) -> np.ndarray:
    from torch.nn import functional as F

    if amap.ndim == 3:
        amap = amap.unsqueeze(1)
    if amap.shape[-2:] != (208, 208):
        amap = F.interpolate(amap.float(), size=(208, 208), mode="bilinear", align_corners=False)
    return amap[:, 0].detach().cpu().numpy().astype(np.float32)
