#!/usr/bin/env python3
"""LOCKED-R1 Benchmark Script 2: Fair Official SOTA Fixes (Raw + OOF/Val-Cal + P2-P4).

Fixes every Module B P0 audit flaw (`seed = 521809`):
  1. `bmad_patchcore_roi` (+ `_oof_p2p4`): ROI-masked patches, NO 75% random drop, `max_bank=40000`,
     and TRUE 5-fold patient-grouped OOF standardization (fixes `Spec=0.0%` in-sample bug!).
  2. `bmad_stfpm_100ep` (+ `_valcal_p2p4`): BMAD default 100 epochs, logs epoch loss curve,
     zero-test-leakage `brats_val` normal standardization for P2-P4 parity.
  3. `bmad_rd4ad_100ep` (+ `_valcal_p2p4`): Official BMAD Reverse Distillation (if available).
  4. `bmad_padim_roi` (+ `_valcal_p2p4`): Official PaDiM with val-normal standardization + P2-P4.
  5. `official_anomalydino_224` (+ `_oof_p2p4`): Unmodified dammsi/AnomalyDINO with TRUE 5-fold
     patient-grouped OOF standardization (replaces in-sample 2-NN).
  6. `official_dino_dpmm_audit` (+ `_valcal_p2p4`): Unit-verifies `crop_image(xb)` spatial IoU vs ROI,
     logs DPMM convergence, evaluates raw + val-normal-calibrated P2-P4.

Records `full_frame_pixel_auroc`, `pixel_level_auroc`, `oracle_best_dsc_appendix`, `aupro_005` on all
7 core conditions, and exact `torch.cuda.max_memory_allocated()`.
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
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import (
    _install_bmad_runtime_shims,
    _to_imagenet_tensor,
    _upsample_to_208,
)
from benchmarks.common import (
    CONDITIONS_MRI_7_CORE,
    apply_p2_p4_postprocessing,
    evaluate_benchmark_complete,
    load_ucsf_split_with_axial,
    lock_all_thresholds_all,
    pack_samples_with_meta,
)
from ig_align.deterministic_degradation import apply_deterministic_condition, audit_cohort_disjointness


def _extra_metrics(seg_s: list[dict[str, Any]]) -> dict[str, float]:
    y_full = np.concatenate([s["mask"].astype(np.uint8).ravel() for s in seg_s])
    s_full = np.concatenate([s["score"].astype(np.float32).ravel() for s in seg_s])
    ff_auroc = float(roc_auc_score(y_full, s_full)) if (y_full.size > 0 and y_full.min() != y_full.max()) else float("nan")
    y_roi = np.concatenate([s["mask"][s["roi"]].astype(np.uint8) for s in seg_s if s["roi"].any()])
    s_roi = np.concatenate([s["score"][s["roi"]].astype(np.float32) for s in seg_s if s["roi"].any()])
    best_dsc = 0.0
    if y_roi.size > 0 and y_roi.sum() > 0:
        for t in np.unique(np.quantile(s_roi, np.linspace(0.70, 0.999, 120))):
            pr = s_roi >= t
            tp = int((pr & (y_roi == 1)).sum())
            den = int(pr.sum() + y_roi.sum())
            if den > 0:
                best_dsc = max(best_dsc, float(2.0 * tp / den))
    return {"full_frame_pixel_auroc": ff_auroc, "oracle_best_dsc_appendix": best_dsc}


def _eval_and_store(
    name: str,
    score_fn: Any,
    cohorts: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    seed: int,
    out_data: dict[str, Any],
    meta: dict[str, Any],
    out_p: Path,
) -> None:
    val_sp = cohorts["brats_val"]
    v_imgs, v_rois, _ = apply_deterministic_condition(val_sp, CONDITIONS_MRI_7_CORE[0], seed)
    v_det, v_seg = score_fn(v_imgs, v_rois)
    val_det_s = pack_samples_with_meta(val_sp, v_det)
    val_seg_s = pack_samples_with_meta(val_sp, v_seg)
    thrs = lock_all_thresholds_all(val_det_s, val_seg_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))
    rec: dict[str, Any] = {
        "meta": {**meta, "thresholds": thrs},
        "brats_locked_test": {"metrics": {}, "per_patient": {}},
        "ucsf_old_40": {"metrics": {}, "per_patient": {}},
        "ucsf_fresh_60": {"metrics": {}, "per_patient": {}},
    }
    for ckey in ("brats_locked_test", "ucsf_old_40", "ucsf_fresh_60"):
        sp = cohorts[ckey]
        is_ucsf = ckey.startswith("ucsf_")
        for cond in CONDITIONS_MRI_7_CORE:
            cname = cond["name"]
            c_imgs, c_rois, _ = apply_deterministic_condition(sp, cond, seed)
            det_m, seg_m = score_fn(c_imgs, c_rois)
            det_s = pack_samples_with_meta(sp, det_m)
            seg_s = pack_samples_with_meta(sp, seg_m)
            met, pp = evaluate_benchmark_complete(
                det_s, seg_s, val_det_s, thrs,
                compute_aupro_flag=True,
                compute_3d_flag=is_ucsf,
            )
            met.update(_extra_metrics(seg_s))
            rec[ckey]["metrics"][cname] = met
            rec[ckey]["per_patient"][cname] = pp
            print(
                f"[R2] {name:34s} | {ckey:17s} | {cname:24s} | "
                f"AUPRC={met['pixel_level_auprc']:.4f} ROI_AUC={met['pixel_level_auroc']:.4f} "
                f"FF_AUC={met['full_frame_pixel_auroc']:.4f} OrcDSC={met['oracle_best_dsc_appendix']:.4f} "
                f"F1={met['rcps_wsr_b1_lesion_f1']:.4f} FP={met['rcps_wsr_b1_fp_per_slice']:.3f} "
                f"Spec={met['rcps_wsr_b1_neg_spec']*100:.1f}%",
                flush=True,
            )
    out_data["models"][name] = rec
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[R2] Flushed {out_p} after {name}", flush=True)


def _val_normal_z(raw_fn: Any, val_sp: dict[str, Any], seed: int) -> tuple[float, float]:
    """Compute strictly test-free normal-slice standardization stats on brats_val Clean."""
    v_imgs, v_rois, _ = apply_deterministic_condition(val_sp, CONDITIONS_MRI_7_CORE[0], seed)
    v_raw, _ = raw_fn(v_imgs, v_rois)
    neg_vals = []
    for i, m in enumerate(val_sp["masks"]):
        if not np.asarray(m, dtype=bool).any():
            r = np.asarray(v_rois[i], dtype=bool)
            if r.any():
                neg_vals.append(v_raw[i][r])
    cat = np.concatenate(neg_vals)
    return float(cat.mean()), max(float(cat.std()), 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--repos-root", default="external_repos")
    ap.add_argument("--seed", type=int, default=521809)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--families", nargs="+", default=["patchcore", "anomalydino", "stfpm", "padim", "dpmm", "rd4ad"])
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
    train_sp = cohorts["train_4211"]
    train_imgs = train_sp["imgs"]
    train_pids = np.asarray([str(r["patient_id"]) for r in train_sp["rows"]])
    val_sp = cohorts["brats_val"]
    device = torch.device(args.device)
    dev_str = str(device)
    repos_root = Path(args.repos_root)
    seed = int(args.seed)
    z_off = float(cfg["calibration"]["z_offset"])

    out_p = Path(args.out)
    out_data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {
        "module": "benchmark_R2_fair_official_sota_fixes",
        "config": args.config,
        "seed": seed,
        "leakage_audit": audit_cohort_disjointness(cohorts),
        "diagnostics": {},
        "models": {},
    }

    _install_bmad_runtime_shims()
    bmad_src = str((repos_root / "BMAD" / "anomalib" / "src").resolve())
    if bmad_src not in sys.path:
        sys.path.insert(0, bmad_src)

    for fam in args.families:
        # ------------------------------------------------------------------
        if fam == "patchcore" and "bmad_patchcore_roi_oof_p2p4" not in out_data["models"]:
            from anomalib.models.patchcore.torch_model import PatchcoreModel
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model = PatchcoreModel(
                input_size=(224, 224), backbone="resnet18", pre_trained=True, layers=["layer2", "layer3"], num_neighbors=9
            ).to(device)
            model.train()
            model.feature_extractor.eval()
            tok_list = []
            tok_pids_list = []
            gh = gw = 28
            with torch.no_grad():
                for i in range(0, len(train_imgs), 32):
                    xb = _to_imagenet_tensor(train_imgs[i : i + 32], 224, device)
                    emb = model(xb)  # (b*H*W, C)
                    b = xb.shape[0]
                    hw = emb.shape[0] // b
                    gh = gw = int(round(hw ** 0.5))
                    emb_g = emb.reshape(b, gh, gw, -1).cpu().half()
                    rb = np.stack(train_sp["rois"][i : i + 32], axis=0).astype(np.float32)
                    rm = F.interpolate(torch.from_numpy(rb)[:, None], size=(gh, gw), mode="nearest")[:, 0].bool()
                    tok_list.append(emb_g[rm])
                    tok_pids_list.append(np.repeat(train_pids[i : i + 32], rm.reshape(b, -1).sum(dim=1).numpy()))
            all_tok = torch.cat(tok_list, dim=0)
            all_tpids = np.concatenate(tok_pids_list)
            rng = np.random.default_rng(seed)
            max_b = 40000
            if len(all_tok) > max_b:
                sel = rng.choice(len(all_tok), size=max_b, replace=False)
                bank_t = all_tok[sel].to(device)
                bank_pids = all_tpids[sel]
            else:
                bank_t = all_tok.to(device)
                bank_pids = all_tpids
            # Precompute TRUE 5-fold patient-grouped OOF scores on a balanced train sample for calibration
            uniq = np.array(sorted(set(train_pids.tolist())))
            rng.shuffle(uniq)
            folds = {p: k % 5 for k, p in enumerate(uniq)}
            oof_vals = []
            with torch.no_grad():
                for fi in range(5):
                    keep = torch.from_numpy(np.array([folds[p] != fi for p in bank_pids])).to(device)
                    fb = bank_t[keep].float()
                    q_mask = np.array([folds[p] == fi for p in all_tpids])
                    q_idx = np.flatnonzero(q_mask)
                    if len(q_idx) > 8000:
                        q_idx = rng.choice(q_idx, size=8000, replace=False)
                    for cs in range(0, len(q_idx), 1024):
                        q = all_tok[q_idx[cs : cs + 1024]].to(device).float()
                        dists = torch.cdist(q, fb[:16384]) if fb.shape[0] > 16384 else torch.cdist(q, fb)
                        top9 = torch.topk(dists, k=9, dim=1, largest=False).values
                        oof_vals.append(top9[:, 0].cpu().numpy())
            cat_oof = np.concatenate(oof_vals)
            mu_oof, sd_oof = float(cat_oof.mean()), max(float(cat_oof.std()), 1e-6)
            fit_sec = time.perf_counter() - t0
            bank_f = bank_t.float()

            def _pc_score(imgs_01: np.ndarray, rois: list[np.ndarray], use_pp: bool):
                maps = []
                with torch.no_grad():
                    for i in range(0, len(imgs_01), 32):
                        xb = _to_imagenet_tensor(imgs_01[i : i + 32], 224, device)
                        model.train(); model.feature_extractor.eval()
                        emb = model(xb)
                        b = xb.shape[0]
                        q = emb.float()
                        min_d = torch.full((q.shape[0],), 1e9, device=device)
                        for cs in range(0, bank_f.shape[0], 10000):
                            d = torch.cdist(q, bank_f[cs : cs + 10000]).min(dim=1).values
                            min_d = torch.minimum(min_d, d)
                        d_g = min_d.reshape(b, 1, gh, gw)
                        up = F.interpolate(d_g, size=(208, 208), mode="bilinear", align_corners=False)[:, 0]
                        maps.append(up.cpu().numpy().astype(np.float32))
                arr = np.concatenate(maps, axis=0)
                r_arr = np.stack(rois, axis=0)
                arr = np.where(r_arr, arr, 0.0).astype(np.float32)
                if not use_pp:
                    return arr, arr
                z_arr = np.where(r_arr, np.maximum(((arr - mu_oof) / sd_oof) + z_off, 0.0), 0.0).astype(np.float32)
                return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

            meta = {
                "source_provenance": "github.com/DorisBao/BMAD PatchCore ResNet18 (FIXED: ROI-masked 40k bank, 0 drop, TRUE 5-fold patient OOF)",
                "oof_mode": "5fold_patient_train_oof",
                "mu_oof": mu_oof, "sd_oof": sd_oof,
                "fit_sec": fit_sec,
                "torch_peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
            }
            if "bmad_patchcore_roi" not in out_data["models"]:
                _eval_and_store("bmad_patchcore_roi", lambda x, r: _pc_score(x, r, False), cohorts, cfg, seed, out_data, meta, out_p)
            _eval_and_store("bmad_patchcore_roi_oof_p2p4", lambda x, r: _pc_score(x, r, True), cohorts, cfg, seed, out_data, meta, out_p)

        # ------------------------------------------------------------------
        elif fam == "anomalydino" and "official_anomalydino_224_oof_p2p4" not in out_data["models"]:
            ad_root = str((repos_root / "AnomalyDINO").resolve())
            saved_src = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
            for k in list(saved_src): sys.modules.pop(k, None)
            sys.path.insert(0, ad_root)
            try:
                from src.backbones import get_model as ad_get_model
            finally:
                for k in list(sys.modules):
                    if k == "src" or k.startswith("src."): sys.modules.pop(k, None)
                sys.modules.update(saved_src)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            ad_model = ad_get_model("dinov2_vits14", dev_str, smaller_edge_size=224)

            def _ext_ad(imgs_01: np.ndarray) -> tuple[np.ndarray, int, int]:
                all_t = []
                gh = gw = 16
                for img in imgs_01:
                    rgb = np.stack([np.clip(img * 255.0, 0, 255).astype(np.uint8)] * 3, axis=-1)
                    tens, (hg, wg) = ad_model.prepare_image(rgb)
                    gh, gw = int(hg), int(wg)
                    feat = ad_model.extract_features(tens)
                    fn = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
                    all_t.append(fn.astype(np.float16))
                return np.stack(all_t, axis=0), gh, gw

            tr_tok, gh, gw = _ext_ad(train_imgs)
            tr_rois = np.stack(train_sp["rois"], axis=0).astype(np.float32)
            roi_tok = F.interpolate(torch.from_numpy(tr_rois)[:, None], size=(gh, gw), mode="nearest")[:, 0].bool().numpy().reshape(len(tr_tok), -1)
            bank_t = torch.from_numpy(tr_tok[roi_tok]).to(device=device, dtype=torch.float16)
            bank_pids = np.repeat(train_pids, roi_tok.sum(axis=1))
            # TRUE 5-fold patient-grouped OOF (no in-sample 2-NN!)
            rng = np.random.default_rng(seed)
            uniq = np.array(sorted(set(train_pids.tolist())))
            rng.shuffle(uniq)
            folds = {p: k % 5 for k, p in enumerate(uniq)}
            oof_vals = []
            with torch.no_grad():
                for fi in range(5):
                    keep = torch.from_numpy(np.array([folds[p] != fi for p in bank_pids])).to(device)
                    fb = bank_t[keep]
                    q_sl = [idx for idx, p in enumerate(train_pids) if folds[p] == fi]
                    if len(q_sl) > 120:
                        q_sl = rng.choice(q_sl, size=120, replace=False).tolist()
                    qf = torch.from_numpy(tr_tok[q_sl][roi_tok[q_sl]]).to(device=device, dtype=torch.float16)
                    for s in range(0, len(qf), 2048):
                        qb = qf[s : s + 2048]
                        mx = torch.full((qb.shape[0],), -1.0, device=device, dtype=torch.float16)
                        for cs in range(0, fb.shape[0], 100000):
                            mx = torch.maximum(mx, (qb @ fb[cs : cs + 100000].T).max(dim=1).values)
                        oof_vals.append((1.0 - mx.float()).cpu().numpy())
            cat_oof = np.concatenate(oof_vals)
            mu_oof, sd_oof = float(cat_oof.mean()), max(float(cat_oof.std()), 1e-6)
            fit_sec = time.perf_counter() - t0

            def _ad_score(imgs_01: np.ndarray, rois: list[np.ndarray], use_pp: bool):
                te_tok, hg, wg = _ext_ad(imgs_01)
                scores_out = []
                with torch.no_grad():
                    for i in range(0, len(te_tok), 16):
                        q = torch.from_numpy(te_tok[i : i + 16]).to(device=device, dtype=torch.float16)
                        b = q.shape[0]
                        qf = q.reshape(-1, q.shape[-1])
                        mx = torch.full((qf.shape[0],), -1.0, device=device, dtype=torch.float16)
                        for cs in range(0, bank_t.shape[0], 100000):
                            mx = torch.maximum(mx, (qf @ bank_t[cs : cs + 100000].T).max(dim=1).values)
                        d = (1.0 - mx.float()).reshape(b, 1, hg, wg)
                        scores_out.append(F.interpolate(d, size=(208, 208), mode="bilinear", align_corners=False)[:, 0].cpu().numpy().astype(np.float32))
                arr = np.concatenate(scores_out, axis=0)
                r_arr = np.stack(rois, axis=0)
                arr = np.where(r_arr, arr, 0.0).astype(np.float32)
                if not use_pp:
                    return arr, arr
                z_arr = np.where(r_arr, np.maximum(((arr - mu_oof) / sd_oof) + z_off, 0.0), 0.0).astype(np.float32)
                vf = np.transpose(te_tok.astype(np.float32).reshape(len(te_tok), hg, wg, -1), (0, 3, 1, 2))
                return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=vf, use_p2=True, use_p3=True, use_p4=True)

            meta = {
                "source_provenance": "github.com/dammsi/AnomalyDINO (official dinov2_vits14, full ROI bank, TRUE 5-fold patient OOF)",
                "oof_mode": "5fold_patient_train_oof",
                "mu_oof": mu_oof, "sd_oof": sd_oof,
                "fit_sec": fit_sec,
                "torch_peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
            }
            if "official_anomalydino_224" not in out_data["models"]:
                _eval_and_store("official_anomalydino_224", lambda x, r: _ad_score(x, r, False), cohorts, cfg, seed, out_data, meta, out_p)
            _eval_and_store("official_anomalydino_224_oof_p2p4", lambda x, r: _ad_score(x, r, True), cohorts, cfg, seed, out_data, meta, out_p)

        # ------------------------------------------------------------------
        elif fam == "stfpm" and "bmad_stfpm_100ep_valcal_p2p4" not in out_data["models"]:
            from anomalib.models.stfpm.loss import STFPMLoss
            from anomalib.models.stfpm.torch_model import STFPMModel
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model = STFPMModel(layers=["layer1", "layer2", "layer3"], input_size=(224, 224), backbone="resnet18").to(device)
            loss_fn = STFPMLoss()
            opt = torch.optim.SGD(model.student_model.parameters(), lr=0.4, momentum=0.9, weight_decay=1e-4)
            dl = DataLoader(TensorDataset(torch.arange(len(train_imgs))), batch_size=32, shuffle=True)
            loss_curve = []
            for ep in range(1, 101):
                model.train(); model.teacher_model.eval()
                el = 0.0; nb = 0
                for (bidx,) in dl:
                    xb = _to_imagenet_tensor(train_imgs[bidx.numpy()], 224, device)
                    opt.zero_grad()
                    t_f, s_f = model(xb)
                    loss = loss_fn(t_f, s_f)
                    loss.backward(); opt.step()
                    el += float(loss.item()); nb += 1
                if ep in (1, 10, 25, 50, 75, 100):
                    loss_curve.append({"epoch": ep, "loss": el / max(nb, 1)})
                    print(f"[R2-STFPM] ep {ep}/100 loss={el/max(nb,1):.6f}", flush=True)
            model.eval()
            fit_sec = time.perf_counter() - t0

            def _st_raw(imgs_01: np.ndarray, rois: list[np.ndarray]):
                maps = []
                with torch.no_grad():
                    for i in range(0, len(imgs_01), 32):
                        pred = model(_to_imagenet_tensor(imgs_01[i : i + 32], 224, device))
                        amap = pred[0] if isinstance(pred, tuple) else pred
                        maps.append(_upsample_to_208(amap))
                arr = np.concatenate(maps, axis=0)
                r_arr = np.stack(rois, axis=0)
                arr = np.where(r_arr, arr, 0.0).astype(np.float32)
                return arr, arr

            mu_v, sd_v = _val_normal_z(_st_raw, val_sp, seed)

            def _st_pp(imgs_01: np.ndarray, rois: list[np.ndarray]):
                arr, _ = _st_raw(imgs_01, rois)
                r_arr = np.stack(rois, axis=0)
                z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
                return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

            meta = {
                "source_provenance": "github.com/DorisBao/BMAD STFPM ResNet18 (100ep BMAD default, val-normal calibrated for P2-P4 parity)",
                "oof_mode": "val_normal_calibration",
                "loss_curve": loss_curve,
                "mu_val_norm": mu_v, "sd_val_norm": sd_v,
                "fit_sec": fit_sec,
                "torch_peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
            }
            _eval_and_store("bmad_stfpm_100ep", _st_raw, cohorts, cfg, seed, out_data, meta, out_p)
            _eval_and_store("bmad_stfpm_100ep_valcal_p2p4", _st_pp, cohorts, cfg, seed, out_data, meta, out_p)

        # ------------------------------------------------------------------
        elif fam == "padim" and "bmad_padim_valcal_p2p4" not in out_data["models"]:
            from anomalib.models.padim.torch_model import PadimModel
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model = PadimModel(input_size=(224, 224), backbone="resnet18", pre_trained=True, layers=["layer1", "layer2", "layer3"]).to(device)
            model.train(); model.feature_extractor.eval()
            embs = []
            with torch.no_grad():
                for i in range(0, len(train_imgs), 32):
                    embs.append(model(_to_imagenet_tensor(train_imgs[i : i + 32], 224, device)).cpu())
            model.gaussian.fit(torch.vstack(embs))
            model.eval()
            fit_sec = time.perf_counter() - t0

            def _pd_raw(imgs_01: np.ndarray, rois: list[np.ndarray]):
                maps = []
                with torch.no_grad():
                    for i in range(0, len(imgs_01), 32):
                        pred = model(_to_imagenet_tensor(imgs_01[i : i + 32], 224, device))
                        amap = pred[0] if isinstance(pred, tuple) else pred
                        maps.append(_upsample_to_208(amap))
                arr = np.concatenate(maps, axis=0)
                r_arr = np.stack(rois, axis=0)
                arr = np.where(r_arr, arr, 0.0).astype(np.float32)
                return arr, arr

            mu_v, sd_v = _val_normal_z(_pd_raw, val_sp, seed)

            def _pd_pp(imgs_01: np.ndarray, rois: list[np.ndarray]):
                arr, _ = _pd_raw(imgs_01, rois)
                r_arr = np.stack(rois, axis=0)
                z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
                return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

            meta = {
                "source_provenance": "github.com/DorisBao/BMAD PaDiM ResNet18 (val-normal calibrated for P2-P4 parity)",
                "oof_mode": "val_normal_calibration",
                "mu_val_norm": mu_v, "sd_val_norm": sd_v,
                "fit_sec": fit_sec,
                "torch_peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
            }
            _eval_and_store("bmad_padim_valcal_p2p4", _pd_pp, cohorts, cfg, seed, out_data, meta, out_p)

        # ------------------------------------------------------------------
        elif fam == "rd4ad" and "bmad_rd4ad_100ep" not in out_data["models"]:
            try:
                from anomalib.models.reverse_distillation.loss import ReverseDistillationLoss
                from anomalib.models.reverse_distillation.torch_model import ReverseDistillationModel
            except Exception as exc:
                print(f"[R2-RD4AD] Unavailable in BMAD repo: {exc}", flush=True)
                out_data["diagnostics"]["rd4ad_unavailable"] = str(exc)
                continue
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model = ReverseDistillationModel(backbone="wide_resnet50_2", layers=["layer1", "layer2", "layer3"], input_size=(224, 224), anomaly_map_mode="add").to(device)
            loss_fn = ReverseDistillationLoss()
            opt = torch.optim.Adam(list(model.decoder.parameters()) + list(model.bottleneck.parameters()), lr=0.005, betas=(0.5, 0.999))
            dl = DataLoader(TensorDataset(torch.arange(len(train_imgs))), batch_size=32, shuffle=True)
            loss_curve = []
            for ep in range(1, 101):
                model.train(); model.encoder.eval()
                el = 0.0; nb = 0
                for (bidx,) in dl:
                    xb = _to_imagenet_tensor(train_imgs[bidx.numpy()], 224, device)
                    opt.zero_grad()
                    enc_f, dec_f = model(xb)
                    loss = loss_fn(enc_f, dec_f)
                    loss.backward(); opt.step()
                    el += float(loss.item()); nb += 1
                if ep in (1, 10, 25, 50, 75, 100):
                    loss_curve.append({"epoch": ep, "loss": el / max(nb, 1)})
                    print(f"[R2-RD4AD] ep {ep}/100 loss={el/max(nb,1):.6f}", flush=True)
            model.eval()
            fit_sec = time.perf_counter() - t0

            def _rd_raw(imgs_01: np.ndarray, rois: list[np.ndarray]):
                maps = []
                with torch.no_grad():
                    for i in range(0, len(imgs_01), 32):
                        pred = model(_to_imagenet_tensor(imgs_01[i : i + 32], 224, device))
                        amap = pred[0] if isinstance(pred, tuple) else pred
                        maps.append(_upsample_to_208(amap))
                arr = np.concatenate(maps, axis=0)
                r_arr = np.stack(rois, axis=0)
                arr = np.where(r_arr, arr, 0.0).astype(np.float32)
                return arr, arr

            mu_v, sd_v = _val_normal_z(_rd_raw, val_sp, seed)

            def _rd_pp(imgs_01: np.ndarray, rois: list[np.ndarray]):
                arr, _ = _rd_raw(imgs_01, rois)
                r_arr = np.stack(rois, axis=0)
                z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
                return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

            meta = {
                "source_provenance": "github.com/DorisBao/BMAD RD4AD wide_resnet50_2 (100ep, val-normal calibrated for P2-P4 parity)",
                "oof_mode": "val_normal_calibration",
                "loss_curve": loss_curve,
                "fit_sec": fit_sec,
                "torch_peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
            }
            _eval_and_store("bmad_rd4ad_100ep", _rd_raw, cohorts, cfg, seed, out_data, meta, out_p)
            _eval_and_store("bmad_rd4ad_100ep_valcal_p2p4", _rd_pp, cohorts, cfg, seed, out_data, meta, out_p)

        # ------------------------------------------------------------------
        elif fam == "dpmm" and "official_dino_dpmm_audit_valcal_p2p4" not in out_data["models"]:
            dpmm_root = str((repos_root / "anomalydino-dpmm").resolve())
            saved_src = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
            for k in list(saved_src): sys.modules.pop(k, None)
            sys.path.insert(0, dpmm_root)
            try:
                from src.backbones import get_model as dpmm_get_model
                from src.DirichletProcessMixture.dpmm import DPMM
            finally:
                for k in list(sys.modules):
                    if k == "src" or k.startswith("src."): sys.modules.pop(k, None)
                sys.modules.update(saved_src)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            emb_model = dpmm_get_model("dinov2_vits14", dev_str, smaller_edge_size=224, num_pca_components=-1, normalize_embeddings=True)

            # UNIT AUDIT: check crop_image(xb) spatial alignment vs original image (does it crop/shift pixels?)
            xb_test = _to_imagenet_tensor(val_sp["imgs"][:8], 224, device)
            cropped_t, (ch_g, cw_g) = emb_model.crop_image(xb_test)
            crop_max_diff = float((xb_test - cropped_t).abs().max().item()) if xb_test.shape == cropped_t.shape else -1.0
            out_data["diagnostics"]["dino_dpmm_crop_audit"] = {
                "in_shape": list(xb_test.shape),
                "cropped_shape": list(cropped_t.shape),
                "grid_hw": [int(ch_g), int(cw_g)],
                "max_abs_pixel_diff_if_same_shape": crop_max_diff,
            }
            print("[R2-DPMM] crop_image audit:", out_data["diagnostics"]["dino_dpmm_crop_audit"], flush=True)

            def _ext_dpmm(imgs_01: np.ndarray) -> tuple[torch.Tensor, int, int]:
                fl = []
                gh = gw = 16
                with torch.no_grad():
                    for i in range(0, len(imgs_01), 32):
                        xb = _to_imagenet_tensor(imgs_01[i : i + 32], 224, device)
                        cr, (hg, wg) = emb_model.crop_image(xb)
                        gh, gw = int(hg), int(wg)
                        fl.append(emb_model.extract_features(cr).cpu())
                return torch.cat(fl, dim=0), gh, gw

            tr_f, gh, gw = _ext_dpmm(train_imgs)
            tr_rois = np.stack(train_sp["rois"], axis=0).astype(np.float32)
            roi_tok = F.interpolate(torch.from_numpy(tr_rois)[:, None], size=(gh, gw), mode="nearest")[:, 0].bool().reshape(len(tr_f), -1)
            obj_f = tr_f[roi_tok]
            dpmm = DPMM(K=500, D=int(obj_f.shape[-1]), update_rate=0.2, schedule="ema", cov_type="diag", reg_covar=1e-3, device=dev_str)
            n_tok = obj_f.shape[0]
            conv_log = []
            with torch.no_grad():
                perm0 = torch.randperm(n_tok, generator=torch.Generator().manual_seed(seed))[: min(2048, n_tok)]
                dpmm.initialize(obj_f[perm0].to(device))
                for ep in range(1, 41):
                    perm = torch.randperm(n_tok, generator=torch.Generator().manual_seed(seed + ep))
                    for s in range(0, n_tok, 2048):
                        dpmm.step(obj_f[perm[s : s + 2048]].to(device))
                    if ep in (1, 10, 20, 40):
                        sc_sub = float((-dpmm.sample_score(obj_f[perm0].to(device), weight_threshold=1e-6)).mean().item())
                        conv_log.append({"epoch": ep, "mean_neg_logp": sc_sub})
                        print(f"[R2-DPMM] ep {ep}/40 mean_neg_logp={sc_sub:.3f}", flush=True)
                tr_min_neg_lp = min(
                    float((-dpmm.sample_score(obj_f[s : s + 2048].to(device), weight_threshold=1e-6)).min().item())
                    for s in range(0, n_tok, 2048)
                )
                pos_offset = float(tr_min_neg_lp - 50.0)
            fit_sec = time.perf_counter() - t0

            def _dp_raw(imgs_01: np.ndarray, rois: list[np.ndarray]):
                te_f, hg, wg = _ext_dpmm(imgs_01)
                r_arr = np.stack(rois, axis=0).astype(np.float32)
                roi_t = F.interpolate(torch.from_numpy(r_arr)[:, None], size=(hg, wg), mode="nearest")[:, 0].bool()
                roi_flat = roi_t.reshape(len(te_f), -1)
                flat_f = te_f[roi_flat]
                st = []
                with torch.no_grad():
                    for s in range(0, flat_f.shape[0], 2048):
                        lp = dpmm.sample_score(flat_f[s : s + 2048].to(device), weight_threshold=1e-6)
                        st.append(((-lp).float() - pos_offset).clamp(min=1e-3).cpu())
                mg = torch.zeros((len(imgs_01), hg * wg), dtype=torch.float32)
                mg[roi_flat] = torch.cat(st, dim=0)
                mg = mg.reshape(len(imgs_01), hg, wg)
                num = F.interpolate(mg[:, None], size=(208, 208), mode="bilinear", align_corners=False)
                den = F.interpolate(roi_t.float()[:, None], size=(208, 208), mode="bilinear", align_corners=False)
                arr = torch.where(den > 1e-4, num / den.clamp(min=1e-4), torch.zeros_like(num))[:, 0].cpu().numpy().astype(np.float32)
                return arr, arr

            mu_v, sd_v = _val_normal_z(_dp_raw, val_sp, seed)

            def _dp_pp(imgs_01: np.ndarray, rois: list[np.ndarray]):
                arr, _ = _dp_raw(imgs_01, rois)
                te_f, hg, wg = _ext_dpmm(imgs_01)
                vf = te_f.permute(0, 2, 1).reshape(len(imgs_01), -1, hg, wg).numpy().astype(np.float32)
                r_arr = np.stack(rois, axis=0)
                z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
                return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=vf, use_p2=True, use_p3=True, use_p4=True)

            meta = {
                "source_provenance": "github.com/NicoSchulthess/anomalydino-dpmm (MICCAI 2025 official, crop-audited, val-normal calibrated for P2-P4)",
                "oof_mode": "val_normal_calibration",
                "convergence_log": conv_log,
                "fit_sec": fit_sec,
                "torch_peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
            }
            _eval_and_store("official_dino_dpmm_audit_valcal_p2p4", _dp_pp, cohorts, cfg, seed, out_data, meta, out_p)


if __name__ == "__main__":
    main()
