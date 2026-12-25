#!/usr/bin/env python3
"""[MULTISEED] Multi-seed Official MedIAnomaly UNet DAE (250ep AMP-fp16) + Zero-Retrain IG-Align Plug-and-Play.

Exact parity with seed 521809:
  - Unmodified `github.com/caiyu6666/MedIAnomaly@507201cb` UNet (31,042,369 params), AELoss,
    Adam(lr=1e-3, wd=0), `bs=32`, `epochs=250`, AMP-fp16, preloaded `train_4211` tensors only
    (preserves upstream `ns = (ns - 0.5) * 2` unmodified; test_set never accessed during training).
  - Evaluates 4 variants across `brats_locked_test`, `ucsf_old_40`, `ucsf_fresh_60` x 7 core conditions:
      1. `official_medianomaly_dae` (raw)
      2. `official_medianomaly_dae_valcal_p2p4` (val-normal z-score + P2-P4 + RCPS-WSR)
      3. `dae_plus_nlf_ti_db2_valcal_p2p4` (Zero-Retrain NLF-TI-db2 pre-filter + DAE + P2-P4 + RCPS-WSR)
      4. `dae_plus_homo_ti_db2_valcal_p2p4` (Zero-Retrain Homo-TI-db2 pre-filter + DAE + P2-P4 + RCPS-WSR)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
torch.backends.cudnn.benchmark = True

from benchmarks.common import load_glioma_cohorts
from benchmarks.common import _upsample_to_208
from benchmarks.common import (
    CONDITIONS_MRI_7_CORE,
    apply_p2_p4_postprocessing,
    evaluate_benchmark_complete,
    load_ucsf_split_with_axial,
    lock_all_thresholds_all,
    pack_samples_with_meta,
)
from ig_align.deterministic_degradation import apply_deterministic_condition, audit_cohort_disjointness
from ig_align.wavelet_align import CleanNoiseFloorCalibrator, TIWaveletShrinkage2D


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




def _val_normal_z(raw_fn: Any, val_sp: dict[str, Any], seed: int) -> tuple[float, float]:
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


def _apply_ti_db2(
    imgs_01: np.ndarray,
    rois: list[np.ndarray],
    cal: CleanNoiseFloorCalibrator,
    wav: TIWaveletShrinkage2D,
    *,
    use_nlf: bool,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    sig_true, a_hat, b_hat, _ = cal.estimate_batch_nlf(imgs_01, rois, heteroscedastic=use_nlf)
    if float(sig_true.max()) <= 1e-8:
        return imgs_01
    out = []
    r_arr = np.stack(rois, axis=0).astype(np.float32)
    with torch.no_grad():
        for i in range(0, len(imgs_01), batch_size):
            xb = torch.from_numpy(imgs_01[i : i + batch_size, None, :, :]).to(device=device, dtype=torch.float32)
            rb = torch.from_numpy(r_arr[i : i + batch_size, None, :, :]).to(device=device, dtype=torch.float32)
            sb = torch.from_numpy(sig_true[i : i + batch_size]).to(device=device, dtype=torch.float32)
            ab = torch.from_numpy(a_hat[i : i + batch_size]).to(device=device, dtype=torch.float32)
            bb = torch.from_numpy(b_hat[i : i + batch_size]).to(device=device, dtype=torch.float32)
            den = wav(xb, sb, roi_mask=rb, a_hat=(ab if use_nlf else None), b_hat=(bb if use_nlf else None))
            den = torch.clamp(den, 0.0, 1.0) * rb
            out.append(den[:, 0].cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--repos-root", default="external_repos")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fp32", action="store_true", help="Disable AMP-fp16 (strict FP32 training for numerical stability)")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/multiseed"))
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    seed = int(args.seed)
    epochs = int(args.epochs)
    bs = int(args.batch_size)
    device = torch.device("cuda:0")
    dev_str = str(device)
    z_off = float(cfg["calibration"]["z_offset"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / f"official_medianomaly_dae_250ep_s{seed}.pt"
    out_json = args.out_dir / f"multiseed_dae_seed{seed}.json"

    med_rec = Path(args.repos_root) / "MedIAnomaly" / "reconstruction"
    if str(med_rec) not in sys.path:
        sys.path.insert(0, str(med_rec))

    med_parent = Path(cfg["med_brats_root"]).resolve().parent
    home_med = Path(os.path.expanduser("~/MedIAnomaly-Data"))
    if not home_med.exists():
        try:
            os.symlink(med_parent, home_med)
        except FileExistsError:
            pass

    from options import Options
    from train import get_method

    saved_argv = list(sys.argv)
    try:
        sys.argv = [
            "train.py", "-d", "brats", "-m", "dae",
            "-g", "0", "--input-size", "128", "-bs", str(bs),
            "--train-seed", str(seed),
        ]
        opt = Options(isTrain=True)
        opt.parse()
        opt.train["epochs"] = epochs
        opt.train["eval_freq"] = 9999

        worker = get_method(opt)
        worker.set_gpu_device()
        worker.set_seed()
        worker.set_network_loss()
        worker.set_optimizer()
        worker.set_dataloader()
    finally:
        sys.argv = saved_argv

    real_params = sum(p.numel() for p in worker.net.parameters())
    trainable_params = sum(p.numel() for p in worker.net.parameters() if p.requires_grad)
    print(f"[MULTISEED-DAE s{seed}] PARAMS={real_params:,} bs={bs} epochs={epochs} AMP-fp16", flush=True)

    x_all = torch.stack([worker.train_set[i]["img"] for i in range(len(worker.train_set))], dim=0).to(device)
    n_train = int(x_all.shape[0])

    start_ep = 1
    loss_history: list[dict[str, Any]] = []
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        worker.net.load_state_dict(state["model"])
        start_ep = int(state.get("epoch", epochs)) + 1
        loss_history = state.get("loss_history", [])
        print(f"[MULTISEED-DAE s{seed}] Resumed from {ckpt_path} at ep {start_ep}", flush=True)

    torch.cuda.reset_peak_memory_stats(0)
    use_amp = not bool(args.fp32)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    t_fit0 = time.perf_counter()
    worker.net.train()
    for ep in range(start_ep, epochs + 1):
        t_ep = time.perf_counter()
        perm = torch.randperm(n_train, device=device)
        ep_loss = 0.0
        n_seen = 0
        for s in range(0, n_train, bs):
            img = x_all[perm[s : s + bs]]
            noisy, _ = worker.add_noise(img)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                net_out = worker.net(noisy)
                loss = worker.criterion(img, net_out)
            if not torch.isfinite(loss):
                worker.optimizer.zero_grad(set_to_none=True)
                continue
            worker.optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(worker.optimizer)
                scaler.update()
            else:
                loss.backward()
                worker.optimizer.step()
            b = int(img.shape[0])
            ep_loss += float(loss.item()) * b
            n_seen += b
        avg_loss = ep_loss / max(n_seen, 1)
        dt_ep = time.perf_counter() - t_ep
        loss_history.append({"epoch": ep, "loss": avg_loss, "sec": round(dt_ep, 2)})
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            elapsed_m = (time.perf_counter() - t_fit0) / 60.0
            eta_m = dt_ep * (epochs - ep) / 60.0
            print(
                f"[MULTISEED-DAE s{seed}] ep {ep:3d}/{epochs} | loss={avg_loss:.6f} | dt={dt_ep:.2f}s | elapsed={elapsed_m:.1f}m | eta={eta_m:.1f}m",
                flush=True,
            )
        if ep % 25 == 0 or ep == epochs:
            torch.save({"epoch": ep, "model": worker.net.state_dict(), "loss_history": loss_history}, ckpt_path)
    fit_sec = time.perf_counter() - t_fit0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2))
    worker.net.eval()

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
    val_sp = cohorts["brats_val"]

    p2s = cfg["proposed_two_stage"]
    cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s["clean_quantile"])).fit(train_sp["imgs"], train_sp["rois"])
    wav_nlf = TIWaveletShrinkage2D(levels=int(p2s["wavelet_levels"]), use_nlf=True, learnable=False, n_shifts=int(p2s["n_shifts"])).to(device).eval()
    wav_homo = TIWaveletShrinkage2D(levels=int(p2s["wavelet_levels"]), use_nlf=False, learnable=False, n_shifts=int(p2s["n_shifts"])).to(device).eval()

    def _dae_raw(imgs_01: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        out_maps = []
        with torch.no_grad():
            for i in range(0, len(imgs_01), 64):
                x = torch.from_numpy(imgs_01[i : i + 64, None, :, :]).to(device=device, dtype=torch.float32)
                x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
                x = (x - 0.5) / 0.5
                net_out = worker.net(x)
                amap = worker.criterion(x, net_out, anomaly_score=True, keepdim=True)
                out_maps.append(_upsample_to_208(amap))
        arr = np.concatenate(out_maps, axis=0)
        r_arr = np.stack(rois, axis=0)
        arr = np.where(r_arr, arr, 0.0).astype(np.float32)
        return arr, arr

    mu_v, sd_v = _val_normal_z(_dae_raw, val_sp, seed)

    def _dae_valcal_p2p4(imgs_01: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        arr, _ = _dae_raw(imgs_01, rois)
        r_arr = np.stack(rois, axis=0)
        z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
        return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

    def _dae_nlf_ti_p2p4(imgs_01: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        den = _apply_ti_db2(imgs_01, rois, cal, wav_nlf, use_nlf=True, device=device)
        arr, _ = _dae_raw(den, rois)
        r_arr = np.stack(rois, axis=0)
        z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
        return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

    def _dae_homo_ti_p2p4(imgs_01: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        den = _apply_ti_db2(imgs_01, rois, cal, wav_homo, use_nlf=False, device=device)
        arr, _ = _dae_raw(den, rois)
        r_arr = np.stack(rois, axis=0)
        z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
        return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

    out_data: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {
        "module": "multiseed_official_medianomaly_dae_5seed",
        "config": args.config,
        "seed": seed,
        "leakage_audit": audit_cohort_disjointness(cohorts),
        "q98_sigma_clean_floor": float(cal.sigma_clean_floor),
        "models": {},
    }

    base_meta = {
        "source_provenance": (
            f"github.com/caiyu6666/MedIAnomaly@507201cb (official UNet DAE, {real_params:,} params, "
            f"epochs={epochs}, bs={bs}, AMP-fp16, seed={seed}; upstream ns=(ns-0.5)*2 preserved)"
        ),
        "trainable_params": int(trainable_params),
        "total_params": int(real_params),
        "fit_sec": round(fit_sec, 2),
        "torch_peak_vram_mb": round(peak_vram_mb, 2),
        "mu_val_norm": mu_v,
        "sd_val_norm": sd_v,
        "final_train_loss": float(loss_history[-1]["loss"]) if loss_history else None,
        "loss_history_tail": loss_history[-5:],
    }

    variants = [
        ("official_medianomaly_dae", _dae_raw, "raw"),
        ("official_medianomaly_dae_valcal_p2p4", _dae_valcal_p2p4, "val_normal_calibration"),
        ("dae_plus_nlf_ti_db2_valcal_p2p4", _dae_nlf_ti_p2p4, "val_normal_calibration_plus_nlf_ti_db2"),
        ("dae_plus_homo_ti_db2_valcal_p2p4", _dae_homo_ti_p2p4, "val_normal_calibration_plus_homo_ti_db2"),
    ]

    for mname, fn, oof_mode in variants:
        if mname in out_data["models"]:
            print(f"[MULTISEED-DAE s{seed}] Skipping already-done {mname}", flush=True)
            continue
        v_imgs, v_rois, _ = apply_deterministic_condition(val_sp, CONDITIONS_MRI_7_CORE[0], seed)
        v_det, v_seg = fn(v_imgs, v_rois)
        val_det_s = pack_samples_with_meta(val_sp, v_det)
        val_seg_s = pack_samples_with_meta(val_sp, v_seg)
        thrs = lock_all_thresholds_all(val_det_s, val_seg_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))
        rec: dict[str, Any] = {
            "meta": {**base_meta, "oof_mode": oof_mode, "thresholds": thrs},
            "brats_locked_test": {"metrics": {}, "per_patient": {}},
            "ucsf_old_40": {"metrics": {}, "per_patient": {}},
            "ucsf_fresh_60": {"metrics": {}, "per_patient": {}},
        }
        for ckey in ("brats_locked_test", "ucsf_old_40", "ucsf_fresh_60"):
            sp = cohorts[ckey]
            is_ucsf = ckey.startswith("ucsf_")
            for cond in CONDITIONS_MRI_7_CORE:
                cn = cond["name"]
                c_imgs, c_rois, _ = apply_deterministic_condition(sp, cond, seed)
                det_m, seg_m = fn(c_imgs, c_rois)
                det_s = pack_samples_with_meta(sp, det_m)
                seg_s = pack_samples_with_meta(sp, seg_m)
                met, pp = evaluate_benchmark_complete(
                    det_s, seg_s, val_det_s, thrs,
                    compute_aupro_flag=True,
                    compute_3d_flag=is_ucsf,
                )
                met.update(_extra_metrics(seg_s))
                rec[ckey]["metrics"][cn] = met
                rec[ckey]["per_patient"][cn] = pp
                print(
                    f"[MULTISEED-DAE s{seed}] {mname:34s} | {ckey:17s} | {cn:24s} | "
                    f"AUPRC={met['pixel_level_auprc']:.4f} F1={met['rcps_wsr_b1_lesion_f1']:.4f} "
                    f"FP={met['rcps_wsr_b1_fp_per_slice']:.3f} Spec={met['rcps_wsr_b1_neg_spec']*100:.1f}%",
                    flush=True,
                )
        out_data["models"][mname] = rec
        out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print(f"[MULTISEED-DAE s{seed}] Flushed {out_json} after {mname}", flush=True)

    # Free large checkpoint after full evaluation to keep Cloud disk clean
    if ckpt_path.exists():
        ckpt_path.unlink(missing_ok=True)
    print(f"[MULTISEED-DAE s{seed}] ALL_DONE!", flush=True)


if __name__ == "__main__":
    main()
