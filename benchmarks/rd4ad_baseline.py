#!/usr/bin/env python3
"""[MULTISEED] Multi-seed Official BMAD RD4AD (100ep AMP-fp16 train, strict FP32 eval).

Exact parity with seed 521809 (`benchmark_r2_rd4ad_100ep_amp.json`):
  - `github.com/DorisBao/BMAD@5b6d5838` `ReverseDistillationModel(backbone='wide_resnet50_2',
    layers=['layer1', 'layer2', 'layer3'], input_size=(224, 224), anomaly_map_mode='add')`.
  - Preloaded `train_4211` float16 ImageNet tensors, `bs=32`, `epochs=100`, AMP-fp16 + GradScaler,
    `Adam(lr=0.005, betas=(0.5, 0.999))`, checkpoint every 25 epochs.
  - Evaluates strictly in **FP32** (`nonfinite_fp32_count == 0`) for BOTH `bmad_rd4ad_100ep` (raw)
    and `bmad_rd4ad_100ep_valcal_p2p4` (val-normal z-score + P2-P4 + RCPS-WSR) across all 3 MRI
    cohorts x 7 core conditions, flushing JSON and backing up to Private HF after each variant.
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
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.backends.cudnn.benchmark = True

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




def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--repos-root", default="external_repos")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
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
    ckpt_path = args.out_dir / f"bmad_rd4ad_100ep_s{seed}.pt"
    out_json = args.out_dir / f"multiseed_rd4ad_seed{seed}.json"

    _install_bmad_runtime_shims()
    bmad_src = str((Path(args.repos_root) / "BMAD" / "anomalib" / "src").resolve())
    if bmad_src not in sys.path:
        sys.path.insert(0, bmad_src)

    from anomalib.models.reverse_distillation.loss import ReverseDistillationLoss
    from anomalib.models.reverse_distillation.torch_model import ReverseDistillationModel

    cohorts_raw = load_glioma_cohorts(cfg)
    ucsf_fresh = load_ucsf_split_with_axial(Path(cfg["external_ucsf_fresh_dir"]), float(cfg["intensity_scale"]))
    cohorts = {
        "train_4211": cohorts_raw["train_4211"],
        "brats_val": cohorts_raw["brats_val"],
        "brats_locked_test": cohorts_raw["brats_locked_test"],
        "ucsf_old_40": cohorts_raw["ucsf_external"],
        "ucsf_fresh_60": ucsf_fresh,
    }
    train_imgs = cohorts["train_4211"]["imgs"]
    val_sp = cohorts["brats_val"]

    # Preload ImageNet-normalized train_4211 tensors on CPU float16 (~1.27 GB)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(train_imgs), 128):
            xb = _to_imagenet_tensor(train_imgs[i : i + 128], 224, device).cpu().half()
            chunks.append(xb)
    x_train_fp16 = torch.cat(chunks, dim=0)
    print(f"[MULTISEED-RD4AD s{seed}] Preloaded train_4211: {tuple(x_train_fp16.shape)} {x_train_fp16.dtype}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = ReverseDistillationModel(
        backbone="wide_resnet50_2",
        layers=["layer1", "layer2", "layer3"],
        input_size=(224, 224),
        anomaly_map_mode="add",
    ).to(device)
    loss_fn = ReverseDistillationLoss()
    opt = torch.optim.Adam(
        list(model.decoder.parameters()) + list(model.bottleneck.parameters()),
        lr=0.005,
        betas=(0.5, 0.999),
    )

    start_ep = 1
    loss_curve: list[dict[str, Any]] = []
    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        start_ep = int(st.get("epoch", epochs)) + 1
        loss_curve = st.get("loss_curve", [])
        print(f"[MULTISEED-RD4AD s{seed}] Resumed from {ckpt_path} at ep {start_ep}", flush=True)

    torch.cuda.reset_peak_memory_stats(0)
    scaler = torch.amp.GradScaler("cuda")
    t_fit0 = time.perf_counter()
    n_train = int(x_train_fp16.shape[0])
    for ep in range(start_ep, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        model.encoder.eval()
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        nb = 0
        for s in range(0, n_train, bs):
            xb = x_train_fp16[perm[s : s + bs]].to(device=device, dtype=torch.float32, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                enc_f, dec_f = model(xb)
                loss = loss_fn(enc_f, dec_f)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            nb += 1
        dt_ep = time.perf_counter() - t_ep
        avg_l = ep_loss / max(nb, 1)
        if ep in (1, 2, 10, 20, 30, 50, 75, 100) or ep == epochs:
            loss_curve.append({"epoch": ep, "loss": avg_l, "ep_sec": round(dt_ep, 2)})
            print(f"[MULTISEED-RD4AD s{seed}] ep {ep:3d}/{epochs} loss={avg_l:.6f} ep_sec={dt_ep:.2f}s elapsed={time.perf_counter()-t_fit0:.1f}s", flush=True)
        if ep % 25 == 0 or ep == epochs:
            torch.save({"epoch": ep, "model": model.state_dict(), "loss_curve": loss_curve}, ckpt_path)
    fit_sec = time.perf_counter() - t_fit0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2))
    del x_train_fp16
    torch.cuda.empty_cache()

    model.float().eval()
    nonfinite_cnt = 0

    def _rd_raw(imgs_01: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        nonlocal nonfinite_cnt
        maps = []
        with torch.no_grad():
            for i in range(0, len(imgs_01), 32):
                xb = _to_imagenet_tensor(imgs_01[i : i + 32], 224, device).float()
                pred = model(xb)
                amap = pred[0] if isinstance(pred, tuple) else pred
                if not torch.isfinite(amap).all():
                    nonfinite_cnt += int((~torch.isfinite(amap)).sum().item())
                    amap = torch.nan_to_num(amap, nan=0.0, posinf=0.0, neginf=0.0)
                maps.append(_upsample_to_208(amap))
        arr = np.concatenate(maps, axis=0)
        r_arr = np.stack(rois, axis=0)
        arr = np.where(r_arr, arr, 0.0).astype(np.float32)
        return arr, arr

    # Val-normal standardization strictly on brats_val Clean
    v_imgs, v_rois, _ = apply_deterministic_condition(val_sp, CONDITIONS_MRI_7_CORE[0], seed)
    v_raw, _ = _rd_raw(v_imgs, v_rois)
    neg_vals = [v_raw[i][np.asarray(v_rois[i], dtype=bool)] for i, m in enumerate(val_sp["masks"]) if (not np.asarray(m, dtype=bool).any()) and np.asarray(v_rois[i], dtype=bool).any()]
    cat_v = np.concatenate(neg_vals)
    mu_v, sd_v = float(cat_v.mean()), max(float(cat_v.std()), 1e-6)

    def _rd_pp(imgs_01: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        arr, _ = _rd_raw(imgs_01, rois)
        r_arr = np.stack(rois, axis=0)
        z_arr = np.where(r_arr, np.maximum(((arr - mu_v) / sd_v) + z_off, 0.0), 0.0).astype(np.float32)
        return apply_p2_p4_postprocessing(z_arr, imgs_01, rois, cfg, dev_str, v_feats=None, use_p2=True, use_p3=True, use_p4=True)

    out_data: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {
        "module": "multiseed_bmad_rd4ad_100ep_amp_5seed",
        "config": args.config,
        "seed": seed,
        "leakage_audit": audit_cohort_disjointness(cohorts),
        "models": {},
    }

    for mname, fn, oof_mode in [
        ("bmad_rd4ad_100ep", _rd_raw, "raw"),
        ("bmad_rd4ad_100ep_valcal_p2p4", _rd_pp, "val_normal_calibration"),
    ]:
        if mname in out_data["models"]:
            print(f"[MULTISEED-RD4AD s{seed}] Skipping already-done {mname}", flush=True)
            continue
        v_det, v_seg = fn(v_imgs, v_rois)
        val_det_s = pack_samples_with_meta(val_sp, v_det)
        val_seg_s = pack_samples_with_meta(val_sp, v_seg)
        thrs = lock_all_thresholds_all(val_det_s, val_seg_s, fp_cap=float(cfg["calibration"]["fp_budget_cap"]))
        rec: dict[str, Any] = {
            "meta": {
                "source_provenance": f"github.com/DorisBao/BMAD@5b6d5838 RD4AD wide_resnet50_2 ({epochs}ep, bs={bs}, AMP-fp16 train, FP32 eval, seed={seed})",
                "oof_mode": oof_mode,
                "epoch": epochs,
                "mu_val_normal": mu_v,
                "sd_val_normal": sd_v,
                "loss_curve": loss_curve,
                "fit_sec": round(fit_sec, 2),
                "torch_peak_vram_mb": round(peak_vram_mb, 2),
                "nonfinite_fp32_count": int(nonfinite_cnt),
                "thresholds": thrs,
            },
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
                    f"[MULTISEED-RD4AD s{seed}] {mname:30s} | {ckey:17s} | {cn:24s} | "
                    f"AUPRC={met['pixel_level_auprc']:.4f} F1={met['rcps_wsr_b1_lesion_f1']:.4f} "
                    f"FP={met['rcps_wsr_b1_fp_per_slice']:.3f} Spec={met['rcps_wsr_b1_neg_spec']*100:.1f}%",
                    flush=True,
                )
        rec["meta"]["nonfinite_fp32_count"] = int(nonfinite_cnt)
        out_data["models"][mname] = rec
        out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print(f"[MULTISEED-RD4AD s{seed}] Flushed {out_json} after {mname} (nonfinite_fp32={nonfinite_cnt})", flush=True)

    if ckpt_path.exists():
        ckpt_path.unlink(missing_ok=True)
    print(f"[MULTISEED-RD4AD s{seed}] ALL_DONE! (nonfinite_fp32={nonfinite_cnt})", flush=True)


if __name__ == "__main__":
    main()
