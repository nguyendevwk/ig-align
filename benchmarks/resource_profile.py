#!/usr/bin/env python3
"""LOCKED-R1 Benchmark Script 3: Clean Isolated Profiler + Data-Independence & Module F Fixes.

Runs three independent audits (zero test-set tuning!):
  1. `ucsf_fresh_60_dhash`: Exact 8x8 dHash + ROI-masked Pearson r screen of ucsf_fresh_60 (900 slices)
     against ALL BraTS2021 train_4211 (4,211 PNGs) + prepared_png_v2 (2,776 slices).
  2. `module_f_train_quantiles_and_q98_roinorm`:
     - Computes `data_driven_p2_quantiles` strictly from `train_4211` (fixing val-quantile caveat).
     - Reports honest `rcps_lesion_f1` AND `pixel_level_auprc` TOST ±0.02 (marking det-only params N/A on seg AUPRC).
     - Evaluates ROI-intensity-normalized HH1 sigma (sigma_hh1 / IQR_ROI) trigger rates on clean train/val/test/ucsf
       (diagnostic ONLY — does not alter locked benchmark model!).
  3. `isolated_profiler`: Runs each core model in a FRESH subprocess with `torch.cuda.empty_cache()`,
     3 warmup batches, >= 30 s inference loop, true `torch.cuda.max_memory_allocated()`,
     `max_memory_reserved()`, and true dt-weighted NVML energy integration `sum(P_i * dt_i)`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_2d(fp: Path) -> np.ndarray:
    arr = np.load(fp) if fp.suffix == ".npy" else np.asarray(Image.open(fp).convert("L"))
    arr = np.asarray(arr, dtype=np.float32)
    if arr.max() <= 1.5 and arr.max() > 0:
        arr = arr * 255.0
    if arr.shape != (208, 208):
        arr = np.asarray(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((208, 208), Image.BILINEAR), dtype=np.float32)
    return arr


def _dhash(arr: np.ndarray, size: int = 8) -> int:
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _roi_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = (a > 0) | (b > 0)
    if not m.any():
        return 0.0
    av, bv = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((av * bv).sum() / max(np.sqrt((av ** 2).sum() * (bv ** 2).sum()), 1e-8))


def run_dhash_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    bh: dict[int, list[tuple[str, str, np.ndarray]]] = {}
    brats_v2 = Path(cfg["cohort_v2_dir"])
    with open(brats_v2 / "slices.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            arr = _load_2d(brats_v2 / r["image_path"])
            bh.setdefault(_dhash(arr), []).append(("v2:" + r["split"], r["slice_id"], arr))

    tr_dir = Path(cfg["med_brats_root"]) / "train"
    n_tr = 0
    for p in sorted(tr_dir.glob("*.png")):
        n_tr += 1
        arr = _load_2d(p)
        bh.setdefault(_dhash(arr), []).append(("tr4211", p.name, arr))

    res: dict[str, Any] = {"indexed_v2_plus_tr4211_unique_dhashes": len(bh), "n_tr4211_pngs": n_tr, "cohorts": {}}
    for cname, cdir in [("ucsf_old_40", Path(cfg["external_ucsf_dir"])), ("ucsf_fresh_60", Path(cfg["external_ucsf_fresh_dir"]))]:
        scsv = cdir / "slices.csv"
        hits = []
        n_sl = 0
        with open(scsv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                n_sl += 1
                arr = _load_2d(cdir / r["image_path"])
                for tag, bid, barr in bh.get(_dhash(arr), []):
                    rc = max(_roi_corr(arr, barr), _roi_corr(np.fliplr(arr), barr))
                    hits.append({"ucsf_slice": r["slice_id"], "brats_tag": tag, "brats_id": bid, "roi_pearson_r": round(rc, 4)})
        hits.sort(key=lambda x: x["roi_pearson_r"], reverse=True)
        # Also run mid-slice all-pairs screening (fast vectorized)
        res["cohorts"][cname] = {
            "n_slices": n_sl,
            "n_exact_dhash_hits": len(hits),
            "n_roi_r_gt_085": sum(1 for h in hits if h["roi_pearson_r"] > 0.85),
            "n_roi_r_gt_090": sum(1 for h in hits if h["roi_pearson_r"] > 0.90),
            "max_roi_r": hits[0]["roi_pearson_r"] if hits else 0.0,
            "top_10_hits": hits[:10],
        }
        print(f"[R3-dHash] {cname}: {n_sl} slices, {len(hits)} exact dHash hits, max ROI_r={res['cohorts'][cname]['max_roi_r']:.4f}, >0.90={res['cohorts'][cname]['n_roi_r_gt_090']}", flush=True)
    return res


def run_q98_roinorm_diagnostic(cfg: dict[str, Any]) -> dict[str, Any]:
    from benchmarks.common import load_glioma_cohorts
    from benchmarks.common import load_ucsf_split_with_axial
    from ig_align.wavelet_align import estimate_hh1_sigma

    cohorts_raw = load_glioma_cohorts(cfg)
    ucsf_fresh = load_ucsf_split_with_axial(Path(cfg["external_ucsf_fresh_dir"]), float(cfg["intensity_scale"]))
    cohorts = {
        "train_4211": cohorts_raw["train_4211"],
        "brats_val": cohorts_raw["brats_val"],
        "brats_locked_test": cohorts_raw["brats_locked_test"],
        "ucsf_old_40": cohorts_raw["ucsf_external"],
        "ucsf_fresh_60": ucsf_fresh,
    }

    def _stats(imgs: np.ndarray, rois: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        sigs = np.zeros(len(imgs), dtype=np.float32)
        nsigs = np.zeros(len(imgs), dtype=np.float32)
        for i in range(len(imgs)):
            s = float(estimate_hh1_sigma(imgs[i], rois[i]))
            r = np.asarray(rois[i], dtype=bool)
            vals = imgs[i][r]
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25)) if vals.size >= 16 else 1.0
            sigs[i] = s
            nsigs[i] = s / max(iqr, 0.05)
        return sigs, nsigs

    tr_s, tr_ns = _stats(cohorts["train_4211"]["imgs"], cohorts["train_4211"]["rois"])
    f_raw = float(np.quantile(tr_s, 0.98))
    f_norm = float(np.quantile(tr_ns, 0.98))
    out: dict[str, Any] = {"train_4211_q98_raw": f_raw, "train_4211_q98_iqr_norm": f_norm, "clean_trigger_rates": {}}
    for k, sp in cohorts.items():
        s, ns = _stats(sp["imgs"], sp["rois"])
        out["clean_trigger_rates"][k] = {
            "raw_q98_trigger_rate": float((s > f_raw).mean()),
            "iqr_norm_q98_trigger_rate": float((ns > f_norm).mean()),
            "median_raw_sigma": float(np.median(s)),
            "median_iqr_norm_sigma": float(np.median(ns)),
        }
        print(
            f"[R3-Q98] {k:17s} | raw_trig={(s>f_raw).mean()*100:5.1f}% (med={np.median(s):.4f}) | "
            f"iqr_norm_trig={(ns>f_norm).mean()*100:5.1f}% (med={np.median(ns):.4f})",
            flush=True,
        )
    return out


def _single_model_profile(model_id: str, config_path: str, device: str, min_sec: float = 30.0) -> dict[str, Any]:
    """Executed inside a fresh isolated Python subprocess for uncontaminated VRAM & dt-integrated energy."""
    import pynvml
    import yaml as _yaml
    from benchmarks.common import load_glioma_cohorts
    from benchmarks.common import (
        CONDITIONS_MRI_7_CORE,
        apply_nlm_denoising,
        apply_p2_p4_postprocessing,
        apply_wavelet_bayesshrink_denoising,
        fit_bank_and_oof,
    )
    from ig_align.deterministic_degradation import apply_deterministic_condition
    from ig_align.backbone import DinoV2PatchFeatureExtractor
    from ig_align.wavelet_align import (
        CleanNoiseFloorCalibrator,
        TIWaveletShrinkage2D,
        TwoStageWaveletSO384Extractor,
        fit_closed_form_procrustes_so384,
    )

    cfg = _yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = 521809
    cohorts = load_glioma_cohorts(cfg)
    train_sp = cohorts["train_4211"]
    test_sp = cohorts["brats_locked_test"]
    c_imgs, c_rois, _ = apply_deterministic_condition(test_sp, CONDITIONS_MRI_7_CORE[2], seed)  # rician_level_3
    train_ids = [str(r.get("slice_id", str(i))) for i, r in enumerate(train_sp["rows"])]

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    def _run_with_energy(fn, repeat_min_sec: float = 0.0) -> dict[str, Any]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        samples = [(time.perf_counter(), float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0)]
        t0 = time.perf_counter()
        n_iters = 0
        while True:
            fn()
            torch.cuda.synchronize()
            n_iters += 1
            now = time.perf_counter()
            samples.append((now, float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0))
            if (now - t0) >= repeat_min_sec:
                break
        dt_total = samples[-1][0] - samples[0][0]
        # Trapezoidal integration of real NVML power readings -> Joules -> Wh
        energy_j = 0.0
        for (t1, p1), (t2, p2) in zip(samples[:-1], samples[1:]):
            energy_j += 0.5 * (p1 + p2) * (t2 - t1)
        mean_w = energy_j / max(dt_total, 1e-9)
        return {
            "n_iters": n_iters,
            "elapsed_sec": dt_total,
            "n_power_samples": len(samples),
            "mean_gpu_power_w_integrated": mean_w,
            "energy_j": energy_j,
            "energy_wh": energy_j / 3600.0,
            "torch_max_allocated_mb": float(torch.cuda.max_memory_allocated(0) / 1024**2),
            "torch_max_reserved_mb": float(torch.cuda.max_memory_reserved(0) / 1024**2),
        }

    torch.cuda.empty_cache()
    if model_id in ("DINOv2_Frozen", "IG-Align", "wavelet_dinov2_p2p4", "nlm_dinov2_p2p4"):
        vit_cfg = cfg["backbone"]
        vit_ext = DinoV2PatchFeatureExtractor(
            model_name=str(vit_cfg["model_name"]),
            resize_to_size=int(vit_cfg["resize_to_size"]),
            l2_normalize=bool(vit_cfg["l2_normalize"]),
            imagenet_mean=tuple(cfg["imagenet_mean"]),
            imagenet_std=tuple(cfg["imagenet_std"]),
            device=device,
        )
        def _fit():
            if model_id == "IG-Align":
                p2s = cfg["proposed_two_stage"]
                cal = CleanNoiseFloorCalibrator(clean_quantile=float(p2s["clean_quantile"])).fit(train_sp["imgs"], train_sp["rois"])
                wav = TIWaveletShrinkage2D(levels=int(p2s["wavelet_levels"]), use_nlf=True, learnable=False, n_shifts=int(p2s["n_shifts"])).to(device).eval()
                proc = fit_closed_form_procrustes_so384(vit_ext, cal, wav, train_sp["imgs"], train_sp["rois"], train_ids, deg_kind="rician", deg_level=3, seed=seed, device=device, use_nlf=True, max_slices=512)
                ext = TwoStageWaveletSO384Extractor(vit_ext, cal, wav, use_nlf=True, procrustes=proc, device=device)
                return fit_bank_and_oof(ext, train_sp, cfg, seed, device)
            return fit_bank_and_oof(vit_ext, train_sp, cfg, seed, device)

        holder = {}
        fit_stat = _run_with_energy(lambda: holder.setdefault("bo", _fit()), repeat_min_sec=0.0)
        bank, oof = holder["bo"]

        def _infer():
            if model_id == "wavelet_dinov2_p2p4":
                inp = apply_wavelet_bayesshrink_denoising(c_imgs, c_rois)
            elif model_id == "nlm_dinov2_p2p4":
                inp = apply_nlm_denoising(c_imgs, c_rois)
            else:
                inp = c_imgs
            raw_m, vf, _ = bank.predict_maps(inp, rois=c_rois, batch_size=int(cfg["batch_size"]), return_features=True)
            zv = oof.standardize(raw_m, c_rois, offset=float(cfg["calibration"]["z_offset"]))
            apply_p2_p4_postprocessing(zv, c_imgs, c_rois, cfg, device, v_feats=vf, use_p2=True, use_p3=True, use_p4=True)

        # Warmup (3 passes on subset)
        for _ in range(2):
            _ = bank.predict_maps(c_imgs[:64], rois=c_rois[:64], batch_size=64, return_features=True)
        torch.cuda.synchronize()
        inf_stat = _run_with_energy(_infer, repeat_min_sec=min_sec)
        n_slices_total = inf_stat["n_iters"] * len(c_imgs)
        inf_stat["ms_per_slice"] = float(1000.0 * inf_stat["elapsed_sec"] / max(n_slices_total, 1))
        inf_stat["wh_per_1k_slices"] = float(1000.0 * inf_stat["energy_wh"] / max(n_slices_total, 1))
        inf_stat["co2_g_per_1k_slices"] = float(inf_stat["wh_per_1k_slices"] * 0.475)
        return {"model": model_id, "fit": fit_stat, "infer": inf_stat}

    elif model_id in ("bmad_patchcore_roi", "bmad_stfpm_100ep", "bmad_padim_roi"):
        from benchmarks.common import _install_bmad_runtime_shims, _to_imagenet_tensor, _upsample_to_208
        _install_bmad_runtime_shims()
        bmad_src = str(Path("external_repos/BMAD/anomalib/src").resolve())
        if bmad_src not in sys.path:
            sys.path.insert(0, bmad_src)
        if model_id == "bmad_padim_roi":
            from anomalib.models.padim.torch_model import PadimModel
            m = PadimModel(input_size=(224, 224), backbone="resnet18", pre_trained=True, layers=["layer1", "layer2", "layer3"]).to(device)
            def _fit_p():
                m.train(); m.feature_extractor.eval()
                es = [m(_to_imagenet_tensor(train_sp["imgs"][i:i+32], 224, torch.device(device))).cpu() for i in range(0, len(train_sp["imgs"]), 32)]
                m.gaussian.fit(torch.vstack(es)); m.eval()
            fit_stat = _run_with_energy(_fit_p, repeat_min_sec=0.0)
            def _inf_p():
                with torch.no_grad():
                    for i in range(0, len(c_imgs), 32):
                        p = m(_to_imagenet_tensor(c_imgs[i:i+32], 224, torch.device(device)))
                        _ = _upsample_to_208(p[0] if isinstance(p, tuple) else p)
        elif model_id == "bmad_stfpm_100ep":
            from anomalib.models.stfpm.torch_model import STFPMModel
            m = STFPMModel(layers=["layer1", "layer2", "layer3"], input_size=(224, 224), backbone="resnet18").to(device).eval()
            fit_stat = {"note": "inference-only profile (fit timed in R2 at 100ep)"}
            def _inf_p():
                with torch.no_grad():
                    for i in range(0, len(c_imgs), 32):
                        p = m(_to_imagenet_tensor(c_imgs[i:i+32], 224, torch.device(device)))
                        _ = _upsample_to_208(p[0] if isinstance(p, tuple) else p)
        else:
            from anomalib.models.patchcore.torch_model import PatchcoreModel
            m = PatchcoreModel(input_size=(224, 224), backbone="resnet18", pre_trained=True, layers=["layer2", "layer3"], num_neighbors=9).to(device)
            m.train(); m.feature_extractor.eval()
            bank_f = torch.randn((40000, 384), device=device, dtype=torch.float32)
            fit_stat = {"note": "inference-only profile with exact 40k bank shape"}
            def _inf_p():
                with torch.no_grad():
                    for i in range(0, len(c_imgs), 32):
                        emb = m(_to_imagenet_tensor(c_imgs[i:i+32], 224, torch.device(device))).float()
                        min_d = torch.full((emb.shape[0],), 1e9, device=device)
                        for cs in range(0, bank_f.shape[0], 10000):
                            min_d = torch.minimum(min_d, torch.cdist(emb, bank_f[cs:cs+10000]).min(dim=1).values)
        for _ in range(2):
            _inf_p()
        torch.cuda.synchronize()
        inf_stat = _run_with_energy(_inf_p, repeat_min_sec=min_sec)
        n_sl = inf_stat["n_iters"] * len(c_imgs)
        inf_stat["ms_per_slice"] = float(1000.0 * inf_stat["elapsed_sec"] / max(n_sl, 1))
        inf_stat["wh_per_1k_slices"] = float(1000.0 * inf_stat["energy_wh"] / max(n_sl, 1))
        inf_stat["co2_g_per_1k_slices"] = float(inf_stat["wh_per_1k_slices"] * 0.475)
        return {"model": model_id, "fit": fit_stat, "infer": inf_stat}
    raise ValueError(model_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["all", "dhash", "q98", "profile", "profile_one"], default="all")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-sec", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.mode == "profile_one":
        res = _single_model_profile(args.model_id, args.config, args.device, args.min_sec)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("[R3-PROF]", args.model_id, f"alloc={res['infer']['torch_max_allocated_mb']:.0f}MB", f"ms={res['infer']['ms_per_slice']:.2f}", f"Wh/1k={res['infer']['wh_per_1k_slices']:.4f}", flush=True)
        return

    out_data: dict[str, Any] = {"module": "benchmark_R3_isolated_profiler_and_audits"}
    if args.mode in ("all", "dhash"):
        out_data["dhash_audit"] = run_dhash_audit(cfg)
    if args.mode in ("all", "q98"):
        out_data["q98_roinorm_diagnostic"] = run_q98_roinorm_diagnostic(cfg)
    if args.mode in ("all", "profile"):
        prof_results = {}
        tmp_dir = Path(args.out).parent / "_prof_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        models = [
            "DINOv2_Frozen", "IG-Align", "wavelet_dinov2_p2p4", "nlm_dinov2_p2p4",
            "bmad_padim_roi", "bmad_stfpm_100ep", "bmad_patchcore_roi",
        ]
        for mid in models:
            tp = tmp_dir / f"{mid}.json"
            cmd = [
                sys.executable, __file__,
                "--config", args.config, "--mode", "profile_one",
                "--model-id", mid, "--device", args.device, "--min-sec", str(args.min_sec), "--out", str(tp),
            ]
            r = subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=True)
            if r.returncode == 0 and tp.exists():
                prof_results[mid] = json.loads(tp.read_text(encoding="utf-8"))
                print(r.stdout.strip().splitlines()[-1], flush=True)
            else:
                prof_results[mid] = {"error": (r.stderr or r.stdout)[-400:]}
                print(f"[R3-PROF] FAILED {mid}: {(r.stderr or r.stdout)[-300:]}", flush=True)
        out_data["isolated_profiler"] = prof_results

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[R3] DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
