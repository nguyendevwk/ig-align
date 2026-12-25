"""Tier 2 zero-retrain cross-pathology loaders (ISLES 2022 & MICCAI WMH 2017)."""
from __future__ import annotations

import math
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from PIL import Image

from ig_align.metrics import average_precision, evaluate_detection_at_threshold, image_auc, match_cached_regions, precompute_reference_regions
from ig_align.roi import extract_brain_roi_mask

def _pad_to_square(arr: np.ndarray, pad_val: float = 0.0) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == w:
        return arr
    side = max(h, w)
    out = np.full((side, side), pad_val, dtype=arr.dtype)
    y0, x0 = (side - h) // 2, (side - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = arr
    return out


def load_isles2022_cohort(zip_path: Path, max_patients: int = 40, input_size: int = 208) -> tuple[dict[str, Any], dict[str, Any]]:
    zf = zipfile.ZipFile(zip_path)
    names = zf.namelist()
    flairs = sorted(n for n in names if n.endswith("_FLAIR.nii.gz"))
    msk_by_sub = {}
    for m in names:
        if m.endswith("_msk.nii.gz"):
            sub = next(p for p in m.split("/") if p.startswith("sub-"))
            msk_by_sub[sub] = m

    matched = []
    for fl in flairs:
        sub = next(p for p in fl.split("/") if p.startswith("sub-"))
        if sub in msk_by_sub:
            matched.append((sub, fl, msk_by_sub[sub]))
    matched = matched[:max_patients]

    imgs, masks, rois, rows = [], [], [], []
    pat_meta = []
    with tempfile.TemporaryDirectory() as td:
        for idx, (sub, fl_name, mk_name) in enumerate(matched, 1):
            fp = Path(td) / f"{sub}_fl.nii.gz"
            mp = Path(td) / f"{sub}_mk.nii.gz"
            fp.write_bytes(zf.read(fl_name))
            mp.write_bytes(zf.read(mk_name))

            fi = nib.load(str(fp))
            mi = nib.as_closest_canonical(nib.load(str(mp)))
            fl_res = resample_from_to(fi, (mi.shape, mi.affine), order=1)

            fv = np.asarray(fl_res.dataobj, dtype=np.float32)
            fv = np.nan_to_num(fv, nan=0.0, posinf=0.0, neginf=0.0)
            fv = np.maximum(fv, 0.0)
            mv = (np.asarray(mi.dataobj, dtype=np.float32) > 0.5)

            zooms = mi.header.get_zooms()
            dx, dy, dz = float(zooms[0]), float(zooms[1]), float(zooms[2])
            side = max(fv.shape[0], fv.shape[1])
            pix_area_208 = (dx * dy) * ((side / input_size) ** 2)

            pos_vox = fv[fv > 0]
            p995 = float(np.percentile(pos_vox, 99.5)) if pos_vox.size > 0 else 1.0
            vol_norm = np.clip(fv / max(p995, 1e-6), 0.0, 1.0).astype(np.float32)

            n_sl, n_pos = 0, 0
            for z in range(fv.shape[2]):
                im_z = np.rot90(vol_norm[:, :, z], k=1)
                if float((im_z > 0).mean()) < 0.05:
                    continue
                mk_z = np.rot90(mv[:, :, z].astype(np.uint8), k=1)
                im_sq = _pad_to_square(im_z, 0.0)
                mk_sq = _pad_to_square(mk_z, 0)
                im_208 = np.clip(
                    np.asarray(Image.fromarray(im_sq, mode="F").resize((input_size, input_size), Image.BILINEAR), dtype=np.float32),
                    0.0, 1.0,
                )
                mk_208 = (
                    np.asarray(Image.fromarray(mk_sq * 255, mode="L").resize((input_size, input_size), Image.NEAREST), dtype=np.uint8) > 127
                ).astype(bool)
                roi_208 = extract_brain_roi_mask(im_208, foreground_thr_01=0.0)
                if not roi_208.any():
                    continue
                imgs.append(im_208)
                masks.append(mk_208)
                rois.append(roi_208)
                rows.append({
                    "patient_id": sub,
                    "slice_id": f"{sub}_z{z:03d}",
                    "pixel_area_mm2_208": pix_area_208,
                })
                n_sl += 1
                if mk_208.any():
                    n_pos += 1
            pat_meta.append({
                "patient_id": sub,
                "orig_flair_shape": list(fi.shape),
                "canonical_msk_shape": list(mi.shape),
                "zooms_mm": [round(dx, 3), round(dy, 3), round(dz, 3)],
                "lesion_vol_mm3": round(float(mv.sum()) * dx * dy * dz, 2),
                "n_slices": n_sl,
                "n_pos_slices": n_pos,
            })
            if idx % 10 == 0 or idx == len(matched):
                print(f"[isles2022] prepared {idx}/{len(matched)} ({sub}): total_slices={len(imgs)}", flush=True)

    sp = {"imgs": np.stack(imgs, axis=0), "masks": masks, "rois": rois, "rows": rows}
    prov = {
        "source": "ISLES 2022 Ischemic Stroke Challenge (Zenodo DOI: 10.5281/zenodo.7153326)",
        "md5_zip": "302ee280373cdd5c190ab763d72a7a50",
        "selection_rule": "Deterministic first 40 sorted subjects (sub-strokecase0001..0040), zero cherry-picking",
        "geometry_note": "Binary mask canonicalized without interpolation; FLAIR resampled to native mask affine (order=1); rot90(k=1) upright + square zero-pad -> 208x208.",
        "n_patients": len(pat_meta),
        "n_slices": len(imgs),
        "n_pos_slices": sum(1 for m in masks if m.any()),
        "n_neg_slices": sum(1 for m in masks if not m.any()),
        "patients": pat_meta,
    }
    return sp, prov


def compute_per_patient(det_s, seg_s, tau_rcps: float, tau_seg: float) -> tuple[dict[str, Any], dict[str, float]]:
    by_pid: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(det_s):
        by_pid[str(s["patient_id"])].append(idx)

    per_pat: dict[str, Any] = {}
    for pid, idxs in sorted(by_pid.items()):
        p_det = [det_s[i] for i in idxs]
        p_seg = [seg_s[i] for i in idxs]
        pix_sc = np.concatenate([s["score"][s["roi"]] for s in p_seg if s["roi"].any()])
        pix_y = np.concatenate([s["mask"][s["roi"]] for s in p_seg if s["roi"].any()])
        has_pos = bool(pix_y.any())
        auprc = float(average_precision(pix_y.astype(int), pix_sc)) if has_pos else float("nan")
        try:
            roi_auroc = float(image_auc(pix_y.astype(int), pix_sc)) if (has_pos and not pix_y.all()) else float("nan")
        except Exception:
            roi_auroc = float("nan")
        inter = sum(int(((s["score"] >= tau_seg) & s["roi"] & s["mask"]).sum()) for s in p_seg)
        p_sum = sum(int(((s["score"] >= tau_seg) & s["roi"]).sum()) for s in p_seg)
        g_sum = sum(int((s["mask"] & s["roi"]).sum()) for s in p_seg)
        blind_dsc = float(2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else float("nan")
        det_m = evaluate_detection_at_threshold(p_det, threshold=float(tau_rcps), min_coverage=0.10, min_iou=0.25)
        n_pos_sl = sum(1 for s in p_det if s["mask"].any())
        pos_alerts = sum(1 for s in p_det if s["mask"].any() and ((s["score"] >= tau_rcps) & s["roi"]).any())
        neg_sl = sum(1 for s in p_det if not s["mask"].any())
        neg_clean = sum(1 for s in p_det if (not s["mask"].any()) and (not ((s["score"] >= tau_rcps) & s["roi"]).any()))
        per_pat[pid] = {
            "n_slices": len(idxs),
            "n_pos_slices": n_pos_sl,
            "n_neg_slices": neg_sl,
            "lesion_px_208": g_sum,
            "pixel_level_auprc": auprc,
            "roi_auroc": roi_auroc,
            "blind_threshold_dsc": blind_dsc,
            "lesion_wise_f1": float(det_m["region_f1_iou25"]),
            "lesion_wise_recall": float(det_m["region_recall_iou25"]),
            "lesion_wise_precision": float(det_m["region_precision_iou25"]),
            "fp_per_slice": float(det_m["fp_per_slice"]),
            "neg_spec": float(neg_clean / neg_sl) if neg_sl > 0 else float("nan"),
            "patient_alert_ge1_rcps": float(1.0 if pos_alerts >= 1 else 0.0) if n_pos_sl > 0 else float("nan"),
            "patient_alert_ge2_rcps": float(1.0 if pos_alerts >= 2 else 0.0) if n_pos_sl > 0 else float("nan"),
        }

    def _mean(k: str) -> float:
        vs = [v[k] for v in per_pat.values() if isinstance(v[k], (int, float)) and math.isfinite(v[k])]
        return float(np.mean(vs)) if vs else float("nan")

    g_det = evaluate_detection_at_threshold(det_s, threshold=float(tau_rcps), min_coverage=0.10, min_iou=0.25)
    all_sc = np.concatenate([s["score"][s["roi"]] for s in seg_s if s["roi"].any()])
    all_y = np.concatenate([s["mask"][s["roi"]] for s in seg_s if s["roi"].any()])
    g_inter = sum(int(((s["score"] >= tau_seg) & s["roi"] & s["mask"]).sum()) for s in seg_s)
    g_psum = sum(int(((s["score"] >= tau_seg) & s["roi"]).sum()) for s in seg_s)
    g_gsum = sum(int((s["mask"] & s["roi"]).sum()) for s in seg_s)
    summary = {
        "n_patients": len(per_pat),
        "n_slices": len(det_s),
        "patient_mean_auprc": _mean("pixel_level_auprc"),
        "patient_mean_roi_auroc": _mean("roi_auroc"),
        "patient_mean_blind_dsc": _mean("blind_threshold_dsc"),
        "patient_mean_lesion_f1": _mean("lesion_wise_f1"),
        "patient_mean_fp_per_slice": _mean("fp_per_slice"),
        "patient_mean_neg_spec": _mean("neg_spec"),
        "patient_recall_ge1": _mean("patient_alert_ge1_rcps"),
        "patient_recall_ge2": _mean("patient_alert_ge2_rcps"),
        "pooled_auprc": float(average_precision(all_y.astype(int), all_sc)),
        "pooled_roi_auroc": float(image_auc(all_y.astype(int), all_sc)),
        "pooled_blind_dsc": float(2.0 * g_inter / (g_psum + g_gsum)) if (g_psum + g_gsum) > 0 else 0.0,
        "pooled_lesion_f1": float(g_det["region_f1_iou25"]),
        "pooled_fp_per_slice": float(g_det["fp_per_slice"]),
    }
    return per_pat, summary


def load_wmh2017_pil(wmh_dir: Path, input_size: tuple[int, int] = (208, 208)) -> dict[str, Any]:
    slice_files = sorted((wmh_dir / "slices").glob("*.npz"))
    if not slice_files:
        raise FileNotFoundError(f"No .npz slices found in {wmh_dir / 'slices'}")
    imgs, masks, rois, rows, areas, orig_shapes = [], [], [], [], [], []
    for fpath in slice_files:
        d = np.load(fpath)
        im = np.asarray(d["image"], dtype=np.float32)
        mk = (np.asarray(d["mask"], dtype=np.uint8) > 0).astype(np.uint8)
        oh, ow = im.shape[:2]
        orig_shapes.append((oh, ow))
        area = float(d["pixel_area_mm2"]) if "pixel_area_mm2" in d else 1.0
        if (oh, ow) != input_size:
            im = np.asarray(Image.fromarray(im, mode="F").resize((input_size[1], input_size[0]), Image.BILINEAR), dtype=np.float32)
            im = np.clip(im, 0.0, 1.0)
            mk = np.asarray(Image.fromarray(mk * 255, mode="L").resize((input_size[1], input_size[0]), Image.NEAREST), dtype=np.uint8)
            mk = (mk > 127).astype(np.uint8)
            area = area * (oh / input_size[0]) * (ow / input_size[1])
        stem = fpath.stem
        pid = "_".join(stem.split("_")[:-1])
        site = "_".join(pid.split("_")[:2])
        imgs.append(im)
        masks.append(mk.astype(bool))
        rois.append(extract_brain_roi_mask(im, foreground_thr_01=0.0))
        rows.append({"patient_id": pid, "slice_id": stem, "site": site, "pixel_area_mm2_resized": area, "orig_h": oh, "orig_w": ow})
        areas.append(area)
    return {"imgs": np.stack(imgs, axis=0), "masks": masks, "rois": rois, "rows": rows, "areas": areas}


def compute_wmh_per_patient(
    det_s: list[dict[str, Any]],
    seg_s: list[dict[str, Any]],
    tau_rcps: float,
    tau_seg: float,
    rows_meta: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    by_pid: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(det_s):
        by_pid[str(s["patient_id"])].append(idx)

    cached_refs = precompute_reference_regions([np.asarray(s["mask"], dtype=bool) for s in det_s])
    per_pat: dict[str, dict[str, Any]] = {}
    for pid, idxs in sorted(by_pid.items()):
        p_det = [det_s[i] for i in idxs]
        p_seg = [seg_s[i] for i in idxs]
        p_ref = [cached_refs[i] for i in idxs]
        pix_sc = np.concatenate([s["score"][s["roi"]] for s in p_seg if s["roi"].any()])
        pix_y = np.concatenate([s["mask"][s["roi"]] for s in p_seg if s["roi"].any()])
        has_pos = bool(pix_y.any())
        auprc = float(average_precision(pix_y.astype(int), pix_sc)) if has_pos else float("nan")
        try:
            roi_auroc = float(image_auc(pix_y.astype(int), pix_sc)) if (has_pos and not pix_y.all()) else float("nan")
        except Exception:
            roi_auroc = float("nan")
        # Blind DSC using tau_seg (same as benchmark eval)
        inter = sum(int(((s["score"] >= tau_seg) & s["roi"] & s["mask"]).sum()) for s in p_seg)
        p_sum = sum(int(((s["score"] >= tau_seg) & s["roi"]).sum()) for s in p_seg)
        g_sum = sum(int((s["mask"] & s["roi"]).sum()) for s in p_seg)
        blind_dsc = float(2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else float("nan")
        # Detection metrics at locked tau_rcps
        det_m = evaluate_detection_at_threshold(p_det, threshold=float(tau_rcps), min_coverage=0.10, min_iou=0.25)
        pos_sl_alerts = sum(
            1 for s in p_det if s["mask"].any() and ((s["score"] >= tau_rcps) & s["roi"]).any()
        )
        neg_sl = sum(1 for s in p_det if not s["mask"].any())
        neg_clean = sum(1 for s in p_det if (not s["mask"].any()) and (not ((s["score"] >= tau_rcps) & s["roi"]).any()))
        n_pos_sl = sum(1 for s in p_det if s["mask"].any())
        per_pat[pid] = {
            "site": rows_meta[idxs[0]]["site"],
            "n_slices": len(idxs),
            "n_pos_slices": n_pos_sl,
            "n_neg_slices": neg_sl,
            "wmh_px_sum_208": g_sum,
            "pixel_level_auprc": auprc,
            "roi_auroc": roi_auroc,
            "blind_threshold_dsc": blind_dsc,
            "lesion_wise_f1": float(det_m["region_f1_iou25"]),
            "lesion_wise_recall": float(det_m["region_recall_iou25"]),
            "lesion_wise_precision": float(det_m["region_precision_iou25"]),
            "lesion_wise_recall_cov10": float(det_m["region_recall_cov10"]),
            "fp_per_slice": float(det_m["fp_per_slice"]),
            "fp_per_slice_iou25": float(det_m["fp_per_slice_iou25"]),
            "neg_spec": float(neg_clean / neg_sl) if neg_sl > 0 else float("nan"),
            "patient_alert_ge1_rcps": float(1.0 if pos_sl_alerts >= 1 else 0.0) if n_pos_sl > 0 else float("nan"),
            "patient_alert_ge2_rcps": float(1.0 if pos_sl_alerts >= 2 else 0.0) if n_pos_sl > 0 else float("nan"),
        }

    # Global pooled summary (matching benchmark evaluation)
    def _mean(k: str) -> float:
        vs = [v[k] for v in per_pat.values() if isinstance(v[k], (int, float)) and math.isfinite(v[k])]
        return float(np.mean(vs)) if vs else float("nan")

    global_det = evaluate_detection_at_threshold(det_s, threshold=float(tau_rcps), min_coverage=0.10, min_iou=0.25)
    all_sc = np.concatenate([s["score"][s["roi"]] for s in seg_s if s["roi"].any()])
    all_y = np.concatenate([s["mask"][s["roi"]] for s in seg_s if s["roi"].any()])
    g_inter = sum(int(((s["score"] >= tau_seg) & s["roi"] & s["mask"]).sum()) for s in seg_s)
    g_psum = sum(int(((s["score"] >= tau_seg) & s["roi"]).sum()) for s in seg_s)
    g_gsum = sum(int((s["mask"] & s["roi"]).sum()) for s in seg_s)
    summary = {
        "n_patients": len(per_pat),
        "n_slices": len(det_s),
        "patient_mean_auprc": _mean("pixel_level_auprc"),
        "patient_mean_roi_auroc": _mean("roi_auroc"),
        "patient_mean_blind_dsc": _mean("blind_threshold_dsc"),
        "patient_mean_lesion_f1": _mean("lesion_wise_f1"),
        "patient_mean_fp_per_slice": _mean("fp_per_slice"),
        "patient_mean_fp_per_slice_iou25": _mean("fp_per_slice_iou25"),
        "patient_mean_neg_spec": _mean("neg_spec"),
        "patient_recall_ge1": _mean("patient_alert_ge1_rcps"),
        "patient_recall_ge2": _mean("patient_alert_ge2_rcps"),
        "pooled_auprc": float(average_precision(all_y.astype(int), all_sc)),
        "pooled_roi_auroc": float(image_auc(all_y.astype(int), all_sc)),
        "pooled_blind_dsc": float(2.0 * g_inter / (g_psum + g_gsum)) if (g_psum + g_gsum) > 0 else 0.0,
        "pooled_lesion_f1": float(global_det["region_f1_iou25"]),
        "pooled_fp_per_slice": float(global_det["fp_per_slice"]),
    }
    return per_pat, summary
