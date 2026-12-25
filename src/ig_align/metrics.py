"""Standardized Metrics Reloaded & MedIAnomaly evaluation suite (CPU-only)."""
from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

EIGHT_CONNECTED = np.ones((3, 3), dtype=np.uint8)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact non-interpolated Average Precision; equal scores share a threshold."""
    labels_b = np.asarray(labels, dtype=bool).ravel()
    scores_f = np.asarray(scores).ravel()
    if labels_b.shape != scores_f.shape or not np.isfinite(scores_f).all():
        raise ValueError("AP needs equal-length finite scores and labels.")
    positives = int(labels_b.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores_f, kind="stable")
    y = labels_b[order]
    ordered = scores_f[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered)), len(ordered) - 1]
    tp = np.cumsum(y, dtype=np.int64)[ends]
    precision = tp / (ends + 1)
    increments = np.diff(np.r_[0, tp])
    return float(np.sum(precision * increments) / positives)


def image_auc(labels: list[bool], scores: list[float]) -> float | None:
    """Rank-based AUROC."""
    y = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(np.asarray(scores))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def precompute_reference_regions(masks: list[np.ndarray]) -> list[dict[str, Any]]:
    """Precompute 8-connected GT components and areas once per split."""
    cached = []
    for mask in masks:
        gt, n_gt = ndimage.label(mask.astype(bool), EIGHT_CONNECTED)
        areas = np.bincount(gt.ravel(), minlength=n_gt + 1)[1:] if n_gt else np.array([], dtype=np.int64)
        cached.append({"gt": gt, "n_gt": int(n_gt), "areas": areas})
    return cached


def match_cached_regions(cached_ref: dict[str, Any], prediction: np.ndarray, min_coverage: float) -> dict[str, Any]:
    """One-to-one matching against precomputed GT components with size-stratum counts."""
    n_gt = cached_ref["n_gt"]
    areas = cached_ref["areas"]
    gt = cached_ref["gt"]

    pred, n_pred = ndimage.label(prediction, EIGHT_CONNECTED)
    matched_gt = np.array([], dtype=int)
    if n_gt and n_pred:
        pairs = np.bincount(pred.ravel() * (n_gt + 1) + gt.ravel(), minlength=(n_pred + 1) * (n_gt + 1))
        intersection = pairs.reshape(n_pred + 1, n_gt + 1)[1:, 1:]
        edges = (intersection > 0) & (intersection / areas[None, :] >= min_coverage)
        pi, gi = linear_sum_assignment(-edges.astype(np.int8))
        matched_gt = gi[edges[pi, gi]]

    tiny_mask = areas <= 4
    small_5_16_mask = (areas > 4) & (areas <= 16)
    large_gt_16_mask = areas > 16

    return {
        "regions": n_gt,
        "detected_regions": int(len(matched_gt)),
        "tiny_1_to_4_regions": int(tiny_mask.sum()),
        "detected_tiny_1_to_4": int(tiny_mask[matched_gt].sum()) if len(matched_gt) else 0,
        "small_5_to_16_regions": int(small_5_16_mask.sum()),
        "detected_small_5_to_16": int(small_5_16_mask[matched_gt].sum()) if len(matched_gt) else 0,
        "medium_large_gt_16_regions": int(large_gt_16_mask.sum()),
        "detected_medium_large_gt_16": int(large_gt_16_mask[matched_gt].sum()) if len(matched_gt) else 0,
        "false_positive_regions": int(n_pred - len(matched_gt)),
    }


def evaluate_threshold_cached(
    samples: list[dict[str, Any]],
    cached_refs: list[dict[str, Any]],
    threshold: float,
    min_coverage: float,
) -> dict[str, Any]:
    """Evaluate all slices at a single threshold using cached GT components."""
    totals: dict[str, int] = defaultdict(int)
    tp = fp = fn = 0
    for sample, cref in zip(samples, cached_refs):
        gt_bool = sample["mask"]
        if float(np.max(sample["score"])) < threshold:
            totals["regions"] += cref["n_gt"]
            areas = cref["areas"]
            if len(areas):
                totals["tiny_1_to_4_regions"] += int((areas <= 4).sum())
                totals["small_5_to_16_regions"] += int(((areas > 4) & (areas <= 16)).sum())
                totals["medium_large_gt_16_regions"] += int((areas > 16).sum())
                fn += int(areas.sum())
            continue
        pred = (sample["score"] >= threshold) & sample["roi"]
        stats = match_cached_regions(cref, pred, min_coverage)
        for k, v in stats.items():
            totals[k] += v
        tp += int(np.count_nonzero(pred & gt_bool))
        fp += int(np.count_nonzero(pred & ~gt_bool))
        fn += int(np.count_nonzero(~pred & gt_bool))

    n_slices = len(samples)
    return {
        "threshold": float(threshold),
        "slices": n_slices,
        "regions": totals["regions"],
        "detected_regions": totals["detected_regions"],
        "region_recall": totals["detected_regions"] / totals["regions"] if totals["regions"] else None,
        "tiny_1_to_4_regions": totals["tiny_1_to_4_regions"],
        "detected_tiny_1_to_4": totals["detected_tiny_1_to_4"],
        "tiny_1_to_4_recall": (totals["detected_tiny_1_to_4"] / totals["tiny_1_to_4_regions"] if totals["tiny_1_to_4_regions"] else None),
        "small_5_to_16_regions": totals["small_5_to_16_regions"],
        "detected_small_5_to_16": totals["detected_small_5_to_16"],
        "small_5_to_16_recall": (totals["detected_small_5_to_16"] / totals["small_5_to_16_regions"] if totals["small_5_to_16_regions"] else None),
        "medium_large_gt_16_regions": totals["medium_large_gt_16_regions"],
        "detected_medium_large_gt_16": totals["detected_medium_large_gt_16"],
        "medium_large_gt_16_recall": (totals["detected_medium_large_gt_16"] / totals["medium_large_gt_16_regions"] if totals["medium_large_gt_16_regions"] else None),
        "false_positive_regions": totals["false_positive_regions"],
        "fp_regions_per_slice": totals["false_positive_regions"] / max(n_slices, 1),
        "micro_dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
    }


def _interpolate_froc(sweep: list[dict[str, Any]], fp_budget: float) -> dict[str, Any]:
    ordered = sorted(sweep, key=lambda r: (r["fp_regions_per_slice"], -r["threshold"]))
    fps = [r["fp_regions_per_slice"] for r in ordered]
    keys = ("region_recall", "tiny_1_to_4_recall", "small_5_to_16_recall", "medium_large_gt_16_recall", "micro_dice")

    def _interp(key: str) -> float | None:
        pts = [(r["fp_regions_per_slice"], r[key]) for r in ordered if r[key] is not None]
        if not pts:
            return None
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        return float(np.interp(fp_budget, xs, ys, left=ys[0], right=ys[-1]))

    out = {"fp_budget": float(fp_budget), "min_observed_fp": fps[0], "max_observed_fp": fps[-1]}
    for k in keys:
        out[k] = _interp(k)
    return out


def evaluate_multi_budget_froc(
    samples: list[dict[str, Any]],
    cached_refs: list[dict[str, Any]],
    fp_budgets: list[float],
    min_coverage: float,
    quantiles: list[float],
) -> dict[str, Any]:
    """Compute pixel AP, image AUROC, and operating points across multiple FP/slice budgets."""
    roi_pixels = np.concatenate([np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in samples])
    labels = np.concatenate([np.asarray(s["mask"], dtype=bool)[np.asarray(s["roi"], dtype=bool)] for s in samples])
    ap = average_precision(labels, roi_pixels)
    auc = image_auc(
        [bool(np.asarray(s["mask"], dtype=bool).any()) for s in samples],
        [float(np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)].max()) for s in samples],
    )
    thrs = sorted(set(np.quantile(roi_pixels, quantiles).tolist() + [float(np.nextafter(np.float32(roi_pixels.max()), np.float32(np.inf)))]), reverse=True)
    sweep = [evaluate_threshold_cached(samples, cached_refs, t, min_coverage) for t in thrs]
    operating_by_budget: dict[str, dict[str, Any]] = {}
    for b in fp_budgets:
        feasible = [r for r in sweep if r["fp_regions_per_slice"] <= b]
        operating_by_budget[f"fp_{b}"] = max(
            feasible or sweep,
            key=lambda r: (r["tiny_1_to_4_recall"] or 0.0, r["region_recall"] or 0.0, -r["fp_regions_per_slice"], r["threshold"]),
        )
    return {
        "pixel_average_precision": ap,
        "image_auroc": auc,
        "operating_by_budget": operating_by_budget,
        "threshold_sweep": sweep,
        "interpolated_by_budget": {f"fp_{b}": _interpolate_froc(sweep, b) for b in fp_budgets},
    }


def paired_patient_bootstrap_ci(
    samples_baseline: list[dict[str, Any]],
    samples_candidate: list[dict[str, Any]],
    threshold_baseline: float,
    threshold_candidate: float,
    cached_refs: list[dict[str, Any]],
    min_coverage: float = 0.1,
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired patient-level bootstrap 95% CI for region-recall differences."""
    patient_indices: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(samples_baseline):
        patient_indices[s["patient_id"]].append(idx)

    per_slice_base = [match_cached_regions(cref, (sb["score"] >= threshold_baseline) & sb["roi"], min_coverage) for sb, cref in zip(samples_baseline, cached_refs)]
    per_slice_cand = [match_cached_regions(cref, (sc["score"] >= threshold_candidate) & sc["roi"], min_coverage) for sc, cref in zip(samples_candidate, cached_refs)]

    patients = sorted(patient_indices)
    keys = ("regions", "detected_regions", "tiny_1_to_4_regions", "detected_tiny_1_to_4", "small_5_to_16_regions", "detected_small_5_to_16", "medium_large_gt_16_regions", "detected_medium_large_gt_16")
    p_base = {pid: {k: sum(per_slice_base[i][k] for i in patient_indices[pid]) for k in keys} for pid in patients}
    p_cand = {pid: {k: sum(per_slice_cand[i][k] for i in patient_indices[pid]) for k in keys} for pid in patients}

    rng = np.random.default_rng(seed)
    diffs: dict[str, list[float]] = defaultdict(list)
    metrics_spec = [
        ("region_recall_diff", "detected_regions", "regions"),
        ("tiny_1_to_4_recall_diff", "detected_tiny_1_to_4", "tiny_1_to_4_regions"),
        ("small_5_to_16_recall_diff", "detected_small_5_to_16", "small_5_to_16_regions"),
        ("medium_large_gt_16_recall_diff", "detected_medium_large_gt_16", "medium_large_gt_16_regions"),
    ]
    n_pat = len(patients)
    for _ in range(n_bootstrap):
        drawn = rng.choice(n_pat, size=n_pat, replace=True)
        for mname, num_k, den_k in metrics_spec:
            b_den = sum(p_base[patients[j]][den_k] for j in drawn)
            c_den = sum(p_cand[patients[j]][den_k] for j in drawn)
            if b_den > 0 and c_den > 0:
                b_num = sum(p_base[patients[j]][num_k] for j in drawn)
                c_num = sum(p_cand[patients[j]][num_k] for j in drawn)
                diffs[mname].append((c_num / c_den) - (b_num / b_den))

    summary: dict[str, Any] = {"n_patients": n_pat, "n_bootstrap": n_bootstrap}
    for mname, _, _ in metrics_spec:
        arr = np.asarray(diffs[mname], dtype=np.float64)
        summary[mname] = (
            None
            if len(arr) == 0
            else {
                "mean_diff": float(np.mean(arr)),
                "ci95_low": float(np.percentile(arr, 2.5)),
                "ci95_high": float(np.percentile(arr, 97.5)),
                "prob_gt_zero": float(np.mean(arr > 0.0)),
            }
        )
    return summary


def compute_aupro(samples: list[dict[str, Any]], max_fpr: float = 0.05, n_thresholds: int = 80) -> float:
    """Normalized Area Under Per-Region Overlap (AUPRO) up to pixel FPR <= max_fpr."""
    neg_scores, pos_scores, comp_sorted = [], [], []
    for s in samples:
        score = np.asarray(s["score"], dtype=np.float32)
        mask = np.asarray(s["mask"], dtype=bool)
        roi = np.asarray(s["roi"], dtype=bool)
        neg_roi = roi & ~mask
        if neg_roi.any():
            neg_scores.append(score[neg_roi])
        if mask.any():
            pos_scores.append(score[mask])
            lbl, n_gt = ndimage.label(mask, EIGHT_CONNECTED)
            for idx in range(1, n_gt + 1):
                comp_sorted.append(np.sort(score[lbl == idx]))

    if not neg_scores or not comp_sorted:
        return 0.0
    all_neg = np.concatenate(neg_scores)
    del neg_scores
    all_neg.sort()
    n_neg = len(all_neg)
    neg_tail_start = max(0.0, 1.0 - max_fpr * 1.5)
    # Strided quantile candidate grid keeps threshold sweep light on 50M+ pixel splits
    neg_q_view = all_neg[:: max(1, n_neg // 2_000_000)]
    thrs = np.unique(np.quantile(neg_q_view, np.linspace(neg_tail_start, 1.0, n_thresholds)))
    nz_start = int(np.searchsorted(all_neg, 0.0, side="right"))
    if nz_start < n_neg and len(thrs) < n_thresholds // 2:
        nz_view = all_neg[nz_start : n_neg : max(1, (n_neg - nz_start) // 1_000_000)]
        thrs = np.unique(np.concatenate([thrs, np.quantile(nz_view, np.linspace(0.0, 1.0, n_thresholds // 2))]))
    if pos_scores:
        pos_cat = np.concatenate(pos_scores)
        del pos_scores
        thrs = np.unique(np.concatenate([thrs, np.quantile(pos_cat, np.linspace(0.1, 0.99, 20))]))
        del pos_cat
    thrs = thrs[::-1]

    fprs, pros = [0.0], [0.0]
    total_regions = float(max(len(comp_sorted), 1))
    for t in thrs:
        fpr = float(n_neg - int(np.searchsorted(all_neg, t, side="left"))) / float(n_neg)
        overlaps = sum(float(len(cs) - int(np.searchsorted(cs, t, side="left"))) / float(len(cs)) for cs in comp_sorted)
        fprs.append(fpr)
        pros.append(overlaps / total_regions)
        if fpr >= max_fpr:
            break

    fpr_arr = np.asarray(fprs, dtype=np.float64)
    pro_arr = np.asarray(pros, dtype=np.float64)
    order = np.argsort(fpr_arr)
    fpr_arr, pro_arr = fpr_arr[order], pro_arr[order]
    if fpr_arr[-1] < max_fpr:
        fpr_arr = np.append(fpr_arr, max_fpr)
        pro_arr = np.append(pro_arr, pro_arr[-1])
    else:
        mask_le = fpr_arr <= max_fpr
        pro_at_max = float(np.interp(max_fpr, fpr_arr, pro_arr))
        fpr_arr = np.append(fpr_arr[mask_le], max_fpr)
        pro_arr = np.append(pro_arr[mask_le], pro_at_max)
    return float(np.clip(np.trapezoid(pro_arr, fpr_arr) / float(max_fpr), 0.0, 1.0))


def compute_optimal_best_dice(samples: list[dict[str, Any]], n_quantiles: int = 120) -> tuple[float, float]:
    """MedIAnomaly Optimal Dataset Micro-Dice (ceil Dice) and its oracle threshold."""
    pixels = np.concatenate([np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in samples])
    labels = np.concatenate([np.asarray(s["mask"], dtype=bool)[np.asarray(s["roi"], dtype=bool)] for s in samples])
    n_pos = int(labels.sum())
    if n_pos == 0 or len(pixels) == 0:
        return 0.0, float("inf")
    qs = np.concatenate([np.linspace(0.50, 0.95, n_quantiles // 2), np.linspace(0.95, 0.9995, n_quantiles // 2)])
    pos_sorted = np.sort(pixels[labels])
    del labels
    pixels.sort()
    all_sorted = pixels
    thrs = np.unique(np.quantile(all_sorted[:: max(1, len(all_sorted) // 2_000_000)], qs))
    n_all = len(all_sorted)
    best_dice, best_thr = 0.0, float(thrs[-1])
    for t in thrs:
        tp = n_pos - int(np.searchsorted(pos_sorted, t, side="left"))
        pred_cnt = n_all - int(np.searchsorted(all_sorted, t, side="left"))
        denom = pred_cnt + n_pos
        d = (2.0 * tp / denom) if denom > 0 else 0.0
        if d > best_dice:
            best_dice, best_thr = d, float(t)
    return float(best_dice), float(best_thr)


def evaluate_detection_at_threshold(
    samples: list[dict[str, Any]],
    threshold: float,
    min_coverage: float = 0.10,
    min_iou: float = 0.25,
) -> dict[str, Any]:
    """Metrics Reloaded 1-to-1 Detection & Patient-Level metrics at a fixed threshold."""
    total_gt = total_pred = tp_cov10 = tp_iou25 = 0
    fp_1to1 = fp_1to1_iou25 = fp_neg_slice = fp_off_target_pos = 0
    small_5_16_gt = small_5_16_tp = small_5_16_tp_iou25 = gt16_gt = gt16_tp = gt16_tp_iou25 = 0
    n_neg_slices = n_neg_slices_clean = 0
    tp_ious: list[float] = []
    by_patient: dict[str, dict[str, int]] = {}

    for s in samples:
        pid = str(s["patient_id"])
        pst = by_patient.setdefault(pid, {"has_gt": 0, "tp_slices": 0, "fp_1to1": 0})
        gt_mask = np.asarray(s["mask"], dtype=bool)
        roi = np.asarray(s["roi"], dtype=bool)
        pred_mask = (np.asarray(s["score"], dtype=np.float32) >= float(threshold)) & roi

        gt_lbl, n_gt = ndimage.label(gt_mask, EIGHT_CONNECTED)
        pred_lbl, n_pred = ndimage.label(pred_mask, EIGHT_CONNECTED)
        total_gt += int(n_gt)
        total_pred += int(n_pred)

        if n_gt == 0:
            n_neg_slices += 1
            if n_pred == 0:
                n_neg_slices_clean += 1
            else:
                fp_1to1 += int(n_pred)
                fp_1to1_iou25 += int(n_pred)
                fp_neg_slice += int(n_pred)
                pst["fp_1to1"] += int(n_pred)
            continue

        pst["has_gt"] = 1
        gt_areas = np.bincount(gt_lbl.ravel(), minlength=n_gt + 1)[1:]
        small_5_16_gt += int(((gt_areas > 4) & (gt_areas <= 16)).sum())
        gt16_gt += int((gt_areas > 16).sum())
        if n_pred == 0:
            continue

        pred_areas = np.bincount(pred_lbl.ravel(), minlength=n_pred + 1)[1:]
        pairs = np.bincount(pred_lbl.ravel() * (n_gt + 1) + gt_lbl.ravel(), minlength=(n_pred + 1) * (n_gt + 1))
        inter = pairs.reshape(n_pred + 1, n_gt + 1)[1:, 1:]
        union = pred_areas[:, None] + gt_areas[None, :] - inter
        cov_mat = inter / np.maximum(gt_areas[None, :], 1)
        iou_mat = inter / np.maximum(union, 1)

        edges_c = (inter > 0) & (cov_mat >= min_coverage)
        pi, gi = linear_sum_assignment(-edges_c.astype(np.int8))
        matched_c = [(int(p), int(g)) for p, g in zip(pi, gi) if edges_c[p, g]]
        matched_p_set = {p for p, _ in matched_c}
        tp_cov10 += len(matched_c)
        n_fp_slice = n_pred - len(matched_c)
        fp_1to1 += n_fp_slice
        pst["fp_1to1"] += n_fp_slice
        if matched_c:
            pst["tp_slices"] += 1
        for p, g in matched_c:
            tp_ious.append(float(iou_mat[p, g]))
            a = int(gt_areas[g])
            if 4 < a <= 16:
                small_5_16_tp += 1
            elif a > 16:
                gt16_tp += 1
        for p in range(n_pred):
            if p not in matched_p_set and inter[p].sum() == 0:
                fp_off_target_pos += 1

        edges_i = (inter > 0) & (iou_mat >= min_iou)
        pi2, gi2 = linear_sum_assignment(-edges_i.astype(np.int8))
        matched_i = [(int(p), int(g)) for p, g in zip(pi2, gi2) if edges_i[p, g]]
        tp_iou25 += len(matched_i)
        fp_1to1_iou25 += n_pred - len(matched_i)
        for _, g in matched_i:
            a = int(gt_areas[g])
            if 4 < a <= 16:
                small_5_16_tp_iou25 += 1
            elif a > 16:
                gt16_tp_iou25 += 1

    n_slices = max(len(samples), 1)
    prec_c = float(tp_cov10 / total_pred) if total_pred > 0 else 0.0
    rec_c = float(tp_cov10 / total_gt) if total_gt > 0 else 0.0
    f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
    prec_i = float(tp_iou25 / total_pred) if total_pred > 0 else 0.0
    rec_i = float(tp_iou25 / total_gt) if total_gt > 0 else 0.0
    f1_i = (2.0 * prec_i * rec_i / (prec_i + rec_i)) if (prec_i + rec_i) > 0 else 0.0
    pos_pats = [st for st in by_patient.values() if st["has_gt"] == 1]

    fp_per_slice_cov10 = float(fp_1to1) / float(n_slices)
    fp_per_slice_iou25 = float(fp_1to1_iou25) / float(n_slices)
    small_5_16_recall_cov10 = float(small_5_16_tp) / float(max(small_5_16_gt, 1))
    small_5_16_recall_iou25 = float(small_5_16_tp_iou25) / float(max(small_5_16_gt, 1))
    gt16_recall_cov10 = float(gt16_tp) / float(max(gt16_gt, 1))
    gt16_recall_iou25 = float(gt16_tp_iou25) / float(max(gt16_gt, 1))

    return {
        "threshold": float(threshold),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "tp_cov10": tp_cov10,
        "tp_iou25": tp_iou25,
        "fp_1to1": fp_1to1,
        "fp_1to1_cov10": fp_1to1,
        "fp_1to1_iou25": fp_1to1_iou25,
        "fp_per_slice": fp_per_slice_cov10,
        "fp_per_slice_cov10": fp_per_slice_cov10,
        "fp_per_slice_iou25": fp_per_slice_iou25,
        "off_target_fp_per_slice": float(fp_off_target_pos) / float(n_slices),
        "neg_slice_fp_per_slice": float(fp_neg_slice) / float(n_slices),
        "neg_slice_specificity": float(n_neg_slices_clean) / float(max(n_neg_slices, 1)),
        "region_precision_cov10": prec_c,
        "region_recall_cov10": rec_c,
        "region_f1_cov10": f1_c,
        "region_precision_iou25": prec_i,
        "region_recall_iou25": rec_i,
        "region_f1_iou25": f1_i,
        "small_5_16_recall": small_5_16_recall_cov10,
        "small_5_16_recall_cov10": small_5_16_recall_cov10,
        "small_5_16_recall_iou25": small_5_16_recall_iou25,
        "gt16_recall": gt16_recall_cov10,
        "gt16_recall_cov10": gt16_recall_cov10,
        "gt16_recall_iou25": gt16_recall_iou25,
        "median_tp_iou": float(np.median(tp_ious)) if tp_ious else 0.0,
        "patient_alert_ge1": float(sum(1 for st in pos_pats if st["tp_slices"] >= 1)) / float(max(len(pos_pats), 1)),
        "patient_alert_ge2": float(sum(1 for st in pos_pats if st["tp_slices"] >= 2)) / float(max(len(pos_pats), 1)),
        "mean_fp_1to1_per_patient": float(sum(st["fp_1to1"] for st in by_patient.values())) / float(max(len(by_patient), 1)),
    }


def _micro_dice_from_sorted(pos_sorted: np.ndarray, all_sorted: np.ndarray, threshold: float) -> float:
    n_pos = len(pos_sorted)
    n_all = len(all_sorted)
    if n_pos == 0 or n_all == 0:
        return 0.0
    tp = n_pos - int(np.searchsorted(pos_sorted, threshold, side="left"))
    pred_cnt = n_all - int(np.searchsorted(all_sorted, threshold, side="left"))
    denom = pred_cnt + n_pos
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def select_validation_thresholds_dual_head(
    val_det_samples: list[dict[str, Any]],
    val_seg_samples: list[dict[str, Any]],
    min_coverage: float = 0.10,
    min_iou: float = 0.25,
    max_fp_per_slice: float = 0.25,
    target_mode: str = "region_f1_iou25",
    constrain_seg_to_fp_cap: bool = False,
) -> dict[str, Any]:
    """Select zero-leakage validation thresholds for Detection & Segmentation Heads."""
    val_best_dice, thr_seg = compute_optimal_best_dice(val_seg_samples, n_quantiles=120)
    det_pixels = np.concatenate([np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in val_det_samples])
    qs = np.unique(
        np.concatenate(
            [
                np.linspace(0.85, 0.98, 25),
                np.linspace(0.98, 0.9995, 35),
                np.array([0.9997, 0.99985, 0.99993, 0.99997, 0.99999, 1.0]),
            ]
        )
    )
    cand_thrs = np.unique(np.quantile(det_pixels, qs))

    best_score, best_thr_det, best_fp = -1.0, float(cand_thrs[-1]), float("inf")
    for t in cand_thrs:
        st = evaluate_detection_at_threshold(val_det_samples, float(t), min_coverage=min_coverage, min_iou=min_iou)
        if st["fp_per_slice_cov10"] > max_fp_per_slice:
            continue
        mval = st["region_f1_iou25"] if target_mode == "region_f1_iou25" else st["region_f1_cov10"]
        if mval > best_score or (mval == best_score and st["fp_per_slice_cov10"] < best_fp):
            best_score, best_thr_det, best_fp = mval, float(t), float(st["fp_per_slice_cov10"])

    det_fallback = bool(best_score < 0.0)
    if det_fallback:
        st_fb = evaluate_detection_at_threshold(val_det_samples, best_thr_det, min_coverage=min_coverage, min_iou=min_iou)
        det_val_fp = float(st_fb["fp_per_slice_cov10"])
        warnings.warn(
            f"select_validation_thresholds_dual_head: no candidate threshold satisfied "
            f"fp_per_slice <= {max_fp_per_slice:.4f}; falling back to cand_thrs[-1]={best_thr_det:.6f} "
            f"(observed val fp_per_slice={det_val_fp:.4f}).",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        det_val_fp = float(best_fp)

    seg_val_fp: float | None = None
    if constrain_seg_to_fp_cap:
        st_seg_unc = evaluate_detection_at_threshold(val_seg_samples, float(thr_seg), min_coverage=min_coverage, min_iou=min_iou)
        if st_seg_unc["fp_per_slice_cov10"] <= max_fp_per_slice:
            seg_val_fp = float(st_seg_unc["fp_per_slice_cov10"])
        else:
            seg_pixels = np.concatenate([np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in val_seg_samples])
            seg_labels = np.concatenate([np.asarray(s["mask"], dtype=bool)[np.asarray(s["roi"], dtype=bool)] for s in val_seg_samples])
            pos_sorted = np.sort(seg_pixels[seg_labels])
            all_sorted = np.sort(seg_pixels)
            seg_qs = np.unique(
                np.concatenate(
                    [
                        np.linspace(0.50, 0.95, 25),
                        np.linspace(0.95, 0.9995, 35),
                        np.array([0.9997, 0.99985, 0.99993, 0.99997, 0.99999, 1.0]),
                    ]
                )
            )
            seg_cands = np.unique(np.quantile(all_sorted[:: max(1, len(all_sorted) // 2_000_000)], seg_qs))
            seg_cands = seg_cands[seg_cands >= float(thr_seg)]
            if len(seg_cands) == 0:
                seg_cands = np.array([float(all_sorted[-1])], dtype=np.float64)
            best_seg_dice, best_seg_thr, best_seg_fp = -1.0, float(seg_cands[-1]), float("inf")
            for t in seg_cands:
                st_s = evaluate_detection_at_threshold(val_seg_samples, float(t), min_coverage=min_coverage, min_iou=min_iou)
                if st_s["fp_per_slice_cov10"] > max_fp_per_slice:
                    continue
                d_val = _micro_dice_from_sorted(pos_sorted, all_sorted, float(t))
                if d_val > best_seg_dice or (d_val == best_seg_dice and st_s["fp_per_slice_cov10"] < best_seg_fp):
                    best_seg_dice, best_seg_thr, best_seg_fp = d_val, float(t), float(st_s["fp_per_slice_cov10"])
            if best_seg_dice < 0.0:
                st_sfb = evaluate_detection_at_threshold(val_seg_samples, best_seg_thr, min_coverage=min_coverage, min_iou=min_iou)
                seg_val_fp = float(st_sfb["fp_per_slice_cov10"])
                val_best_dice = _micro_dice_from_sorted(pos_sorted, all_sorted, best_seg_thr)
                thr_seg = best_seg_thr
                warnings.warn(
                    f"select_validation_thresholds_dual_head: no segmentation threshold satisfied "
                    f"fp_per_slice <= {max_fp_per_slice:.4f}; falling back to thr_seg={thr_seg:.6f} "
                    f"(observed val fp_per_slice={seg_val_fp:.4f}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                val_best_dice = float(best_seg_dice)
                thr_seg = float(best_seg_thr)
                seg_val_fp = float(best_seg_fp)

    return {
        "thr_det": float(best_thr_det),
        "thr_seg": float(thr_seg),
        "val_best_dice": float(val_best_dice),
        "val_best_det_f1": float(max(best_score, 0.0)),
        "fallback_triggered": det_fallback,
        "det_threshold_fallback": det_fallback,
        "det_val_fp_per_slice": float(det_val_fp),
        "constrain_seg_to_fp_cap": bool(constrain_seg_to_fp_cap),
        "seg_val_fp_per_slice": seg_val_fp,
    }


def evaluate_v5_complete(
    det_samples: list[dict[str, Any]],
    seg_samples: list[dict[str, Any]],
    thr_det: float,
    thr_seg: float,
    min_coverage: float = 0.10,
    min_iou: float = 0.25,
) -> dict[str, Any]:
    """Full dual-head Metrics Reloaded evaluation at locked thresholds."""
    det_metrics = evaluate_detection_at_threshold(det_samples, thr_det, min_coverage=min_coverage, min_iou=min_iou)
    seg_pixels = np.concatenate([np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in seg_samples])
    seg_labels = np.concatenate([np.asarray(s["mask"], dtype=bool)[np.asarray(s["roi"], dtype=bool)] for s in seg_samples])
    ap_pix = average_precision(seg_labels, seg_pixels)
    auc_img = image_auc(
        [bool(np.asarray(s["mask"], dtype=bool).any()) for s in seg_samples],
        [float(np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)].max()) for s in seg_samples],
    )
    pred_seg = seg_pixels >= float(thr_seg)
    px_tp = int(np.count_nonzero(pred_seg & seg_labels))
    px_fp = int(np.count_nonzero(pred_seg & ~seg_labels))
    px_fn = int(np.count_nonzero(~pred_seg & seg_labels))
    micro_dice = float(2 * px_tp / (2 * px_tp + px_fp + px_fn)) if (2 * px_tp + px_fp + px_fn) > 0 else 0.0
    px_prec = float(px_tp / (px_tp + px_fp)) if (px_tp + px_fp) > 0 else 0.0
    px_rec = float(px_tp / (px_tp + px_fn)) if (px_tp + px_fn) > 0 else 0.0
    best_dice, best_dice_thr = compute_optimal_best_dice(seg_samples, n_quantiles=120)
    aupro_005 = compute_aupro(seg_samples, max_fpr=0.05, n_thresholds=80)
    return {
        "pixel_ap": float(ap_pix) if ap_pix is not None else 0.0,
        "image_auroc": float(auc_img) if auc_img is not None else 0.0,
        "val_locked_micro_dice": micro_dice,
        "val_locked_pixel_precision": px_prec,
        "val_locked_pixel_recall": px_rec,
        "optimal_best_dice": best_dice,
        "optimal_best_dice_threshold": best_dice_thr,
        "aupro_005": aupro_005,
        "detection": det_metrics,
    }


def evaluate_threshold_free_2776(full_samples: list[dict[str, Any]]) -> dict[str, float]:
    """Threshold-free MedIAnomaly 2,776 evaluation (AP, Pixel AUROC, AUPRO@0.05, ceil Dice)."""
    y_all = np.concatenate([np.asarray(s["mask"], dtype=np.uint8)[s["roi"]].ravel() for s in full_samples])
    s_all = np.concatenate([np.asarray(s["score"], dtype=np.float32)[s["roi"]].ravel() for s in full_samples])
    pix_ap: float | None = None
    pix_auc: float | None = None
    try:
        import torch

        if torch.cuda.is_available() and len(s_all) > 100_000:
            st = torch.from_numpy(s_all).cuda()
            yt = torch.from_numpy(y_all.astype(np.float32)).cuda()
            order = torch.argsort(st, descending=True, stable=True)
            ys = yt[order]
            ss = st[order]
            tp_cum = torch.cumsum(ys, dim=0)
            n_pos = float(ys.sum().item())
            n_neg = float(len(ys) - n_pos)
            if n_pos > 0 and n_neg > 0:
                distinct = torch.ones_like(ss, dtype=torch.bool)
                distinct[:-1] = ss[:-1] != ss[1:]
                idx = torch.nonzero(distinct, as_tuple=False).squeeze(1)
                tps = tp_cum[idx].double()
                fps = (idx.double() + 1.0) - tps
                tps0 = torch.cat([torch.zeros(1, device=tps.device, dtype=torch.float64), tps])
                fps0 = torch.cat([torch.zeros(1, device=fps.device, dtype=torch.float64), fps])
                rec = tps0 / n_pos
                prec = torch.cat([torch.ones(1, device=tps.device, dtype=torch.float64), tps / (tps + fps)])
                pix_ap = float(torch.sum((rec[1:] - rec[:-1]) * prec[1:]).item())
                fpr = fps0 / n_neg
                pix_auc = float(torch.trapezoid(rec, fpr).item())
            else:
                pix_ap = pix_auc = 0.0
            del st, yt, order, ys, ss, tp_cum
            torch.cuda.empty_cache()
    except Exception:
        pix_ap = pix_auc = None

    if pix_ap is None or pix_auc is None:
        pix_ap = float(average_precision(y_all, s_all) or 0.0)
        pix_auc = float(image_auc(y_all.astype(bool).tolist(), s_all.tolist()) or 0.0)
    del y_all, s_all

    best_dice, best_thr = compute_optimal_best_dice(full_samples)
    aupro = compute_aupro(full_samples, max_fpr=0.05)
    return {
        "n_slices": len(full_samples),
        "pixel_ap": float(pix_ap),
        "pixel_auroc": float(pix_auc),
        "aupro_0_05": float(aupro),
        "optimal_best_dice": float(best_dice),
        "optimal_dice_threshold": float(best_thr),
    }


def compute_pareto_froc_curve(
    det_samples: list[dict[str, Any]],
    n_points: int = 30,
) -> list[dict[str, float]]:
    """Sweep thresholds across [0.85, 0.9995] quantiles to trace Region F1 vs Neg-Slice Specificity & FP/slice."""
    pixels = np.concatenate([np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in det_samples])
    thrs = np.unique(np.quantile(pixels, np.linspace(0.85, 0.9995, n_points)))
    curve = []
    for t in thrs[::-1]:
        st = evaluate_detection_at_threshold(det_samples, float(t))
        curve.append({
            "threshold": float(t),
            "fp_per_slice": st["fp_per_slice"],
            "neg_slice_specificity": st["neg_slice_specificity"],
            "region_precision_iou25": st["region_precision_iou25"],
            "region_recall_iou25": st["region_recall_iou25"],
            "region_f1_iou25": st["region_f1_iou25"],
            "region_f1_cov10": st["region_f1_cov10"],
            "small_5_16_recall": st["small_5_16_recall"],
        })
    return curve


def compute_patient_level_alert_metrics(
    samples: list[dict[str, Any]], threshold: float, min_coverage: float = 0.1
) -> dict[str, Any]:
    """Patient-level summary using 1-to-1 detection semantics."""
    st = evaluate_detection_at_threshold(samples, threshold, min_coverage=min_coverage, min_iou=0.25)
    pos_pats = {str(s["patient_id"]) for s in samples if np.asarray(s["mask"], dtype=bool).any()}
    all_pats = {str(s["patient_id"]) for s in samples}
    return {
        "n_patients": len(all_pats),
        "n_positive_patients": len(pos_pats),
        "patient_tp_alert_recall_ge1": st["patient_alert_ge1"],
        "patient_tp_alert_recall_ge2": st["patient_alert_ge2"],
        "mean_fp_regions_per_patient": st["mean_fp_1to1_per_patient"],
    }


def compute_reg_f1_at_iso_fp(
    det_samples: list[dict[str, Any]],
    *,
    target_fp: float = 0.25,
    f1_key: str = "region_f1_iou25",
    n_points: int = 35,
) -> dict[str, float]:
    """Interpolate Region F1 at an exact Iso-FP/slice operating budget (default ``0.25``) from the FROC curve."""
    pixels = np.concatenate(
        [np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)] for s in det_samples]
    )
    if pixels.size == 0:
        return {"target_fp": float(target_fp), "reg_f1_at_iso_fp": 0.0, "observed_fp_min": 0.0, "observed_fp_max": 0.0}

    qs = np.unique(
        np.concatenate(
            [
                np.linspace(0.85, 0.9995, max(10, int(n_points))),
                np.array([0.9997, 0.9999, 0.99997, 1.0]),
            ]
        )
    )
    thrs = np.unique(np.quantile(pixels, qs))
    pts: list[tuple[float, float]] = []
    for t in thrs:
        st = evaluate_detection_at_threshold(det_samples, float(t))
        pts.append((float(st["fp_per_slice"]), float(st.get(f1_key, 0.0))))

    pts.sort(key=lambda x: x[0])
    fps = np.array([p[0] for p in pts], dtype=np.float64)
    f1s = np.array([p[1] for p in pts], dtype=np.float64)
    val = float(np.interp(float(target_fp), fps, f1s))
    return {
        "target_fp": float(target_fp),
        "reg_f1_at_iso_fp": val,
        "observed_fp_min": float(fps.min()),
        "observed_fp_max": float(fps.max()),
    }


def evaluate_small_center_distance_point_hit(
    samples: list[dict[str, Any]],
    threshold: float,
    *,
    min_area: float = 5.0,
    max_area: float = 16.0,
    max_center_dist: float = 4.0,
    spacing_mm: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Center-Distance / Point-Hit evaluation for small lesions (``5–16`` px or mm^2) alongside ``IoU >= 0.25``."""
    sy, sx = (float(spacing_mm[0]), float(spacing_mm[1])) if spacing_mm is not None else (1.0, 1.0)
    unit_area = sy * sx
    total_gt_small = 0
    total_pred_small = 0
    tp_hits = 0
    matched_dists: list[float] = []

    for s in samples:
        gt_mask = np.asarray(s["mask"], dtype=bool)
        roi = np.asarray(s["roi"], dtype=bool)
        pred_mask = (np.asarray(s["score"], dtype=np.float32) >= float(threshold)) & roi

        gt_lbl, n_gt = ndimage.label(gt_mask, structure=EIGHT_CONNECTED)
        gt_small: list[tuple[float, float]] = []
        for cid in range(1, n_gt + 1):
            comp = gt_lbl == cid
            area = float(comp.sum()) * unit_area
            if float(min_area) <= area <= float(max_area):
                ys, xs = np.nonzero(comp)
                gt_small.append((float(ys.mean()) * sy, float(xs.mean()) * sx))

        pred_lbl, n_pred = ndimage.label(pred_mask, structure=EIGHT_CONNECTED)
        pred_cents: list[tuple[float, float]] = []
        for cid in range(1, n_pred + 1):
            comp = pred_lbl == cid
            area = float(comp.sum()) * unit_area
            ys, xs = np.nonzero(comp)
            pred_cents.append((float(ys.mean()) * sy, float(xs.mean()) * sx))
            if float(min_area) <= area <= float(max_area):
                total_pred_small += 1

        total_gt_small += len(gt_small)
        if not gt_small or not pred_cents:
            continue

        pairs: list[tuple[float, int, int]] = []
        for gi, (gy, gx) in enumerate(gt_small):
            for pi, (py, px) in enumerate(pred_cents):
                dist = float(np.hypot(gy - py, gx - px))
                if dist <= float(max_center_dist):
                    pairs.append((dist, gi, pi))
        pairs.sort(key=lambda x: x[0])

        used_gt: set[int] = set()
        used_pred: set[int] = set()
        for dist, gi, pi in pairs:
            if gi not in used_gt and pi not in used_pred:
                used_gt.add(gi)
                used_pred.add(pi)
                tp_hits += 1
                matched_dists.append(dist)

    recall = float(tp_hits / total_gt_small) if total_gt_small > 0 else 0.0
    precision = float(tp_hits / total_pred_small) if total_pred_small > 0 else (1.0 if tp_hits > 0 else 0.0)
    f1 = float(2.0 * tp_hits / (total_gt_small + total_pred_small)) if (total_gt_small + total_pred_small) > 0 else 0.0
    mean_dist = float(np.mean(matched_dists)) if matched_dists else float("nan")
    return {
        "small_5_16_total_gt": int(total_gt_small),
        "small_5_16_point_hit_tp": int(tp_hits),
        "small_5_16_point_hit_recall": recall,
        "small_5_16_point_hit_precision": precision,
        "small_5_16_point_hit_f1": f1,
        "small_5_16_mean_center_distance": mean_dist,
    }


def aggregate_multiseed_metrics(
    per_seed_metrics: Sequence[dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """Aggregate numeric metrics across multiple random seeds as ``mean ± std``."""
    if not per_seed_metrics:
        return {}
    keys = sorted({k for row in per_seed_metrics for k in row.keys()})
    summary: dict[str, dict[str, Any]] = {}
    for k in keys:
        vals = [float(row[k]) for row in per_seed_metrics if k in row and np.isfinite(float(row[k]))]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "n_seeds": int(len(arr)),
            "values": vals,
        }
    return summary

