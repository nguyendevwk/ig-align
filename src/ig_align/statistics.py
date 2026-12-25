"""Strict Patient-Level Independent Statistics, Calibration (ECE/Brier), KDE Density M_hat, and 3D UCSF Aggregation.

Eliminates pseudo-replication (never treats repeated degradation levels on the same patient cohort
as independent Wilcoxon samples). Performs all paired tests across independent patients
(n=40, n=60, or pooled disjoint n=140) with Holm-Bonferroni correction across conditions.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.stats import gaussian_kde, ttest_1samp, wilcoxon

from ig_align.metrics_3d import (
    compute_dice_3d,
    compute_hd95_mm,
    compute_lesion_wise_f1_3d,
)


def paired_patient_wilcoxon_and_bootstrap(
    vals_cand: Sequence[float],
    vals_base: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_bootstrap: int = 10000,
    seed: int = 521809,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank, Rank-Biserial r_rb, Cliff's delta, and 10k bootstrap CI over independent patients."""
    a = np.asarray(vals_cand, dtype=np.float64)
    b = np.asarray(vals_base, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = int(a.size)
    if n == 0:
        return {
            "n_patients": 0,
            "mean_cand": float("nan"),
            "mean_base": float("nan"),
            "mean_delta": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_raw": 1.0,
            "r_rb": 0.0,
            "cliffs_delta": 0.0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }

    diff = (a - b) if higher_is_better else (b - a)  # positive = cand better
    raw_delta = a - b
    nz = diff[np.abs(diff) > 1e-12]
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(n - wins - losses)

    if nz.size == 0:
        p_raw = 1.0
        r_rb = 0.0
    else:
        try:
            stat = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            p_raw = float(stat.pvalue)
        except Exception:
            p_raw = 1.0
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        denom = w_pos + w_neg
        r_rb = float((w_pos - w_neg) / denom) if denom > 0 else 0.0

    # Cliff's delta (paired-margin non-parametric dominance)
    cmp = np.sign(a[:, None] - b[None, :]) if higher_is_better else np.sign(b[:, None] - a[None, :])
    cliffs_d = float(cmp.mean())

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = raw_delta[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_patients": n,
        "mean_cand": float(a.mean()),
        "mean_base": float(b.mean()),
        "mean_delta": float(raw_delta.mean()),
        "median_delta": float(np.median(raw_delta)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_raw": p_raw,
        "r_rb": r_rb,
        "cliffs_delta": cliffs_d,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def apply_holm_bonferroni(results_by_key: dict[str, dict[str, Any]], p_key: str = "p_raw") -> dict[str, dict[str, Any]]:
    """Apply exact Holm-Bonferroni step-down adjustment across a family of tests."""
    items = [(k, float(v.get(p_key, 1.0))) for k, v in results_by_key.items()]
    m = len(items)
    order = sorted(range(m), key=lambda i: items[i][1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, items[idx][1] * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out = {}
    for i, (k, _) in enumerate(items):
        d = dict(results_by_key[k])
        d["p_holm"] = float(adj[i])
        out[k] = d
    return out


def tost_patient_equivalence(
    vals_cand: Sequence[float],
    vals_base: Sequence[float],
    margin: float = 0.02,
) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) for equivalence within [-margin, +margin] across independent patients."""
    a = np.asarray(vals_cand, dtype=np.float64)
    b = np.asarray(vals_base, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    n = int(diff.size)
    if n < 3:
        return {"n_patients": n, "mean_diff": 0.0, "sd_diff": 0.0, "margin": margin, "p_tost": 1.0, "equivalent": False}
    sd = float(diff.std(ddof=1))
    if sd < 1e-12:
        eq = bool(abs(float(diff.mean())) < margin)
        return {"n_patients": n, "mean_diff": float(diff.mean()), "sd_diff": 0.0, "margin": margin, "p_tost": 0.0 if eq else 1.0, "equivalent": eq}
    _, p_lo = ttest_1samp(diff, popmean=-float(margin), alternative="greater")
    _, p_hi = ttest_1samp(diff, popmean=float(margin), alternative="less")
    p_tost = float(max(p_lo, p_hi))
    return {
        "n_patients": n,
        "mean_diff": float(diff.mean()),
        "sd_diff": sd,
        "margin": float(margin),
        "p_tost": p_tost,
        "equivalent": bool(p_tost < 0.05),
    }


def estimate_kde_peak_density_bound(
    cal_neg_patient_max: Sequence[float],
    w1_distance: float,
) -> dict[str, float]:
    """Estimate calibration peak density M_hat = sup_z p_hat_cal(z) via Gaussian KDE (Silverman)
    and evaluate the Proposition 1 theoretical upper bound 2 * sqrt(M_hat * W1).
    """
    arr = np.asarray(cal_neg_patient_max, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3 or float(arr.std()) < 1e-8:
        return {"m_hat_kde": float("nan"), "w1": float(w1_distance), "bound_2sqrt_mw1": float("nan"), "bound_nontrivial": 0.0}
    kde = gaussian_kde(arr, bw_method="silverman")
    grid = np.linspace(float(arr.min()) - 1.0, float(arr.max()) + 1.0, 1024)
    m_hat = float(np.max(kde(grid)))
    bound = float(2.0 * np.sqrt(max(m_hat, 0.0) * max(float(w1_distance), 0.0)))
    return {
        "m_hat_kde": m_hat,
        "w1": float(w1_distance),
        "bound_2sqrt_mw1": bound,
        "bound_nontrivial": 1.0 if bound < 1.0 else 0.0,
    }


def compute_ece_and_brier(
    slice_scores: Sequence[float],
    slice_labels: Sequence[int | bool],
    cal_tau: float,
    cal_scale: float,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute slice-level ECE and Brier Score using logistic probability calibrated strictly on val_clean."""
    s = np.asarray(slice_scores, dtype=np.float64)
    y = np.asarray(slice_labels, dtype=np.float64)
    if s.size == 0:
        return {"ece": 0.0, "brier_score": 0.0}
    scale = max(float(cal_scale), 1e-6)
    z = np.clip((s - float(cal_tau)) / scale, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-z))
    brier = float(np.mean((probs - y) ** 2))

    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(probs.size)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 < 1.0:
            m = (probs >= b0) & (probs < b1)
        else:
            m = (probs >= b0) & (probs <= b1)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(probs[m].mean()) - float(y[m].mean()))
    return {"ece": float(ece), "brier_score": brier}


def evaluate_3d_patient_volumes(
    samples: Sequence[dict[str, Any]],
    threshold: float,
    *,
    dz_mm: float = 5.0,
    dx_mm: float = 1.0,
    dy_mm: float = 1.0,
    min_iou_3d: float = 0.10,
) -> dict[str, Any]:
    """Stack axial 2D slices per patient into 3D volumes (ordered by axial_index) and compute
    3D Dice, HD95 (mm), 3D Lesion-wise F1 (26-connected), 3D FP/scan, and 3D volume relative error.

    Note: UCSF-PDGM slices are extracted at 5-slice axial stride (dz_mm = 5.0 mm, in-plane 1.0x1.0 mm^2).
    """
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        pid = str(s.get("patient_id") or s.get("slice_id", "unknown").split("_axial_")[0])
        by_pid[pid].append(s)

    per_patient_3d: dict[str, dict[str, float]] = {}
    dices, hd95s, f1s, fps, vol_errs = [], [], [], [], []
    spacing = (float(dz_mm), float(dx_mm), float(dy_mm))

    for pid, slist in sorted(by_pid.items()):
        slist_sorted = sorted(slist, key=lambda x: int(x.get("axial_index", 0)))
        pred_vol = np.stack(
            [(np.asarray(s["score"], dtype=np.float32) >= float(threshold)) & np.asarray(s["roi"], dtype=bool) for s in slist_sorted],
            axis=0,
        )
        gt_vol = np.stack([np.asarray(s["mask"], dtype=bool) for s in slist_sorted], axis=0)

        d3 = compute_dice_3d(pred_vol, gt_vol)
        hd = compute_hd95_mm(pred_vol, gt_vol, spacing_zyx_mm=spacing)
        l3 = compute_lesion_wise_f1_3d(pred_vol, gt_vol, min_iou=min_iou_3d)
        gt_v = float(gt_vol.sum())
        pr_v = float(pred_vol.sum())
        rel_err = abs(pr_v - gt_v) / max(gt_v, 1.0)

        dices.append(d3)
        if np.isfinite(hd):
            hd95s.append(hd)
        f1s.append(float(l3["lesion_f1_3d"]))
        fps.append(float(l3["fp_3d"]))
        vol_errs.append(rel_err)

        per_patient_3d[pid] = {
            "dice_3d": float(d3),
            "hd95_mm": float(hd) if np.isfinite(hd) else float("nan"),
            "lesion_f1_3d": float(l3["lesion_f1_3d"]),
            "fp_3d_scan": float(l3["fp_3d"]),
            "vol_rel_err": float(rel_err),
        }

    return {
        "n_patients": len(by_pid),
        "spacing_zyx_mm": list(spacing),
        "mean_dice_3d": float(np.mean(dices)) if dices else 0.0,
        "median_dice_3d": float(np.median(dices)) if dices else 0.0,
        "mean_hd95_mm": float(np.mean(hd95s)) if hd95s else float("nan"),
        "median_hd95_mm": float(np.median(hd95s)) if hd95s else float("nan"),
        "hd95_finite_patients": len(hd95s),
        "mean_lesion_f1_3d": float(np.mean(f1s)) if f1s else 0.0,
        "mean_fp_3d_per_scan": float(np.mean(fps)) if fps else 0.0,
        "mean_vol_rel_err": float(np.mean(vol_errs)) if vol_errs else 0.0,
        "per_patient_3d": per_patient_3d,
    }
