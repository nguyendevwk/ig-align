"""Patient-level Conformalized Topological Risk Control (CTRC) — Pure CPU module.

Implements two distinct finite-sample risk control guarantees at the **patient level**
(preserving exchangeability across independent patients, never at the correlated slice level):

1. **Split Conformal Risk Control (CRC; Angelopoulos et al., ICLR 2024):**
   Selects the smallest threshold ``tau_CRC`` such that
       ``(n / (n + 1)) * R_hat(tau) + 1 / (n + 1) <= alpha``,
   guaranteeing expected patient-level risk ``E[l(X_test, tau_CRC)] <= alpha``.

2. **Risk-Controlling Prediction Sets (RCPS; Bates et al., JACM 2021):**
   Uses a high-probability upper confidence bound (both Waudby-Smith–Ramdas betting
   martingale UCB and Hoeffding UCB) at confidence level ``1 - delta``, guaranteeing PAC
   control ``P(E[l(X_test, tau_RCPS)] <= alpha) >= 1 - delta``.

Two bounded patient-level losses in ``[0, 1]`` are supported on post-``P4_Topo0D`` score maps:
- ``l_spec(j, tau)``: fraction of negative slices of patient ``j`` with >= 1 false-positive
  component (``1 - Negative-Slice Specificity``), evaluated on patients with >= 1 negative slice.
- ``l_fp(j, tau) = min(mean_FP_per_slice(j, tau), B) / B`` with ``B in {1.0, 2.0}``.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.stats import wasserstein_distance

from ig_align.metrics import match_cached_regions, precompute_reference_regions


def _group_indices_by_patient(samples: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        pid = str(sample.get("patient_id") or sample.get("slice_id", f"p_{idx}").split("_axial_")[0])
        grouped[pid].append(idx)
    return dict(sorted(grouped.items(), key=lambda kv: kv[0]))


def compute_patient_loss_matrices(
    samples: Sequence[dict[str, Any]],
    thresholds: Sequence[float],
    *,
    fp_cap_bound_b: float = 2.0,
    min_coverage: float = 0.10,
) -> dict[str, Any]:
    """Compute bounded ``[0, 1]`` patient-level loss matrices ``l_fp`` and ``l_spec`` over ``thresholds``.

    Returns strictly ordered increasing ``thresholds`` alongside both raw and conservative
    monotone-envelope loss matrices (``l_tilde(j, tau) = sup_{tau' >= tau} l(j, tau')``) so
    CRC/RCPS monotonicity assumptions hold rigorously even if a connected component splits.
    """
    thrs = np.array(sorted(set(float(t) for t in thresholds)), dtype=np.float64)
    if thrs.size == 0:
        raise ValueError("thresholds must be non-empty.")
    bound_b = float(fp_cap_bound_b)
    if bound_b <= 0.0:
        raise ValueError(f"fp_cap_bound_b must be > 0, got {bound_b}")

    cached_refs = precompute_reference_regions([np.asarray(s["mask"], dtype=bool) for s in samples])
    by_pid = _group_indices_by_patient(samples)
    all_pids = list(by_pid.keys())
    neg_pids = [
        pid for pid in all_pids
        if any(not bool(np.asarray(samples[i]["mask"], dtype=bool).any()) for i in by_pid[pid])
    ]

    n_all = len(all_pids)
    n_neg = len(neg_pids)
    n_t = int(thrs.size)

    l_fp_raw = np.zeros((n_all, n_t), dtype=np.float64)
    raw_fp_per_slice = np.zeros((n_all, n_t), dtype=np.float64)
    l_spec_raw = np.zeros((n_neg, n_t), dtype=np.float64)

    slice_max = np.array(
        [
            float(np.asarray(s["score"], dtype=np.float32)[np.asarray(s["roi"], dtype=bool)].max())
            if bool(np.asarray(s["roi"], dtype=bool).any())
            else -np.inf
            for s in samples
        ],
        dtype=np.float64,
    )
    slice_is_neg = np.array([not bool(np.asarray(s["mask"], dtype=bool).any()) for s in samples], dtype=bool)

    neg_pid_to_row = {pid: r for r, pid in enumerate(neg_pids)}

    for k, thr in enumerate(thrs):
        fp_counts = np.zeros(len(samples), dtype=np.float64)
        neg_alert = np.zeros(len(samples), dtype=np.float64)
        for i, (sample, cref) in enumerate(zip(samples, cached_refs)):
            if slice_max[i] < thr:
                continue
            pred = (np.asarray(sample["score"], dtype=np.float32) >= thr) & np.asarray(sample["roi"], dtype=bool)
            if not bool(pred.any()):
                continue
            if slice_is_neg[i]:
                neg_alert[i] = 1.0
            stats = match_cached_regions(cref, pred, min_coverage=min_coverage)
            fp_counts[i] = float(stats["false_positive_regions"])

        for p_idx, pid in enumerate(all_pids):
            idxs = by_pid[pid]
            mean_fp = float(fp_counts[idxs].mean())
            raw_fp_per_slice[p_idx, k] = mean_fp
            l_fp_raw[p_idx, k] = min(mean_fp, bound_b) / bound_b
            if pid in neg_pid_to_row:
                neg_idxs = [i for i in idxs if slice_is_neg[i]]
                l_spec_raw[neg_pid_to_row[pid], k] = float(neg_alert[neg_idxs].mean())

    # Conservative upper monotone envelope in increasing tau: sup_{tau' >= tau} l(j, tau')
    l_fp_mono = np.maximum.accumulate(l_fp_raw[:, ::-1], axis=1)[:, ::-1]
    l_spec_mono = np.maximum.accumulate(l_spec_raw[:, ::-1], axis=1)[:, ::-1]

    fp_env_max_diff = float(np.max(np.abs(l_fp_mono - l_fp_raw))) if l_fp_raw.size else 0.0
    spec_env_max_diff = float(np.max(np.abs(l_spec_mono - l_spec_raw))) if l_spec_raw.size else 0.0

    return {
        "thresholds": thrs,
        "all_patient_ids": all_pids,
        "neg_patient_ids": neg_pids,
        "n_patients": n_all,
        "n_neg_patients": n_neg,
        "fp_cap_bound_b": bound_b,
        "l_fp_raw": l_fp_raw,
        "l_fp_monotone": l_fp_mono,
        "raw_fp_per_slice": raw_fp_per_slice,
        "l_spec_raw": l_spec_raw,
        "l_spec_monotone": l_spec_mono,
        "fp_monotone_envelope_max_diff": fp_env_max_diff,
        "spec_monotone_envelope_max_diff": spec_env_max_diff,
    }


def hoeffding_upper_confidence_bound(losses: np.ndarray, delta: float = 0.10) -> float:
    """Hoeffding upper confidence bound for bounded ``[0, 1]`` i.i.d. patient losses."""
    arr = np.asarray(losses, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return 1.0
    mean_val = float(arr.mean())
    radius = math.sqrt(math.log(1.0 / float(delta)) / (2.0 * n))
    return float(min(1.0, mean_val + radius))


def wsr_upper_confidence_bound(
    losses: np.ndarray,
    delta: float = 0.10,
    *,
    bet_cap: float = 0.75,
    tol: float = 1e-5,
) -> float:
    """Waudby-Smith–Ramdas (JRSS-B 2024) betting-martingale UCB for ``[0, 1]`` bounded variables.

    For a fixed deterministic patient ordering (independent of scores/labels), tests H_0: E[L] >= mu
    via the supermartingale ``K_t(mu) = prod_{i=1}^t (1 - nu_i(mu) * (L_i - mu))``.
    Returns the smallest ``mu in [mean(L), 1]`` not rejected at level ``delta``.
    """
    arr = np.clip(np.asarray(losses, dtype=np.float64).ravel(), 0.0, 1.0)
    n = int(arr.size)
    if n == 0:
        return 1.0
    mean_val = float(arr.mean())
    if mean_val >= 1.0 - tol:
        return 1.0

    # Predictable plug-in mean & variance sequences (strictly using past observations 1..t-1)
    csum = np.cumsum(arr)
    t_idx = np.arange(1, n + 1, dtype=np.float64)
    mu_hat = np.empty(n, dtype=np.float64)
    mu_hat[0] = 0.5
    mu_hat[1:] = (0.5 + csum[:-1]) / t_idx[1:]

    sq_dev = (arr - mu_hat) ** 2
    csum_sq = np.cumsum(sq_dev)
    var_hat = np.empty(n, dtype=np.float64)
    var_hat[0] = 0.25
    var_hat[1:] = (0.25 + csum_sq[:-1]) / t_idx[1:]

    log_inv_delta = math.log(1.0 / float(delta))
    raw_lam = np.sqrt(2.0 * log_inv_delta / (n * np.maximum(var_hat, 1e-8)))

    def _rejected(mu: float) -> bool:
        if mu <= 1e-12:
            return False
        # Ensure 1 - nu_i * (L_i - mu) >= 1 - bet_cap > 0 for all L_i in [0, 1]:
        # Since L_i - mu <= 1 - mu and -(L_i - mu) <= mu, bounding nu_i <= bet_cap / max(mu, 1 - mu)
        # guarantees strict positivity for all L_i in [0, 1].
        max_nu = float(bet_cap) / max(mu, 1.0 - mu, 1e-8)
        nu = np.minimum(raw_lam, max_nu)
        factors = 1.0 - nu * (arr - mu)
        if np.any(factors <= 0.0):
            return False
        log_wealth = np.cumsum(np.log(factors))
        return bool(np.max(log_wealth) >= log_inv_delta)

    # Note: for H_0: E[L] >= mu, larger mu makes (L_i - mu) more negative -> larger wealth -> easier to reject.
    # Therefore if mu is rejected, all mu' > mu are also rejected. We want the infimum of rejected mu.
    if not _rejected(1.0 - 1e-9):
        return 1.0

    lo, hi = mean_val, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _rejected(mid):
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return float(min(1.0, hi))


def select_crc_threshold(
    thresholds: np.ndarray,
    monotone_losses: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Split Conformal Risk Control (Angelopoulos et al., ICLR 2024).

    Guarantees ``E[l(X_test, tau_CRC)] <= alpha`` under patient-level exchangeability.
    """
    thrs = np.asarray(thresholds, dtype=np.float64)
    n = int(monotone_losses.shape[0])
    if n == 0:
        raise ValueError("monotone_losses has 0 patients.")
    emp_risk = monotone_losses.mean(axis=0)
    crc_risk = (n / (n + 1.0)) * emp_risk + 1.0 / (n + 1.0)
    feasible = np.where(crc_risk <= float(alpha) + 1e-12)[0]
    if feasible.size == 0:
        return {
            "method": "split_crc",
            "alpha": float(alpha),
            "n_patients": n,
            "feasible": False,
            "threshold": float(np.nextafter(thrs[-1], np.inf)),
            "empirical_risk": float(emp_risk[-1]),
            "crc_upper_risk": float(crc_risk[-1]),
            "min_achievable_crc_risk": float(crc_risk.min()),
        }
    k = int(feasible[0])
    return {
        "method": "split_crc",
        "alpha": float(alpha),
        "n_patients": n,
        "feasible": True,
        "threshold": float(thrs[k]),
        "empirical_risk": float(emp_risk[k]),
        "crc_upper_risk": float(crc_risk[k]),
        "min_achievable_crc_risk": float(crc_risk.min()),
    }


def select_rcps_threshold(
    thresholds: np.ndarray,
    monotone_losses: np.ndarray,
    alpha: float,
    delta: float = 0.10,
    bound: str = "wsr",
) -> dict[str, Any]:
    """Risk-Controlling Prediction Sets (Bates et al., JACM 2021).

    Guarantees ``P(E[l(X_test, tau_RCPS)] <= alpha) >= 1 - delta`` under i.i.d. patients.
    """
    thrs = np.asarray(thresholds, dtype=np.float64)
    n, n_t = monotone_losses.shape
    if n == 0:
        raise ValueError("monotone_losses has 0 patients.")
    emp_risk = monotone_losses.mean(axis=0)
    ucb_fn = wsr_upper_confidence_bound if bound == "wsr" else hoeffding_upper_confidence_bound
    ucbs = np.array([ucb_fn(monotone_losses[:, k], delta=delta) for k in range(n_t)], dtype=np.float64)

    # For valid monotone RCPS, require UCB(tau') <= alpha for all tau' >= tau
    feasible_suffix = np.logical_and.accumulate((ucbs <= float(alpha) + 1e-12)[::-1])[::-1]
    feasible = np.where(feasible_suffix)[0]
    if feasible.size == 0:
        return {
            "method": f"rcps_{bound}",
            "alpha": float(alpha),
            "delta": float(delta),
            "n_patients": n,
            "feasible": False,
            "threshold": float(np.nextafter(thrs[-1], np.inf)),
            "empirical_risk": float(emp_risk[-1]),
            "rcps_ucb": float(ucbs[-1]),
            "min_achievable_ucb": float(ucbs.min()),
        }
    k = int(feasible[0])
    return {
        "method": f"rcps_{bound}",
        "alpha": float(alpha),
        "delta": float(delta),
        "n_patients": n,
        "feasible": True,
        "threshold": float(thrs[k]),
        "empirical_risk": float(emp_risk[k]),
        "rcps_ucb": float(ucbs[k]),
        "min_achievable_ucb": float(ucbs.min()),
    }


def evaluate_patient_risk_at_threshold(
    samples: Sequence[dict[str, Any]],
    threshold: float,
    *,
    fp_cap_bound_b: float = 2.0,
    min_coverage: float = 0.10,
) -> dict[str, Any]:
    """Evaluate realized patient-level ``l_fp``, ``l_spec``, and raw ``FP/slice`` at a fixed ``threshold``."""
    out = compute_patient_loss_matrices(
        samples,
        [float(threshold)],
        fp_cap_bound_b=fp_cap_bound_b,
        min_coverage=min_coverage,
    )
    l_fp = out["l_fp_raw"][:, 0]
    l_spec = out["l_spec_raw"][:, 0]
    raw_fp = out["raw_fp_per_slice"][:, 0]
    return {
        "threshold": float(threshold),
        "n_patients": int(out["n_patients"]),
        "n_neg_patients": int(out["n_neg_patients"]),
        "mean_l_fp": float(l_fp.mean()) if l_fp.size else 0.0,
        "mean_raw_fp_per_slice_patient_avg": float(raw_fp.mean()) if raw_fp.size else 0.0,
        "mean_l_spec": float(l_spec.mean()) if l_spec.size else 0.0,
        "patient_mean_neg_specificity": float(1.0 - l_spec.mean()) if l_spec.size else 1.0,
    }


def compute_patient_score_wasserstein(
    clean_samples: Sequence[dict[str, Any]],
    shifted_samples: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Compute 1D Wasserstein-1 distance between clean and shifted patient-level max score distributions."""
    def _patient_max_scores(samples: Sequence[dict[str, Any]], neg_only: bool = False) -> np.ndarray:
        by_pid = _group_indices_by_patient(samples)
        vals = []
        for idxs in by_pid.values():
            sel = [
                i for i in idxs
                if (not neg_only or not bool(np.asarray(samples[i]["mask"], dtype=bool).any()))
            ]
            if not sel:
                continue
            smax = max(
                float(np.asarray(samples[i]["score"], dtype=np.float32)[np.asarray(samples[i]["roi"], dtype=bool)].max())
                if bool(np.asarray(samples[i]["roi"], dtype=bool).any())
                else 0.0
                for i in sel
            )
            vals.append(smax)
        return np.array(vals, dtype=np.float64)

    c_all = _patient_max_scores(clean_samples, neg_only=False)
    s_all = _patient_max_scores(shifted_samples, neg_only=False)
    c_neg = _patient_max_scores(clean_samples, neg_only=True)
    s_neg = _patient_max_scores(shifted_samples, neg_only=True)
    return {
        "w1_patient_max_score_all": float(wasserstein_distance(c_all, s_all)) if (c_all.size and s_all.size) else 0.0,
        "w1_patient_max_score_neg": float(wasserstein_distance(c_neg, s_neg)) if (c_neg.size and s_neg.size) else 0.0,
    }
