"""5 Pillars on top of AnomalyDINO (WACV 2025) with independent ablation flags & mechanism telemetry.

Pillars:
1. Soft Contralateral Geodesic Asymmetry (`use_contralateral_sym`)
2. EVT / GPD Negative-Slice Tail Gating (`use_evt_tail_gating`)
3. Linear O(N) Edge-Preserving Guided Filter + Semantic-Gated Fine Residual (`use_guided_filter`)
4. 0D Superlevel Topological Persistence (`use_topological_persistence`) — detection head
5. Inter-Slice 2.5D Axial Consistency (`use_interslice_25d`)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage, stats

from ig_align.memory_bank import AnomalyDINODetector


@dataclass(frozen=True)
class PillarFlags:
    """Feature flags to enable/disable each of the 5 pillars independently."""

    use_contralateral_sym: bool = True
    use_evt_tail_gating: bool = True
    use_guided_filter: bool = True
    use_topological_persistence: bool = True
    use_interslice_25d: bool = True

    def tag(self) -> str:
        bits = [
            ("P1_Sym", self.use_contralateral_sym),
            ("P2_EVT", self.use_evt_tail_gating),
            ("P3_Guided", self.use_guided_filter),
            ("P4_Topo0D", self.use_topological_persistence),
            ("P5_25D", self.use_interslice_25d),
        ]
        active = [k for k, v in bits if v]
        return "+".join(active) if active else "Raw_AnomalyDINO"


def _flip_around_col_2d(arr: np.ndarray, center_col: float) -> np.ndarray:
    """Reflect 2D/3D(..., H, W) array horizontally around column `center_col` with zero padding."""
    w = arr.shape[-1]
    shift = int(round(2.0 * float(center_col) - float(w - 1)))
    flipped = arr[..., ::-1]
    if shift == 0:
        return flipped
    out = np.zeros_like(flipped)
    if shift > 0:
        if shift < w:
            out[..., shift:] = flipped[..., : w - shift]
    else:
        s_abs = -shift
        if s_abs < w:
            out[..., : w - s_abs] = flipped[..., s_abs:]
    return out


def compute_roi_centroid_col(roi: np.ndarray) -> float:
    """Compute geometric horizontal center of mass of a single-slice ROI."""
    roi_b = np.asarray(roi, dtype=bool)
    cols = np.flatnonzero(roi_b.any(axis=0))
    if len(cols) == 0:
        return 0.5 * float(roi_b.shape[1] - 1)
    _, xs = np.where(roi_b)
    return float(np.mean(xs))


def estimate_slice_laplacian_sigma(image_01: np.ndarray, roi: np.ndarray) -> float:
    """Single-slice robust high-frequency noise sigma estimator via interior Laplacian MAD."""
    roi_b = np.asarray(roi, dtype=bool)
    eroded = ndimage.binary_erosion(roi_b, iterations=2)
    mask = eroded if int(eroded.sum()) >= 32 else roi_b
    if int(mask.sum()) < 16:
        return 0.0
    lap = ndimage.laplace(np.asarray(image_01, dtype=np.float32))
    vals = lap[mask]
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    return float(mad / np.sqrt(20.0))


def fit_noise_threshold(
    train_images: np.ndarray,
    train_rois: list[np.ndarray],
    quantile: float = 0.99,
) -> float:
    """Fit single-slice noise ceiling strictly from train_normal clean slices (zero test leakage)."""
    sigmas = [estimate_slice_laplacian_sigma(train_images[i], train_rois[i]) for i in range(len(train_rois))]
    arr = np.asarray(sigmas, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, float(quantile))) if len(arr) > 0 else 0.0


def conditional_noise_prefilter_2d(
    image_01: np.ndarray,
    roi: np.ndarray,
    tau_noise: float | None,
    spatial_radius: int = 2,
    range_sigma_scale: float = 2.5,
) -> tuple[np.ndarray, float, bool]:
    """Single-slice edge-preserving bilateral filter triggered ONLY when noise_sigma > tau_noise.

    Clean slices (sigma_hat <= tau_noise) are returned bit-for-bit unchanged.
    """
    img = np.asarray(image_01, dtype=np.float32)
    sigma_hat = estimate_slice_laplacian_sigma(img, roi)
    if tau_noise is None or float(tau_noise) <= 0.0 or sigma_hat <= float(tau_noise):
        return img, sigma_hat, False

    roi_b = np.asarray(roi, dtype=bool)
    vals = img[roi_b]
    iqr_scale = float(np.std(vals)) * 0.35 if len(vals) >= 16 else 0.05
    sigma_r = max(float(range_sigma_scale) * float(sigma_hat), min(iqr_scale, 0.12), 0.025)
    inv_2sr2 = 1.0 / (2.0 * sigma_r * sigma_r)
    sigma_s = max(float(spatial_radius) * 0.65, 0.8)
    inv_2ss2 = 1.0 / (2.0 * sigma_s * sigma_s)

    h, w = img.shape
    padded = np.pad(img, ((spatial_radius, spatial_radius), (spatial_radius, spatial_radius)), mode="reflect")
    num = np.zeros((h, w), dtype=np.float32)
    den = np.zeros((h, w), dtype=np.float32)
    for dy in range(-spatial_radius, spatial_radius + 1):
        for dx in range(-spatial_radius, spatial_radius + 1):
            w_sp = float(np.exp(-(dy * dy + dx * dx) * inv_2ss2))
            nbr = padded[spatial_radius + dy : spatial_radius + dy + h, spatial_radius + dx : spatial_radius + dx + w]
            diff = nbr - img
            wt = w_sp * np.exp(-(diff * diff) * inv_2sr2)
            num += wt * nbr
            den += wt
    filtered = np.where(roi_b, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    return filtered, sigma_hat, True


def compute_contralateral_geodesic_asymmetry_map(
    feat_map_chw: np.ndarray,
    roi_feat_hw: np.ndarray,
    search_radius: int = 1,
    eps: float = 1e-6,
    centroid_aligned: bool = False,
) -> np.ndarray:
    """Pillar 1: Soft contralateral cosine distance on L2-normalized feature grid (Hf, Wf)."""
    if hasattr(feat_map_chw, "detach"):
        feat_map_chw = feat_map_chw.detach().cpu().numpy()
    feat_map_chw = np.asarray(feat_map_chw, dtype=np.float32)
    _, hf, wf = feat_map_chw.shape
    norms = np.linalg.norm(feat_map_chw, axis=0, keepdims=True)
    f_unit = feat_map_chw / np.maximum(norms, eps)
    f_flip = _flip_around_col_2d(f_unit, compute_roi_centroid_col(roi_feat_hw)) if centroid_aligned else f_unit[:, :, ::-1]

    min_dist = np.full((hf, wf), 2.0, dtype=np.float32)
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            shifted = np.roll(np.roll(f_flip, shift=dy, axis=1), shift=dx, axis=2)
            cos_sim = np.sum(f_unit * shifted, axis=0)
            dist = np.clip(1.0 - cos_sim, 0.0, 2.0).astype(np.float32)
            min_dist = np.minimum(min_dist, dist)

    return np.where(roi_feat_hw, min_dist, 0.0).astype(np.float32)


def modulate_with_contralateral_symmetry(
    score_map: np.ndarray,
    d_contra_upsampled: np.ndarray,
    roi: np.ndarray,
    lambda0: float = 0.15,
    beta: float = 8.0,
    contra_center: float = 0.18,
    midline_protect_thr: float = 8.5,
    midline_eta: float = 1.5,
) -> np.ndarray:
    """Apply soft bilateral asymmetry gate while protecting extreme midline tumors."""
    s = np.asarray(score_map, dtype=np.float32)
    dc = np.asarray(d_contra_upsampled, dtype=np.float32)
    logit = beta * (dc - contra_center) + midline_eta * np.maximum(0.0, s - midline_protect_thr)
    logit = np.clip(logit, -20.0, 20.0)
    gate = lambda0 + (1.0 - lambda0) / (1.0 + np.exp(-logit))
    return np.where(roi, s * gate, 0.0).astype(np.float32)


def compute_slice_tail_to_bulk_stat(
    score_map: np.ndarray,
    roi: np.ndarray,
    eps: float = 1e-6,
    dual_tail_hi: float | None = None,
) -> float:
    """Tail-to-bulk excess statistic T(I) within ROI (optionally max with high tail quantile for tiny foci)."""
    vals = np.asarray(score_map, dtype=np.float32)[np.asarray(roi, dtype=bool)]
    if len(vals) < 16:
        return 1.0
    q_bulk = float(np.quantile(vals, 0.50))
    q_tail = float(np.quantile(vals, 0.985))
    if dual_tail_hi is not None:
        q_tail = max(q_tail, float(np.quantile(vals, float(dual_tail_hi))))
    return float(q_tail / (max(q_bulk, 0.0) + eps))


def fit_evt_tail_gate(train_normal_stats: list[float] | np.ndarray, pot_quantile: float = 0.85) -> dict[str, float]:
    """Fit Generalized Pareto Distribution (GPD) on train_normal tail-to-bulk statistics."""
    arr = np.asarray(train_normal_stats, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 10:
        return {"u": float(np.max(arr)) if len(arr) else 1.5, "shape": 0.0, "scale": 0.1, "p_u": 1.0 - pot_quantile}

    u = float(np.quantile(arr, pot_quantile))
    excess = arr[arr > u] - u
    if len(excess) < 5 or float(np.std(excess)) < 1e-8:
        scale = max(float(np.std(arr)) * 0.5, 1e-3)
        return {"u": u, "shape": 0.0, "scale": scale, "p_u": float(1.0 - pot_quantile)}

    shape, _, scale = stats.genpareto.fit(excess, floc=0.0)
    return {
        "u": u,
        "shape": float(np.clip(shape, -0.3, 0.5)),
        "scale": float(max(scale, 1e-4)),
        "p_u": float(len(excess) / len(arr)),
        "train_q95": float(np.quantile(arr, 0.95)),
    }


def evt_slice_tail_pvalue(stat_val: float, evt_params: dict[str, float]) -> float:
    """Compute EVT upper-tail p-value P(T >= stat_val | H0: normal slice)."""
    u = float(evt_params["u"])
    if stat_val <= u:
        return 1.0
    sf = float(stats.genpareto.sf(float(stat_val - u), c=float(evt_params["shape"]), loc=0.0, scale=float(evt_params["scale"])))
    return float(np.clip(float(evt_params["p_u"]) * sf, 0.0, 1.0))


def apply_evt_slice_suppression(
    score_map: np.ndarray,
    roi: np.ndarray,
    evt_params: dict[str, float],
    alpha_slice: float = 0.12,
    neg_attenuation: float = 0.50,
    dual_tail_hi: float | None = None,
    noise_sigma: float | None = None,
    tau_noise: float | None = None,
    clean_neg_attenuation: float = 0.92,
) -> tuple[np.ndarray, float]:
    """Pillar 2: Attenuate slices compatible with H0 under GPD tail test (with optional single-slice SNR conditioning)."""
    stat_val = compute_slice_tail_to_bulk_stat(score_map, roi, dual_tail_hi=dual_tail_hi)
    p_val = evt_slice_tail_pvalue(stat_val, evt_params)
    eff_atten = float(neg_attenuation)
    if noise_sigma is not None and tau_noise is not None and float(tau_noise) > 0.0:
        if float(noise_sigma) <= float(tau_noise):
            eff_atten = float(clean_neg_attenuation)
        else:
            excess = float(np.clip((float(noise_sigma) - float(tau_noise)) / max(float(tau_noise), 1e-6), 0.0, 1.0))
            eff_atten = float(clean_neg_attenuation) * (1.0 - excess) + float(neg_attenuation) * excess
    if p_val > alpha_slice:
        factor = eff_atten + (1.0 - eff_atten) * (alpha_slice / max(p_val, alpha_slice))
        return np.where(roi, np.asarray(score_map, dtype=np.float32) * float(factor), 0.0).astype(np.float32), p_val
    return np.where(roi, np.asarray(score_map, dtype=np.float32), 0.0).astype(np.float32), p_val


def guided_image_filter_2d(guide: np.ndarray, src: np.ndarray, radius: int = 3, eps: float = 0.005) -> np.ndarray:
    """O(N) Guided Image Filter (He, Sun, Tang, IEEE TPAMI 2013)."""
    g = np.asarray(guide, dtype=np.float32)
    p = np.asarray(src, dtype=np.float32)
    win = 2 * int(radius) + 1
    mean_g = ndimage.uniform_filter(g, size=win, mode="reflect")
    mean_p = ndimage.uniform_filter(p, size=win, mode="reflect")
    mean_gp = ndimage.uniform_filter(g * p, size=win, mode="reflect")
    mean_gg = ndimage.uniform_filter(g * g, size=win, mode="reflect")
    cov_gp = mean_gp - mean_g * mean_p
    var_g = np.maximum(mean_gg - mean_g * mean_g, 0.0)
    a = cov_gp / (var_g + float(eps))
    b = mean_p - a * mean_g
    mean_a = ndimage.uniform_filter(a, size=win, mode="reflect")
    mean_b = ndimage.uniform_filter(b, size=win, mode="reflect")
    return (mean_a * g + mean_b).astype(np.float32)


def spatially_gated_fine_delineation(
    semantic_score: np.ndarray,
    image_01: np.ndarray,
    roi: np.ndarray,
    seed_quantile_or_thr: float = 3.8,
    gate_slope: float = 1.2,
    fine_weight: float = 2.5,
    guided_radius: int = 3,
    guided_eps: float = 0.005,
    centroid_aligned: bool = False,
    small_branch_weight: float = 0.0,
    small_branch_seed_thr: float = 2.5,
    small_branch_radius: int = 1,
) -> np.ndarray:
    """Pillar 3: Semantic-gated contralateral intensity refinement + Guided Filtering (+ optional small-lesion micro-branch)."""
    s = np.asarray(semantic_score, dtype=np.float32)
    roi_b = np.asarray(roi, dtype=bool)
    if not roi_b.any():
        return np.zeros_like(s, dtype=np.float32)

    img_med = ndimage.median_filter(np.asarray(image_01, dtype=np.float32), size=3)
    vals_img = img_med[roi_b]
    med_i = float(np.median(vals_img))
    mad_i = float(max(1.4826 * np.median(np.abs(vals_img - med_i)), 1e-3))
    z_img = np.clip((img_med - med_i) / mad_i, -3.0, 6.0)

    z_flip = _flip_around_col_2d(z_img, compute_roi_centroid_col(roi_b)) if centroid_aligned else z_img[:, ::-1]
    z_flip_local = ndimage.maximum_filter(z_flip, size=(3, 5))
    r_fine = np.maximum(0.0, z_img - 0.7 * np.maximum(z_flip_local, 0.0))

    s_dilated = ndimage.grey_dilation(s, size=(7, 7))
    logit = np.clip(gate_slope * (s_dilated - float(seed_quantile_or_thr)), -15.0, 15.0)
    m_gate = 1.0 / (1.0 + np.exp(-logit))

    combined = s + float(fine_weight) * m_gate * r_fine
    guided = guided_image_filter_2d(img_med, combined, radius=guided_radius, eps=guided_eps)

    if float(small_branch_weight) > 0.0:
        s_small = ndimage.grey_dilation(s, size=(3, 3))
        m_small = 1.0 / (1.0 + np.exp(-np.clip(1.6 * (s_small - float(small_branch_seed_thr)), -15.0, 15.0)))
        img_raw = np.asarray(image_01, dtype=np.float32)
        z_raw = np.clip((img_raw - med_i) / mad_i, -3.0, 6.0)
        z_raw_flip = _flip_around_col_2d(z_raw, compute_roi_centroid_col(roi_b)) if centroid_aligned else z_raw[:, ::-1]
        r_micro = np.maximum(0.0, z_raw - 0.75 * np.maximum(ndimage.maximum_filter(z_raw_flip, size=(3, 3)), 0.0))
        micro_guided = guided_image_filter_2d(
            img_raw, s + float(small_branch_weight) * m_small * r_micro, radius=int(small_branch_radius), eps=0.002
        )
        guided = np.maximum(guided, micro_guided)

    return np.where(roi_b, np.maximum(guided, 0.0), 0.0).astype(np.float32)


def compute_0d_superlevel_persistence_map(
    score: np.ndarray,
    roi: np.ndarray,
    min_persistence: float = 0.0,
    return_diagram: bool = True,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Pillar 4: 0D Superlevel Topological Persistence (h-maxima morphological reconstruction)."""
    s = np.where(roi, np.asarray(score, dtype=np.float32), 0.0)
    h, w = s.shape
    roi_idx = np.flatnonzero(roi.ravel())
    if len(roi_idx) == 0:
        return s, []

    if not return_diagram and min_persistence > 0.0:
        marker = np.maximum(s - float(min_persistence), 0.0)
        prev = np.zeros_like(marker)
        curr = marker.copy()
        struct = np.ones((3, 3), dtype=bool)
        for _ in range(max(h, w)):
            np.copyto(prev, curr)
            curr = np.minimum(ndimage.grey_dilation(prev, footprint=struct), s)
            if np.array_equal(curr, prev):
                break
        return np.where(roi, curr, 0.0).astype(np.float32), []

    vals = s.ravel()[roi_idx]
    order = np.argsort(-vals, kind="mergesort")
    sorted_pixels = roi_idx[order]

    parent = np.full(h * w, -1, dtype=np.int32)
    birth = np.zeros(h * w, dtype=np.float32)
    active = np.zeros(h * w, dtype=bool)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    s_flat = s.ravel()
    pairs: list[dict[str, float]] = []
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for p in sorted_pixels:
        p = int(p)
        r, c = divmod(p, w)
        val = float(s_flat[p])
        active[p] = True
        parent[p] = p
        birth[p] = val

        adj_roots = []
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                np_idx = nr * w + nc
                if active[np_idx]:
                    adj_roots.append(_find(np_idx))

        if not adj_roots:
            continue
        unique_roots = list(dict.fromkeys(adj_roots))
        elder = max(unique_roots + [p], key=lambda rt: (birth[rt], -rt))
        for rt in unique_roots + [p]:
            if rt == elder:
                continue
            pairs.append({"birth": float(birth[rt]), "death": val, "persistence": float(birth[rt] - val), "root": int(rt)})
            parent[rt] = elder

    if min_persistence > 0.0:
        marker = np.maximum(s - float(min_persistence), 0.0)
        prev = np.zeros_like(marker)
        curr = marker.copy()
        struct = np.ones((3, 3), dtype=bool)
        for _ in range(max(h, w)):
            np.copyto(prev, curr)
            curr = np.minimum(ndimage.grey_dilation(prev, footprint=struct), s)
            if np.array_equal(curr, prev):
                break
        return np.where(roi, curr, 0.0).astype(np.float32), pairs

    return s, pairs


def batch_0d_superlevel_persistence_maps(
    score_maps: np.ndarray | list[np.ndarray],
    rois: list[np.ndarray],
    h_pers: float = 0.35,
    device: str = "cpu",
    batch_size: int = 256,
) -> list[np.ndarray]:
    """Compute exact P4 h-maxima reconstruction over a list/array of 2D score maps.

    Uses batched GPU `max_pool2d` morphological dilation when `device` uses CUDA
    (exact bit-for-bit equivalence to 8-connected CPU `ndimage.grey_dilation`) and
    falls back cleanly to pure-CPU `compute_0d_superlevel_persistence_map` otherwise.
    """
    n = len(rois)
    if n == 0:
        return []

    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        try:
            import torch
            import torch.nn.functional as F

            if not torch.cuda.is_available():
                use_cuda = False
        except Exception:
            use_cuda = False

    if not use_cuda:
        outs: list[np.ndarray] = []
        for i, roi in enumerate(rois):
            roi_b = np.asarray(roi, dtype=bool)
            p_thr = float(h_pers) * float(np.std(np.asarray(score_maps[i], dtype=np.float32)[roi_b])) if roi_b.any() else 0.0
            sd, _ = compute_0d_superlevel_persistence_map(score_maps[i], roi_b, min_persistence=p_thr, return_diagram=False)
            outs.append(sd)
        return outs

    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    s_arr = np.stack([np.asarray(score_maps[i], dtype=np.float32) for i in range(n)], axis=0)
    r_arr = np.stack([np.asarray(rois[i], dtype=bool) for i in range(n)], axis=0)
    s_arr = np.where(r_arr, s_arr, 0.0).astype(np.float32)

    p_thrs = np.zeros((n, 1, 1), dtype=np.float32)
    for i in range(n):
        if r_arr[i].any():
            p_thrs[i, 0, 0] = float(h_pers) * float(np.std(s_arr[i][r_arr[i]]))

    marker = np.maximum(s_arr - p_thrs, 0.0).astype(np.float32)
    out_arr = np.zeros_like(s_arr, dtype=np.float32)
    _, h, w = s_arr.shape
    max_iters = max(h, w)

    with torch.inference_mode():
        for start in range(0, n, int(batch_size)):
            end = min(start + int(batch_size), n)
            s_t = torch.from_numpy(s_arr[start:end]).to(dev, non_blocking=True)[:, None]
            c_t = torch.from_numpy(marker[start:end]).to(dev, non_blocking=True)[:, None]
            r_t = torch.from_numpy(r_arr[start:end]).to(dev, non_blocking=True)
            for _ in range(max_iters):
                dil = F.max_pool2d(F.pad(c_t, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
                nxt = torch.minimum(dil, s_t)
                if torch.equal(nxt, c_t):
                    break
                c_t = nxt
            out_arr[start:end] = torch.where(r_t, c_t[:, 0], torch.zeros_like(c_t[:, 0])).cpu().numpy()

    return [out_arr[i] for i in range(n)]


def apply_25d_adjacent_slice_consistency(
    score_maps: list[np.ndarray],
    rows: list[dict[str, Any]],
    rois: list[np.ndarray],
    alpha_floor: float = 0.45,
    adj_half_scale: float = 3.0,
    spatial_dilate: int = 5,
    max_index_gap: int = 8,
) -> list[np.ndarray]:
    """Pillar 5: Inter-slice 2.5D axial consistency voting per patient."""
    by_patient: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        pid = str(r["patient_id"])
        ax = int(float(r.get("axial_index", r.get("slice_index", idx))))
        by_patient[pid].append((ax, idx))

    out = [np.asarray(m, dtype=np.float32).copy() for m in score_maps]
    for _, items in by_patient.items():
        items.sort(key=lambda x: (x[0], str(rows[x[1]].get("slice_id", x[1]))))
        if len(items) < 2:
            continue
        dilated = [
            ndimage.grey_dilation(np.asarray(score_maps[idx], dtype=np.float32), size=(spatial_dilate, spatial_dilate))
            for _, idx in items
        ]
        for pos, (ax, idx) in enumerate(items):
            neighbors = []
            if pos > 0 and abs(ax - items[pos - 1][0]) <= max_index_gap:
                neighbors.append(dilated[pos - 1])
            if pos + 1 < len(items) and abs(items[pos + 1][0] - ax) <= max_index_gap:
                neighbors.append(dilated[pos + 1])
            if not neighbors:
                continue
            adj_support = np.maximum.reduce(neighbors)
            weight = float(alpha_floor) + (1.0 - float(alpha_floor)) * (adj_support / (adj_support + float(adj_half_scale)))
            out[idx] = np.where(rois[idx], np.asarray(score_maps[idx], dtype=np.float32) * weight, 0.0).astype(np.float32)
    return out


class AnomalyDINOWithPillars:
    """Wrapper adding independently toggleable 5 Pillars + mechanism telemetry around frozen AnomalyDINO."""

    def __init__(
        self,
        detector: AnomalyDINODetector,
        flags: PillarFlags | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.detector = detector
        self.flags = flags or PillarFlags()
        self.cfg = cfg or {}
        self.mu_train: float = 0.0
        self.sd_train: float = 1.0
        self.tau_noise: float | None = None
        self.evt_params: dict[str, float] | None = None

    def _compute_raw_and_contra(
        self, imgs_01: np.ndarray, rois: list[np.ndarray], batch_size: int = 16
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
        import torch
        from torch.nn import functional as F

        use_prefilter = bool(self.cfg.get("v2_conditional_prefilter", False))
        use_centroid = bool(self.cfg.get("v2_centroid_flip", False))
        need_sigma = use_prefilter or bool(self.cfg.get("v2_noise_conditioned_evt", False))

        noise_sigmas: list[float] = []
        if need_sigma:
            imgs_eff_list: list[np.ndarray] = []
            for i, roi in enumerate(rois):
                if use_prefilter and self.tau_noise is not None:
                    im_f, sig, _ = conditional_noise_prefilter_2d(imgs_01[i], roi, self.tau_noise)
                else:
                    sig = estimate_slice_laplacian_sigma(imgs_01[i], roi)
                    im_f = np.asarray(imgs_01[i], dtype=np.float32)
                imgs_eff_list.append(im_f)
                noise_sigmas.append(sig)
            imgs_eff = np.stack(imgs_eff_list, axis=0).astype(np.float32)
        else:
            imgs_eff = np.asarray(imgs_01, dtype=np.float32)
            noise_sigmas = [0.0] * len(rois)

        scores, feat_grids, raw_grids = self.detector.predict_maps(
            imgs_eff, rois=rois, batch_size=batch_size, return_features=True
        )
        if not self.flags.use_contralateral_sym:
            return scores, np.zeros_like(scores), raw_grids, imgs_eff, noise_sigmas

        search_r = int(self.cfg.get("v5_contra_search_radius", 1))
        _, _, hf, wf = feat_grids.shape
        rb = np.stack(rois, axis=0).astype(np.float32)
        roi_tok = F.interpolate(torch.from_numpy(rb)[:, None], size=(hf, wf), mode="nearest")[:, 0].bool().numpy()
        contra_list = []
        for i in range(len(imgs_eff)):
            dc = compute_contralateral_geodesic_asymmetry_map(
                feat_grids[i], roi_tok[i], search_radius=search_r, centroid_aligned=use_centroid
            )
            dc_up = F.interpolate(
                torch.from_numpy(dc)[None, None], size=self.detector.input_size, mode="bilinear", align_corners=False
            )[0, 0].numpy()
            contra_list.append(dc_up.astype(np.float32))
        return scores, np.stack(contra_list, axis=0), raw_grids, imgs_eff, noise_sigmas

    def fit_calibration(
        self,
        train_images: np.ndarray,
        train_rois: list[np.ndarray],
        batch_size: int = 16,
        train_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        """Fit train-normal patient-grouped out-of-fold standardization, noise ceiling, & GPD tail gate using ZERO tumor labels."""
        use_centroid = bool(self.cfg.get("v2_centroid_flip", False))
        dual_tail_hi = self.cfg.get("v2_evt_dual_tail_hi")
        dual_tail_f = float(dual_tail_hi) if dual_tail_hi is not None else None

        if bool(self.cfg.get("v2_noise_conditioned_evt", False)) or bool(self.cfg.get("v2_conditional_prefilter", False)):
            self.tau_noise = fit_noise_threshold(
                train_images, train_rois, quantile=float(self.cfg.get("v2_evt_noise_quantile", 0.99))
            )

        pids = [str(r["patient_id"]) for r in train_rows] if train_rows is not None else None
        raw_d, feat_grids, _ = self.detector.predict_out_of_fold_train(
            train_images, rois=train_rois, n_folds=5, batch_size=batch_size, patient_ids=pids
        )
        ct_d = np.zeros_like(raw_d)
        if self.flags.use_contralateral_sym:
            import torch
            from torch.nn import functional as F

            search_r = int(self.cfg.get("v5_contra_search_radius", 1))
            _, _, hf, wf = feat_grids.shape
            rb = np.stack(train_rois, axis=0).astype(np.float32)
            roi_tok = F.interpolate(torch.from_numpy(rb)[:, None], size=(hf, wf), mode="nearest")[:, 0].bool().numpy()
            for i in range(len(train_images)):
                dc = compute_contralateral_geodesic_asymmetry_map(
                    feat_grids[i], roi_tok[i], search_radius=search_r, centroid_aligned=use_centroid
                )
                ct_d[i] = F.interpolate(
                    torch.from_numpy(dc)[None, None], size=self.detector.input_size, mode="bilinear", align_corners=False
                )[0, 0].numpy().astype(np.float32)

        roi_arr = np.stack(train_rois, axis=0)
        self.mu_train = float(raw_d[roi_arr].mean())
        self.sd_train = max(float(raw_d[roi_arr].std()), 1e-6)

        if self.flags.use_evt_tail_gating:
            tr_stats = []
            for i, roi in enumerate(train_rois):
                sn = np.where(roi, np.maximum(((raw_d[i] - self.mu_train) / self.sd_train) + 3.0, 0.0), 0.0).astype(np.float32)
                if self.flags.use_contralateral_sym:
                    sn = modulate_with_contralateral_symmetry(
                        sn, ct_d[i], roi,
                        lambda0=float(self.cfg.get("v5_sym_lambda0", 0.15)),
                        beta=float(self.cfg.get("v5_sym_beta", 8.0)),
                        contra_center=float(self.cfg.get("v5_sym_center", 0.18)),
                        midline_protect_thr=float(self.cfg.get("v5_sym_midline_thr", 8.5)),
                    )
                tr_stats.append(compute_slice_tail_to_bulk_stat(sn, roi, dual_tail_hi=dual_tail_f))
            self.evt_params = fit_evt_tail_gate(tr_stats, pot_quantile=float(self.cfg.get("v5_evt_pot_quantile", 0.85)))

    def predict(
        self,
        imgs_01: np.ndarray,
        rows: list[dict[str, Any]],
        rois: list[np.ndarray],
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Run AnomalyDINO + enabled Pillars and return `det_scores`, `seg_scores`, `raw_grids`, and `evt_pvals`."""
        raw_d, ct_d, raw_grids, imgs_eff, noise_sigmas = self._compute_raw_and_contra(imgs_01, rois, batch_size=batch_size)
        any_pillar = any([
            self.flags.use_contralateral_sym,
            self.flags.use_evt_tail_gating,
            self.flags.use_guided_filter,
            self.flags.use_topological_persistence,
            self.flags.use_interslice_25d,
        ])
        if not any_pillar:
            return {
                "det_scores": raw_d,
                "seg_scores": raw_d,
                "raw_scores": raw_d,
                "raw_grids": raw_grids,
                "evt_pvals": None,
                "evt_enabled": False,
                "noise_sigmas": noise_sigmas,
            }

        use_centroid = bool(self.cfg.get("v2_centroid_flip", False))
        dual_tail_hi = self.cfg.get("v2_evt_dual_tail_hi")
        dual_tail_f = float(dual_tail_hi) if dual_tail_hi is not None else None
        use_noise_evt = bool(self.cfg.get("v2_noise_conditioned_evt", False))
        clean_atten = float(self.cfg.get("v2_clean_neg_attenuation", 0.92))
        small_w = float(self.cfg.get("v2_small_branch_weight", 0.0))
        small_thr = float(self.cfg.get("v2_small_branch_seed_thr", 2.5))
        small_rad = int(self.cfg.get("v2_small_branch_radius", 1))

        seg_maps: list[np.ndarray] = []
        evt_pvals: list[float] = []
        for i, roi in enumerate(rois):
            s = np.where(roi, np.maximum(((raw_d[i] - self.mu_train) / self.sd_train) + 3.0, 0.0), 0.0).astype(np.float32)
            if self.flags.use_contralateral_sym:
                s = modulate_with_contralateral_symmetry(
                    s, ct_d[i], roi,
                    lambda0=float(self.cfg.get("v5_sym_lambda0", 0.15)),
                    beta=float(self.cfg.get("v5_sym_beta", 8.0)),
                    contra_center=float(self.cfg.get("v5_sym_center", 0.18)),
                    midline_protect_thr=float(self.cfg.get("v5_sym_midline_thr", 8.5)),
                )
            p_evt = 1.0
            if self.flags.use_evt_tail_gating and self.evt_params is not None:
                s, p_evt = apply_evt_slice_suppression(
                    s, roi, self.evt_params,
                    alpha_slice=float(self.cfg.get("v5_evt_alpha", 0.12)),
                    neg_attenuation=float(self.cfg.get("v5_evt_neg_attenuation", 0.50)),
                    dual_tail_hi=dual_tail_f,
                    noise_sigma=noise_sigmas[i] if use_noise_evt else None,
                    tau_noise=self.tau_noise if use_noise_evt else None,
                    clean_neg_attenuation=clean_atten,
                )
            evt_pvals.append(p_evt)
            if self.flags.use_guided_filter:
                s = spatially_gated_fine_delineation(
                    s, imgs_eff[i], roi,
                    seed_quantile_or_thr=float(self.cfg.get("v5_fine_seed_thr", 3.8)),
                    fine_weight=float(self.cfg.get("v5_fine_weight", 2.5)),
                    guided_radius=int(self.cfg.get("v5_guided_radius", 3)),
                    guided_eps=float(self.cfg.get("v5_guided_eps", 0.005)),
                    centroid_aligned=use_centroid,
                    small_branch_weight=small_w,
                    small_branch_seed_thr=small_thr,
                    small_branch_radius=small_rad,
                )
            seg_maps.append(s)

        if self.flags.use_interslice_25d:
            seg_maps = apply_25d_adjacent_slice_consistency(
                seg_maps, rows, rois,
                alpha_floor=float(self.cfg.get("v51_25d_alpha_floor", 0.45)),
                adj_half_scale=float(self.cfg.get("v51_25d_adj_scale", 3.0)),
                spatial_dilate=int(self.cfg.get("v51_25d_dilate", 5)),
                max_index_gap=int(self.cfg.get("v51_25d_max_gap", 8)),
            )

        h_pers = float(self.cfg.get("module_b_min_persistence", 0.35))
        if self.flags.use_topological_persistence:
            det_maps = batch_0d_superlevel_persistence_maps(
                seg_maps, rois, h_pers=h_pers, device=str(self.detector.device)
            )
        else:
            det_maps = [np.asarray(m, dtype=np.float32) for m in seg_maps]

        return {
            "det_scores": np.stack(det_maps, axis=0).astype(np.float32),
            "seg_scores": np.stack(seg_maps, axis=0).astype(np.float32),
            "raw_scores": raw_d,
            "raw_grids": raw_grids,
            "evt_pvals": evt_pvals if (self.flags.use_evt_tail_gating and self.evt_params is not None) else None,
            "evt_enabled": bool(self.flags.use_evt_tail_gating and self.evt_params is not None),
            "noise_sigmas": noise_sigmas,
        }


def measure_mechanism_telemetry(
    clean_det_scores: np.ndarray,
    clean_seg_scores: np.ndarray,
    degraded_det_scores: np.ndarray | None,
    clean_raw_grids: np.ndarray,
    degraded_raw_grids: np.ndarray | None,
    masks: list[np.ndarray],
    rois: list[np.ndarray],
    thr_det: float,
    evt_pvals_clean: list[float] | None = None,
    alpha_slice: float = 0.12,
    evt_enabled: bool | None = None,
) -> dict[str, float]:
    """Measure intermediate causal mechanisms: negative-slice distribution shift, border/ventricle FP share, patch stability."""
    evt_active = (evt_pvals_clean is not None) if evt_enabled is None else (bool(evt_enabled) and evt_pvals_clean is not None)
    neg_clean_vals = []
    neg_deg_vals = []
    fp_rim_count = 0
    fp_inner_count = 0
    fp_total = 0
    evt_neg_suppressed = 0
    evt_neg_total = 0
    evt_pos_suppressed = 0
    evt_pos_total = 0

    for i, (m, roi) in enumerate(zip(masks, rois)):
        roi_b = np.asarray(roi, dtype=bool)
        m_b = np.asarray(m, dtype=bool)
        is_neg = not m_b.any()

        if evt_active and evt_pvals_clean is not None and i < len(evt_pvals_clean):
            sup = float(evt_pvals_clean[i]) > alpha_slice
            if is_neg:
                evt_neg_total += 1
                evt_neg_suppressed += int(sup)
            else:
                evt_pos_total += 1
                evt_pos_suppressed += int(sup)

        if is_neg and roi_b.any():
            neg_clean_vals.append(clean_det_scores[i][roi_b])
            if degraded_det_scores is not None:
                neg_deg_vals.append(degraded_det_scores[i][roi_b])

        # Anatomical FP breakdown: outer cortical rim (within 6px of ROI boundary) vs deep/ventricle interior
        pred = (clean_det_scores[i] >= float(thr_det)) & roi_b
        if pred.any():
            dist_from_border = ndimage.distance_transform_edt(roi_b)
            rim_mask = roi_b & (dist_from_border <= 6.0)
            lbl, npred = ndimage.label(pred, np.ones((3, 3), dtype=np.uint8))
            for pid in range(1, npred + 1):
                comp = lbl == pid
                if np.logical_and(comp, m_b).any():
                    continue
                fp_total += 1
                if float(np.logical_and(comp, rim_mask).mean() / max(comp.mean(), 1e-8)) >= 0.5:
                    fp_rim_count += 1
                else:
                    fp_inner_count += 1

    neg_c = np.concatenate(neg_clean_vals) if neg_clean_vals else np.array([0.0], dtype=np.float32)
    neg_mean_c = float(np.mean(neg_c))
    neg_q95_c = float(np.quantile(neg_c, 0.95))
    if neg_deg_vals:
        neg_d = np.concatenate(neg_deg_vals)
        neg_mean_d = float(np.mean(neg_d))
        neg_q95_d = float(np.quantile(neg_d, 0.95))
        neg_shift_rel = float((neg_q95_d - neg_q95_c) / max(abs(neg_q95_c), 1e-6))
    else:
        neg_mean_d = neg_mean_c
        neg_q95_d = neg_q95_c
        neg_shift_rel = 0.0

    # Patch rank stability under Clean vs Degraded (Spearman + Top-5% Jaccard)
    spearman_vals = []
    top5_jacc = []
    if degraded_raw_grids is not None and clean_raw_grids.shape == degraded_raw_grids.shape:
        for i in range(len(clean_raw_grids)):
            c_flat = clean_raw_grids[i].ravel()
            d_flat = degraded_raw_grids[i].ravel()
            if float(np.std(c_flat)) > 1e-6 and float(np.std(d_flat)) > 1e-6:
                rho, _ = stats.spearmanr(c_flat, d_flat)
                if np.isfinite(rho):
                    spearman_vals.append(float(rho))
            k5 = max(1, int(round(0.05 * len(c_flat))))
            top_c = set(np.argsort(c_flat)[-k5:].tolist())
            top_d = set(np.argsort(d_flat)[-k5:].tolist())
            top5_jacc.append(float(len(top_c & top_d) / max(len(top_c | top_d), 1)))

    return {
        "neg_clean_mean": neg_mean_c,
        "neg_clean_q95": neg_q95_c,
        "neg_degraded_mean": neg_mean_d,
        "neg_degraded_q95": neg_q95_d,
        "neg_q95_relative_shift": neg_shift_rel,
        "fp_total": float(fp_total),
        "fp_cortical_rim_ratio": float(fp_rim_count / max(fp_total, 1)),
        "fp_inner_ventricle_ratio": float(fp_inner_count / max(fp_total, 1)),
        "evt_neg_suppressed_rate": float(evt_neg_suppressed / max(evt_neg_total, 1)),
        "evt_pos_suppressed_rate": float(evt_pos_suppressed / max(evt_pos_total, 1)),
        "patch_spearman_clean_vs_deg": float(np.mean(spearman_vals)) if spearman_vals else 1.0,
        "patch_top5_jaccard_clean_vs_deg": float(np.mean(top5_jacc)) if top5_jacc else 1.0,
    }
