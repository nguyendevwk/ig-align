"""3D NIfTI clinical evaluation metrics, Dual-Axis 2.5D inference, and perceptual-hash deduplication."""
from __future__ import annotations

import hashlib
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

TWENTY_SIX_CONNECTED = np.ones((3, 3, 3), dtype=np.uint8)
SIX_CONNECTED = ndimage.generate_binary_structure(3, 1)


def compute_dice_3d(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute volumetric 3D Dice similarity coefficient."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} != gt {g.shape}")
    p_sum = int(p.sum())
    g_sum = int(g.sum())
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int((p & g).sum())
    return float(2.0 * inter / (p_sum + g_sum))


def compute_hd95_mm(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Compute symmetric 95th-percentile Hausdorff Distance (HD95) in millimeters using exact NIfTI spacing."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} != gt {g.shape}")
    p_any = bool(p.any())
    g_any = bool(g.any())
    if not p_any and not g_any:
        return 0.0
    if not p_any or not g_any:
        return float("inf")

    p_surf = p ^ ndimage.binary_erosion(p, structure=SIX_CONNECTED, border_value=0)
    g_surf = g ^ ndimage.binary_erosion(g, structure=SIX_CONNECTED, border_value=0)
    if not p_surf.any():
        p_surf = p
    if not g_surf.any():
        g_surf = g

    dt_g = ndimage.distance_transform_edt(~g_surf, sampling=spacing_zyx_mm)
    dt_p = ndimage.distance_transform_edt(~p_surf, sampling=spacing_zyx_mm)
    d_pg = dt_g[p_surf]
    d_gp = dt_p[g_surf]
    all_dists = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_dists, 95))


def compute_lesion_wise_f1_3d(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    min_iou: float = 0.10,
) -> dict[str, float | int]:
    """Compute 3D lesion-wise Precision, Recall, and F1 using 26-connected components and 1-to-1 IoU matching."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} != gt {g.shape}")

    gt_lbl, n_gt = ndimage.label(g, structure=TWENTY_SIX_CONNECTED)
    pred_lbl, n_pred = ndimage.label(p, structure=TWENTY_SIX_CONNECTED)

    if n_gt == 0 and n_pred == 0:
        return {"tp_3d": 0, "fp_3d": 0, "fn_3d": 0, "lesion_precision_3d": 1.0, "lesion_recall_3d": 1.0, "lesion_f1_3d": 1.0}
    if n_gt == 0 or n_pred == 0:
        return {
            "tp_3d": 0,
            "fp_3d": int(n_pred),
            "fn_3d": int(n_gt),
            "lesion_precision_3d": 0.0,
            "lesion_recall_3d": 0.0,
            "lesion_f1_3d": 0.0,
        }

    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    gt_slices = ndimage.find_objects(gt_lbl)
    pred_slices = ndimage.find_objects(pred_lbl)
    for gi, gsl in enumerate(gt_slices):
        if gsl is None:
            continue
        g_comp = gt_lbl[gsl] == (gi + 1)
        g_area = int(g_comp.sum())
        for pi, psl in enumerate(pred_slices):
            if psl is None:
                continue
            # Bounding-box intersection check
            if any(gsl[d].stop <= psl[d].start or psl[d].stop <= gsl[d].start for d in range(3)):
                continue
            inter_sl = tuple(slice(max(gsl[d].start, psl[d].start), min(gsl[d].stop, psl[d].stop)) for d in range(3))
            inter = int(((gt_lbl[inter_sl] == (gi + 1)) & (pred_lbl[inter_sl] == (pi + 1))).sum())
            if inter == 0:
                continue
            p_area = int((pred_lbl[psl] == (pi + 1)).sum())
            iou_mat[gi, pi] = float(inter / (g_area + p_area - inter))

    r_ind, c_ind = linear_sum_assignment(-iou_mat)
    tp = int(sum(1 for r, c in zip(r_ind, c_ind) if iou_mat[r, c] >= float(min_iou)))
    fp = int(n_pred - tp)
    fn = int(n_gt - tp)
    prec = float(tp / n_pred) if n_pred > 0 else 0.0
    rec = float(tp / n_gt) if n_gt > 0 else 0.0
    f1 = float(2.0 * tp / (n_gt + n_pred)) if (n_gt + n_pred) > 0 else 0.0
    return {
        "tp_3d": tp,
        "fp_3d": fp,
        "fn_3d": fn,
        "lesion_precision_3d": prec,
        "lesion_recall_3d": rec,
        "lesion_f1_3d": f1,
    }


def evaluate_volume_3d(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    min_iou: float = 0.10,
) -> dict[str, float | int]:
    """Compute complete 3D patient-level clinical metrics: 3D Dice, HD95 (mm), and 3D Lesion-wise F1."""
    dice_3d = compute_dice_3d(pred_mask, gt_mask)
    hd95_mm = compute_hd95_mm(pred_mask, gt_mask, spacing_zyx_mm=spacing_zyx_mm)
    lesion = compute_lesion_wise_f1_3d(pred_mask, gt_mask, min_iou=min_iou)
    return {
        "dice_3d": dice_3d,
        "hd95_mm": hd95_mm,
        **lesion,
    }


def infer_dual_axis_25d_volume(
    volume_zyx: np.ndarray,
    roi_zyx: np.ndarray,
    slice_predict_fn: Callable[[np.ndarray, list[np.ndarray]], np.ndarray],
    *,
    coronal_weight: float = 0.35,
    tri_slice_smooth: bool = True,
) -> np.ndarray:
    """Lightweight 2.5D Dual-Axis (Axial + Coronal) volume inference using a frozen 2D slice predictor.

    Args:
        volume_zyx: 3D float32 MRI volume ``(Z, Y, X)``.
        roi_zyx: 3D boolean brain ROI mask ``(Z, Y, X)``.
        slice_predict_fn: Callable ``(imgs_2d, rois_2d) -> score_maps_2d`` of shape ``(N, H, W)``.
        coronal_weight: Fusion weight ``w_cor in [0, 1]`` for coronal plane (axial gets ``1 - w_cor``).
        tri_slice_smooth: Apply ``[0.2, 0.6, 0.2]`` 3-slice axial smoothing before dual-axis fusion.
    """
    vol = np.asarray(volume_zyx, dtype=np.float32)
    roi = np.asarray(roi_zyx, dtype=bool)
    if vol.shape != roi.shape or vol.ndim != 3:
        raise ValueError(f"Expected matching 3D shapes, got vol={vol.shape}, roi={roi.shape}")
    z_dim, y_dim, x_dim = vol.shape

    # 1. Axial pass: (Z, Y, X)
    axial_scores = np.zeros_like(vol, dtype=np.float32)
    ax_idx = [z for z in range(z_dim) if roi[z].any()]
    if ax_idx:
        ax_imgs = np.stack([vol[z] for z in ax_idx], axis=0)
        ax_rois = [roi[z] for z in ax_idx]
        ax_pred = np.asarray(slice_predict_fn(ax_imgs, ax_rois), dtype=np.float32)
        for k, z in enumerate(ax_idx):
            axial_scores[z] = np.where(roi[z], ax_pred[k], 0.0)

    if tri_slice_smooth and z_dim >= 3:
        smoothed = axial_scores.copy()
        smoothed[1:-1] = 0.2 * axial_scores[:-2] + 0.6 * axial_scores[1:-1] + 0.2 * axial_scores[2:]
        axial_scores = np.where(roi, smoothed, 0.0).astype(np.float32)

    w_cor = float(np.clip(coronal_weight, 0.0, 1.0))
    if w_cor <= 0.0:
        return axial_scores

    # 2. Coronal pass: slices along Y -> (Z, X)
    cor_scores = np.zeros_like(vol, dtype=np.float32)
    cor_idx = [y for y in range(y_dim) if roi[:, y, :].any()]
    if cor_idx:
        cor_imgs = np.stack([vol[:, y, :] for y in cor_idx], axis=0)
        cor_rois = [roi[:, y, :] for y in cor_idx]
        cor_pred = np.asarray(slice_predict_fn(cor_imgs, cor_rois), dtype=np.float32)
        for k, y in enumerate(cor_idx):
            cor_scores[:, y, :] = np.where(roi[:, y, :], cor_pred[k], 0.0)

    fused = (1.0 - w_cor) * axial_scores + w_cor * cor_scores
    return np.where(roi, np.nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)


def compute_dhash_64(img_2d: np.ndarray) -> str:
    """Compute a 64-bit difference hash (dHash) hex string for image-level duplicate screening."""
    arr = np.asarray(img_2d, dtype=np.float32)
    # Downsample cleanly to 8x9 via zoom
    zy, zx = 8.0 / max(arr.shape[0], 1), 9.0 / max(arr.shape[1], 1)
    small = ndimage.zoom(arr, (zy, zx), order=1)
    small = small[:8, :9]
    diff = small[:, 1:] > small[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.ravel())
    return f"{int(bits, 2):016x}"


def compute_pixel_sha256(img_2d: np.ndarray) -> str:
    """Exact quantized byte SHA256 for pixel-level duplicate detection."""
    q = np.clip(np.asarray(img_2d, dtype=np.float32), 0.0, 1.0)
    u8 = np.rint(q * 255.0).astype(np.uint8)
    return hashlib.sha256(u8.tobytes()).hexdigest()
