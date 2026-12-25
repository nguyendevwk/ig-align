"""Canonical brain foreground ROI extractor (strips exterior air pedestals via 4-corner flood-fill)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def extract_brain_roi_mask(image_01: np.ndarray, foreground_thr_01: float = 0.0) -> np.ndarray:
    """Extract brain foreground ROI, removing flat nonzero exterior-air pedestals via corner flood-fill.

    Some MedIAnomaly BraTS2021 test slices (28/561) store flat exterior background around 7-10/255
    instead of 0. Flood-fill from image borders removes connected exterior air while preserving
    zero-valued interior brain cavities.
    """
    img = np.asarray(image_01, dtype=np.float32)
    if img.ndim != 2 or img.size == 0:
        return img > float(foreground_thr_01)
    h, w = img.shape
    k = max(3, min(7, min(h, w) // 20))
    corners = np.concatenate(
        [
            img[:k, :k].ravel(),
            img[:k, -k:].ravel(),
            img[-k:, :k].ravel(),
            img[-k:, -k:].ravel(),
        ]
    )
    med_c = float(np.median(corners))
    std_c = float(np.std(corners))
    if std_c < 0.015 and 0.011 <= med_c <= 0.08:
        air_thr = max(float(foreground_thr_01), float(np.quantile(corners, 0.99)) + (1.5 / 255.0))
        candidate_air = img <= air_thr
        lbl_air, _ = ndimage.label(candidate_air)
        border_labels = np.unique(
            np.concatenate([lbl_air[0, :], lbl_air[-1, :], lbl_air[:, 0], lbl_air[:, -1]])
        )
        border_labels = border_labels[border_labels > 0]
        ext_air = np.isin(lbl_air, border_labels)
        return np.asarray(ndimage.binary_fill_holes(~ext_air), dtype=bool)
    return img > float(foreground_thr_01)
