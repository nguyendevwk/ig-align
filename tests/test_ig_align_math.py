"""CPU unit tests for IG-Align wavelet noise estimator & ROI utilities."""
from __future__ import annotations

import numpy as np

from ig_align.roi import extract_brain_roi_mask
from ig_align.wavelet_align import CleanNoiseFloorCalibrator, estimate_hh1_sigma, estimate_nlf_params_2d


def test_brain_roi_excludes_outer_black_background() -> None:
    img = np.zeros((64, 64), dtype=np.float32)
    yy, xx = np.ogrid[:64, :64]
    circle = (yy - 32) ** 2 + (xx - 32) ** 2 <= 18**2
    img[circle] = 0.6
    roi = extract_brain_roi_mask(img, foreground_thr_01=0.0)
    assert roi.dtype == np.bool_
    assert int(roi.sum()) == int(circle.sum())
    assert not roi[0, 0]


def test_hh1_sigma_increases_monotonically_with_noise() -> None:
    rng = np.random.default_rng(521809)
    base = np.zeros((128, 128), dtype=np.float32)
    yy, xx = np.ogrid[:128, :128]
    roi = (yy - 64) ** 2 + (xx - 64) ** 2 <= 44**2
    base[roi] = 0.5
    noisy_lo = np.clip(base + rng.normal(0.0, 0.02, base.shape).astype(np.float32), 0.0, 1.0)
    noisy_hi = np.clip(base + rng.normal(0.0, 0.08, base.shape).astype(np.float32), 0.0, 1.0)
    s_lo = estimate_hh1_sigma(noisy_lo, roi)
    s_hi = estimate_hh1_sigma(noisy_hi, roi)
    assert s_hi > s_lo * 2.5


def test_clean_noise_floor_calibrator_fits_q98() -> None:
    rng = np.random.default_rng(521809)
    imgs, rois = [], []
    yy, xx = np.ogrid[:64, :64]
    roi = (yy - 32) ** 2 + (xx - 32) ** 2 <= 22**2
    for _ in range(10):
        im = np.zeros((64, 64), dtype=np.float32)
        im[roi] = np.clip(0.5 + rng.normal(0.0, 0.01, roi.sum()), 0.0, 1.0)
        imgs.append(im)
        rois.append(roi)
    cal = CleanNoiseFloorCalibrator(clean_quantile=0.98).fit(np.stack(imgs), rois)
    assert cal.sigma_clean_floor > 0.0
    a, b, sig = estimate_nlf_params_2d(imgs[0], rois[0], cal.sigma_clean_med, cal.sigma_clean_floor)
    assert np.isfinite(a) and np.isfinite(b) and np.isfinite(sig)
