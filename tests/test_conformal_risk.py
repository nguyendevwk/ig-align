"""CPU unit tests for patient-level Split CRC and RCPS-WSR supermartingale bounds."""
from __future__ import annotations

import numpy as np

from ig_align.conformal import (
    compute_patient_loss_matrices,
    hoeffding_upper_confidence_bound,
    select_crc_threshold,
    select_rcps_threshold,
    wsr_upper_confidence_bound,
)


def _synthetic_patient_samples(seed: int = 521809) -> list[dict]:
    rng = np.random.default_rng(seed)
    samples = []
    for p in range(25):
        for s in range(3):
            roi = np.ones((32, 32), dtype=bool)
            mask = np.zeros((32, 32), dtype=bool)
            sc = rng.uniform(0.0, 1.5, size=(32, 32)).astype(np.float32)
            if s == 0:
                mask[10:18, 10:18] = True
                sc[mask] = rng.uniform(3.5, 5.0, size=int(mask.sum())).astype(np.float32)
            else:
                # occasional high healthy spike
                if p % 5 == 0 and s == 1:
                    sc[4:6, 4:6] = 4.0
            samples.append({
                "patient_id": f"P{p:03d}",
                "slice_id": f"P{p:03d}_s{s}",
                "roi": roi,
                "mask": mask,
                "score": sc,
            })
    return samples


def test_wsr_ucb_is_bounded_and_finite() -> None:
    vals = np.array([0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.1, 0.0, 0.2], dtype=np.float64)
    u_wsr = wsr_upper_confidence_bound(vals, delta=0.10)
    u_hoeff = hoeffding_upper_confidence_bound(vals, delta=0.10)
    assert float(vals.mean()) <= u_wsr <= 1.0
    assert float(vals.mean()) <= u_hoeff <= 1.0


def test_select_crc_and_rcps_thresholds_valid() -> None:
    samples = _synthetic_patient_samples()
    grid = np.linspace(0.5, 5.5, 80, dtype=np.float64)
    lm = compute_patient_loss_matrices(samples, grid, fp_cap_bound_b=1.0)
    crc = select_crc_threshold(lm["thresholds"], lm["l_fp_monotone"], alpha=0.25)
    rcps = select_rcps_threshold(lm["thresholds"], lm["l_fp_monotone"], alpha=0.25, delta=0.10, bound="wsr")
    assert np.isfinite(crc["threshold"])
    assert np.isfinite(rcps["threshold"])
    # PAC-bounded RCPS threshold is at least as conservative as empirical Split CRC
    assert rcps["threshold"] >= crc["threshold"] - 1e-6
