"""CPU unit tests for deterministic physical MRI degradations and hashing."""
from __future__ import annotations

import numpy as np

from ig_align.deterministic_degradation import apply_deterministic_condition


def test_deterministic_rician_reproducible_and_distinct_per_seed() -> None:
    yy, xx = np.ogrid[:48, :48]
    roi = (yy - 24) ** 2 + (xx - 24) ** 2 <= 16**2
    img = np.zeros((48, 48), dtype=np.float32)
    img[roi] = 0.55
    split = {
        "imgs": np.stack([img, img], axis=0),
        "rois": [roi, roi],
        "rows": [{"patient_id": "P01", "slice_id": "P01_0"}, {"patient_id": "P01", "slice_id": "P01_1"}],
    }
    cond = {"name": "rician_level_3", "kind": "rician", "level": 3}
    out_a, _, sha_a = apply_deterministic_condition(split, cond, seed=521809)
    out_b, _, sha_b = apply_deterministic_condition(split, cond, seed=521809)
    out_c, _, sha_c = apply_deterministic_condition(split, cond, seed=700307)
    assert sha_a == sha_b
    assert np.array_equal(out_a, out_b)
    assert sha_a != sha_c
