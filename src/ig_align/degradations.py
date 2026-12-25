"""Deterministic MRI-inspired 2D image and k-space degradations."""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage

from ig_align.kspace import apply_kspace_degradation

DEGRADATION_LEVELS: dict[str, dict[int, float]] = {
    "rician": {1: 0.03, 2: 0.06, 3: 0.10},
    "blur": {1: 0.6, 2: 1.0, 3: 1.5},
    "bias": {1: 0.15, 2: 0.30, 3: 0.45},
    "motion": {1: 3, 2: 5, 3: 7},
    # Unseen High-Frequency OOD degradations (0% in training)
    "poisson_gaussian": {1: 0.025, 2: 0.055, 3: 0.095},
    "speckle": {1: 0.05, 2: 0.12, 3: 0.22},
    # Physics-valid Retinal Fundus (LAG RGB) corruptions
    "fundus_sensor_noise": {1: 0.025, 2: 0.055, 3: 0.095},
    "fundus_defocus_blur": {1: 0.8, 2: 1.6, 3: 2.6},
    "fundus_uneven_illumination": {1: 0.20, 2: 0.38, 3: 0.55},
    "fundus_jpeg": {1: 45, 2: 20, 3: 10},
    # Physics-valid Chest X-ray (RSNA) corruptions
    "xray_poisson": {1: 250.0, 2: 90.0, 3: 35.0},
    "xray_exposure_shift": {1: 0.15, 2: 0.30, 3: 0.48},
    "xray_scatter_blur": {1: 0.7, 2: 1.3, 3: 2.0},
}


def _slice_rng(seed: int, slice_id: str, kind: str, level: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{slice_id}:{kind}:{level}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _motion_kernel(length: int, angle_rad: float) -> np.ndarray:
    size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    for t in np.linspace(-center, center, size * 4):
        r = int(round(center + t * sin_a))
        c = int(round(center + t * cos_a))
        if 0 <= r < size and 0 <= c < size:
            kernel[r, c] = 1.0
    total = kernel.sum()
    return kernel / total if total > 0 else np.ones((1, 1), dtype=np.float32)


def apply_degradation(
    image_01: np.ndarray,
    kind: str,
    level: int,
    seed: int,
    slice_id: str,
) -> np.ndarray:
    """Apply a deterministic degradation to a [0, 1] float32 2D FLAIR slice."""
    if kind == "clean" or int(level) == 0:
        return np.asarray(image_01, dtype=np.float32).copy()
    if kind.startswith("kspace_"):
        return apply_kspace_degradation(
            image_01,
            kind=kind,  # type: ignore[arg-type]
            level=level,
            seed=seed,
            slice_id=slice_id,
            clip_range=(0.0, 1.0),
            preserve_background_zero=True,
        )
    if kind not in DEGRADATION_LEVELS:
        raise ValueError(f"Unknown degradation kind: {kind}")
    if level not in DEGRADATION_LEVELS[kind]:
        raise ValueError(f"Unknown level {level} for {kind}")

    img = np.asarray(image_01, dtype=np.float32)
    param = DEGRADATION_LEVELS[kind][level]
    rng = _slice_rng(seed, slice_id, kind, level)

    if kind == "rician":
        n1 = rng.normal(0.0, param, size=img.shape).astype(np.float32)
        n2 = rng.normal(0.0, param, size=img.shape).astype(np.float32)
        out = np.sqrt((img + n1) ** 2 + n2 ** 2)
    elif kind == "blur":
        out = ndimage.gaussian_filter(img, sigma=float(param))
    elif kind == "bias":
        h, w = img.shape
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
        phase_x = float(rng.uniform(0, 2 * np.pi))
        phase_y = float(rng.uniform(0, 2 * np.pi))
        field = 1.0 + float(param) * 0.5 * (
            np.sin(np.pi * xx + phase_x) + np.cos(np.pi * yy + phase_y)
        )
        out = img * field.astype(np.float32)
    elif kind == "motion":
        angle = float(rng.uniform(0.0, np.pi))
        kernel = _motion_kernel(int(param), angle)
        out = ndimage.convolve(img, kernel, mode="nearest")
    elif kind == "poisson_gaussian":
        # Unseen mixed shot (Poisson) + readout (Gaussian) noise
        peak = {1: 180.0, 2: 70.0, 3: 30.0}[int(level)]
        lam = np.clip(img, 0.0, 1.0) * peak
        shot = rng.poisson(lam).astype(np.float32) / peak
        readout = rng.normal(0.0, float(param) * 0.5, size=img.shape).astype(np.float32)
        out = shot + readout
    elif kind == "speckle":
        # Unseen multiplicative speckle noise: I * (1 + N(0, sigma^2))
        mult = rng.normal(0.0, float(param), size=img.shape).astype(np.float32)
        out = img + img * mult
    elif kind == "fundus_sensor_noise":
        # Optical RGB camera shot + readout noise (supports both (H,W) and (H,W,3))
        peak = {1: 180.0, 2: 70.0, 3: 30.0}[int(level)]
        lam = np.clip(img, 0.0, 1.0) * peak
        shot = rng.poisson(lam).astype(np.float32) / peak
        readout = rng.normal(0.0, float(param) * 0.5, size=img.shape).astype(np.float32)
        out = shot + readout
    elif kind == "fundus_defocus_blur":
        if img.ndim == 3:
            out = np.stack(
                [ndimage.gaussian_filter(img[..., c], sigma=float(param)) for c in range(img.shape[2])],
                axis=-1,
            ).astype(np.float32)
        else:
            out = ndimage.gaussian_filter(img, sigma=float(param))
    elif kind == "fundus_uneven_illumination":
        h, w = img.shape[:2]
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
        cx = float(rng.uniform(-0.4, 0.4))
        cy = float(rng.uniform(-0.4, 0.4))
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        field = np.clip(1.0 - float(param) * 0.65 * r2, 0.25, 1.35).astype(np.float32)
        out = img * (field[..., None] if img.ndim == 3 else field)
    elif kind == "fundus_jpeg":
        import io
        from PIL import Image

        u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        pil_im = Image.fromarray(u8)
        buf = io.BytesIO()
        pil_im.save(buf, format="JPEG", quality=int(param))
        buf.seek(0)
        out = np.asarray(Image.open(buf), dtype=np.float32) / 255.0
    elif kind == "xray_poisson":
        # Quantum X-ray Poisson shot noise parameterized by photon count scale
        peak = float(param)
        lam = np.clip(img, 0.0, 1.0) * peak
        out = rng.poisson(lam).astype(np.float32) / peak
    elif kind == "xray_exposure_shift":
        # Radiographic exposure gamma + mild additive scatter offset
        sign = 1.0 if float(rng.uniform()) >= 0.5 else -1.0
        gamma = float(np.exp(sign * float(param)))
        offset = float(rng.uniform(-0.05, 0.05)) * float(level) / 3.0
        out = np.power(np.clip(img, 1e-6, 1.0), gamma) + offset
    elif kind == "xray_scatter_blur":
        peak = {1: 250.0, 2: 110.0, 3: 50.0}[int(level)]
        blurred = ndimage.gaussian_filter(img, sigma=float(param))
        lam = np.clip(blurred, 0.0, 1.0) * peak
        out = rng.poisson(lam).astype(np.float32) / peak
    else:
        raise ValueError(f"Unsupported degradation: {kind}")

    return np.clip(out, 0.0, 1.0).astype(np.float32)
