"""Physics-grounded 2D MRI k-space degradation simulator (Stage 3 — MICCAI/Q1).

Implements four deterministic, seed-reproducible 2D MRI degradations in the
frequency (k-space) domain using unitary 2D FFT (`norm="ortho"`):
  1. `kspace_rician`: Complex Gaussian noise in k-space -> magnitude reconstruction
     (exact physical Rician noise model).
  2. `kspace_motion`: Phase-encoding (`ky`) line phase shifts simulating rigid
     patient motion ghosting along the phase-encoding axis while preserving the
     central DC k-space core (mask geometry invariant).
  3. `kspace_truncation_blur`: Smooth Fermi-tapered radial k-space truncation
     simulating low-resolution acquisition blur and realistic Gibbs ringing.
  4. `kspace_bias_field`: Smooth multiplicative 2D low-order polynomial B1
     inhomogeneity field applied over the foreground brain ROI.

CPU-only (NumPy only; zero PyTorch/CUDA dependency).
"""
from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np

from ig_align.roi import extract_brain_roi_mask

KSpaceDegradationKind = Literal[
    "clean",
    "kspace_rician",
    "kspace_motion",
    "kspace_truncation_blur",
    "kspace_bias_field",
]

# Severity presets calibrated to match mild / moderate / severe clinical MRI artifacts.
KSPACE_RICIAN_SIGMA_FRAC: dict[int, float] = {1: 0.03, 2: 0.07, 3: 0.13}
KSPACE_MOTION_SPECS: dict[int, tuple[float, float, float]] = {
    # (corrupted_ky_fraction, max_shift_px, dc_keep_fraction)
    1: (0.15, 2.0, 0.16),
    2: (0.30, 4.5, 0.12),
    3: (0.45, 7.5, 0.08),
}
KSPACE_TRUNCATION_SPECS: dict[int, tuple[float, float]] = {
    # (cutoff_radius_fraction, fermi_transition_width)
    1: (0.65, 0.08),
    2: (0.45, 0.06),
    3: (0.30, 0.05),
}
KSPACE_BIAS_STRENGTH: dict[int, float] = {1: 0.15, 2: 0.30, 3: 0.45}


def _slice_rng(seed: int, slice_id: str, kind: str, level: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{slice_id}:{kind}:{level}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little", signed=False)
    return np.random.default_rng(seed_int)


def _validate_level(level: int) -> None:
    if level not in (1, 2, 3):
        raise ValueError(f"Degradation level must be in {{1, 2, 3}}, got {level}")


def apply_kspace_rician(
    image: np.ndarray,
    level: int,
    rng: np.random.Generator,
    preserve_background_zero: bool = True,
) -> np.ndarray:
    """Add complex Gaussian noise in unitary 2D k-space and reconstruct magnitude."""
    _validate_level(level)
    img = np.asarray(image, dtype=np.float32)
    fg = extract_brain_roi_mask(img, foreground_thr_01=0.0)
    scale = float(np.percentile(img[fg], 99)) if fg.any() else 1.0
    sigma = KSPACE_RICIAN_SIGMA_FRAC[level] * max(scale, 1e-6)

    kspace = np.fft.fft2(img, norm="ortho")
    noise_re = rng.normal(0.0, sigma, size=kspace.shape)
    noise_im = rng.normal(0.0, sigma, size=kspace.shape)
    noisy_kspace = kspace + (noise_re + 1j * noise_im)
    recon = np.abs(np.fft.ifft2(noisy_kspace, norm="ortho")).astype(np.float32)
    if preserve_background_zero:
        recon = np.where(fg, recon, 0.0).astype(np.float32)
    return recon


def apply_kspace_motion(
    image: np.ndarray,
    level: int,
    rng: np.random.Generator,
    preserve_background_zero: bool = True,
) -> np.ndarray:
    """Simulate 2D phase-encoding (ky-line) rigid motion phase corruption in k-space."""
    _validate_level(level)
    img = np.asarray(image, dtype=np.float32)
    fg = extract_brain_roi_mask(img, foreground_thr_01=0.0)
    h, w = img.shape
    frac, max_shift, dc_frac = KSPACE_MOTION_SPECS[level]

    kspace = np.fft.fftshift(np.fft.fft2(img, norm="ortho"))
    ky_freqs = np.fft.fftshift(np.fft.fftfreq(h))
    kx_freqs = np.fft.fftshift(np.fft.fftfreq(w))

    center = h // 2
    dc_half = max(1, int(round(h * dc_frac / 2.0)))
    eligible_lines = np.array(
        [y for y in range(h) if abs(y - center) > dc_half], dtype=np.int64
    )
    n_corrupt = max(1, int(round(len(eligible_lines) * frac)))
    corrupt_lines = rng.choice(eligible_lines, size=n_corrupt, replace=False)

    corrupted = kspace.copy()
    for y in corrupt_lines:
        dy = float(rng.uniform(-max_shift, max_shift))
        dx = float(rng.uniform(-max_shift, max_shift))
        phase = -2.0 * np.pi * (ky_freqs[y] * dy + kx_freqs * dx)
        corrupted[y, :] *= np.exp(1j * phase)

    recon = np.abs(np.fft.ifft2(np.fft.ifftshift(corrupted), norm="ortho")).astype(np.float32)
    if preserve_background_zero:
        recon = np.where(fg, recon, 0.0).astype(np.float32)
    return recon


def apply_kspace_truncation_blur(
    image: np.ndarray,
    level: int,
    preserve_background_zero: bool = True,
) -> np.ndarray:
    """Apply smooth Fermi-tapered radial k-space truncation (partial-volume blur + Gibbs)."""
    _validate_level(level)
    img = np.asarray(image, dtype=np.float32)
    fg = extract_brain_roi_mask(img, foreground_thr_01=0.0)
    h, w = img.shape
    cutoff, width = KSPACE_TRUNCATION_SPECS[level]

    ky = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    kx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(ky, kx, indexing="ij")
    radius = np.sqrt(yy * yy + xx * xx)
    fermi = 1.0 / (1.0 + np.exp((radius - cutoff) / max(width, 1e-4)))

    kspace = np.fft.fftshift(np.fft.fft2(img, norm="ortho"))
    recon = np.abs(np.fft.ifft2(np.fft.ifftshift(kspace * fermi), norm="ortho")).astype(np.float32)
    if preserve_background_zero:
        recon = np.where(fg, recon, 0.0).astype(np.float32)
    return recon


def apply_kspace_bias_field(
    image: np.ndarray,
    level: int,
    rng: np.random.Generator,
    preserve_background_zero: bool = True,
) -> np.ndarray:
    """Apply smooth 2nd-order polynomial B1+ inhomogeneity field over the foreground ROI."""
    _validate_level(level)
    img = np.asarray(image, dtype=np.float32)
    fg = extract_brain_roi_mask(img, foreground_thr_01=0.0)
    h, w = img.shape
    strength = KSPACE_BIAS_STRENGTH[level]

    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    coeffs = rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
    poly = (
        coeffs[0] * xx
        + coeffs[1] * yy
        + coeffs[2] * (xx * xx - 0.5)
        + coeffs[3] * (yy * yy - 0.5)
        + coeffs[4] * (xx * yy)
    )
    max_abs = float(np.max(np.abs(poly))) or 1.0
    field = np.exp(strength * (poly / max_abs)).astype(np.float32)
    out = (img * field).astype(np.float32)
    if preserve_background_zero:
        out = np.where(fg, out, 0.0).astype(np.float32)
    return out


def apply_kspace_degradation(
    image: np.ndarray,
    kind: KSpaceDegradationKind,
    level: int,
    seed: int,
    slice_id: str,
    clip_range: tuple[float, float] | None = (0.0, 1.0),
    preserve_background_zero: bool = True,
) -> np.ndarray:
    """Apply a deterministic 2D k-space MRI degradation to a float32 axial slice."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D slice array, got shape {img.shape}")
    if kind == "clean" or level == 0:
        return img.copy()

    rng = _slice_rng(seed, slice_id, kind, level)
    if kind == "kspace_rician":
        out = apply_kspace_rician(img, level, rng, preserve_background_zero)
    elif kind == "kspace_motion":
        out = apply_kspace_motion(img, level, rng, preserve_background_zero)
    elif kind == "kspace_truncation_blur":
        out = apply_kspace_truncation_blur(img, level, preserve_background_zero)
    elif kind == "kspace_bias_field":
        out = apply_kspace_bias_field(img, level, rng, preserve_background_zero)
    else:
        raise ValueError(f"Unsupported k-space degradation kind: {kind}")

    if clip_range is not None:
        out = np.clip(out, float(clip_range[0]), float(clip_range[1])).astype(np.float32)
    return out
