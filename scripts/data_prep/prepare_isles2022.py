#!/usr/bin/env python3
"""Prepare ISLES 2022 FLAIR (Ischemic Stroke) 2D axial slices from official Zenodo 7153326 BIDS NIfTI."""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np


def _find_isles_pairs(root: Path, max_patients: int = 40) -> list[tuple[str, Path, Path]]:
    flair_files = sorted(root.rglob("*FLAIR*.nii.gz"))
    if not flair_files:
        flair_files = sorted(root.rglob("*flair*.nii.gz"))
    mask_files = sorted(root.rglob("*msk*.nii.gz"))

    mask_by_sub: dict[str, Path] = {}
    for mp in mask_files:
        m = re.search(r"(sub-strokecase\d+)", str(mp))
        if m:
            mask_by_sub[m.group(1)] = mp

    pairs: list[tuple[str, Path, Path]] = []
    for fp in flair_files:
        m = re.search(r"(sub-strokecase\d+)", str(fp))
        if not m:
            continue
        sub = m.group(1)
        if sub in mask_by_sub:
            pairs.append((sub, fp, mask_by_sub[sub]))

    pairs.sort(key=lambda x: x[0])
    if max_patients > 0:
        pairs = pairs[:max_patients]
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ISLES 2022 FLAIR 2D axial slices.")
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--extract-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-patients", type=int, default=40)
    parser.add_argument("--target-size", type=int, default=208)
    args = parser.parse_args()

    if not args.extract_dir.exists() or not any(args.extract_dir.rglob("*.nii.gz")):
        args.extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_path, "r") as zf:
            # Extract only FLAIR and msk files to save disk & time
            members = [
                n for n in zf.namelist()
                if n.endswith(".nii.gz") and ("flair" in n.lower() or "msk" in n.lower())
            ]
            for m in members:
                zf.extract(m, args.extract_dir)
        print(f"[isles] Extracted {len(members)} FLAIR/mask NIfTI files to {args.extract_dir}")

    pairs = _find_isles_pairs(args.extract_dir, max_patients=int(args.max_patients))
    if not pairs:
        raise RuntimeError(f"No matched FLAIR/mask pairs found in {args.extract_dir}")

    slices_dir = args.out_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)
    total_slices = 0
    pos_slices = 0

    for sub, fpath, mpath in pairs:
        f_nii = nib.as_closest_canonical(nib.load(str(fpath)))
        m_nii = nib.as_closest_canonical(nib.load(str(mpath)))
        if f_nii.shape[:3] != m_nii.shape[:3]:
            from nibabel.processing import resample_from_to

            f_nii = resample_from_to(f_nii, m_nii, order=1)
        f_vol = np.asarray(f_nii.get_fdata(), dtype=np.float32)
        m_vol = np.asarray(m_nii.get_fdata(), dtype=np.float32)
        zooms = m_nii.header.get_zooms()
        area_mm2 = float(zooms[0]) * float(zooms[1])

        pos_vox = f_vol[f_vol > 0]
        p995 = float(np.percentile(pos_vox, 99.5)) if pos_vox.size > 0 else 1.0
        scale = p995 if p995 > 1e-6 else 1.0

        for z in range(f_vol.shape[2]):
            im = f_vol[:, :, z]
            if float((im > 0).mean()) < 0.05:
                continue
            mk = (m_vol[:, :, z] > 0).astype(np.uint8)
            im_norm = np.clip(im / scale, 0.0, 1.0).astype(np.float32)
            oh, ow = im_norm.shape[:2]
            ts = int(args.target_size)
            if (oh, ow) != (ts, ts):
                im_norm = cv2.resize(im_norm, (ts, ts), interpolation=cv2.INTER_LINEAR)
                mk = cv2.resize(mk, (ts, ts), interpolation=cv2.INTER_NEAREST)
                area = area_mm2 * (oh / ts) * (ow / ts)
            else:
                area = area_mm2
            if mk.any():
                pos_slices += 1
            total_slices += 1
            np.savez_compressed(
                slices_dir / f"{sub}_z{z:03d}.npz",
                image=im_norm,
                mask=mk,
                pixel_area_mm2=np.float32(area),
            )

    print(f"[isles] Prepared {len(pairs)} patients, {total_slices} slices ({pos_slices} positive) in {slices_dir}")


if __name__ == "__main__":
    main()
