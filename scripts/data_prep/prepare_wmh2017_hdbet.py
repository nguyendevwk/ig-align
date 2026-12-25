#!/usr/bin/env python3
"""Standard skull-stripped, upright-oriented, aspect-preserving preparation for MICCAI WMH 2017
using official HD-BET (Isensee et al., Human Brain Mapping 2019) on FLAIR NIfTI volumes.

Zero label leakage: HD-BET only sees raw FLAIR.nii.gz.
Steps per patient:
  1. Run HD-BET on FLAIR.nii.gz -> binary brain mask (no skull/scalp/eyes).
  2. Robust brain-only intensity normalization: clip(vol / p99.5(vol[brain]), 0, 1) * brain_mask.
  3. Rotate axial slice np.rot90(..., k=1) to match BraTS2021 / UCSF-PDGM upright orientation
     (interhemispheric fissure vertical, anterior/frontal pole up).
  4. Zero-pad symmetrically to square (preserving 1:1 physical aspect ratio; e.g. 256x132 -> 256x256).
  5. Record exact voxel spacing, true area in mm^2, and binary WMH mask (label == 1 only).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image


def _pad_to_square(arr: np.ndarray, pad_val: float = 0.0) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == w:
        return arr
    side = max(h, w)
    out = np.full((side, side), pad_val, dtype=arr.dtype)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = arr
    return out


def _run_hdbet_volume(flair_path: Path, brain_out: Path, device: str = "0") -> Path:
    mask_out = brain_out.parent / (brain_out.name.replace(".nii.gz", "") + "_bet.nii.gz")
    if mask_out.exists() and mask_out.stat().st_size > 0:
        return mask_out
    # Compatible with both hd-bet v1 (-mode fast -tta 0) and v2 (--disable_tta)
    cmds = [
        ["hd-bet", "-i", str(flair_path), "-o", str(brain_out), "-device", device, "--save_bet_mask", "--disable_tta"],
        ["hd-bet", "-i", str(flair_path), "-o", str(brain_out), "-device", device, "-mode", "fast", "-tta", "0"],
    ]
    last_err = ""
    for cmd in cmds:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode == 0:
            # Find produced mask file
            for cand in (
                brain_out.parent / (brain_out.name.replace(".nii.gz", "") + "_bet.nii.gz"),
                brain_out.parent / (brain_out.name.replace(".nii.gz", "") + "_mask.nii.gz"),
                brain_out,
            ):
                if cand.exists() and cand.stat().st_size > 0:
                    return cand
        last_err = r.stdout[-800:]
    raise RuntimeError(f"HD-BET failed on {flair_path}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-nifti-dir", type=Path, default=Path("data/sources/wmh2017_nifti_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/prepared_wmh2017_hdbet_upright_v1"))
    ap.add_argument("--input-size", type=int, default=208)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--disable-tta", action="store_true", default=True)
    ap.add_argument("--min-brain-ratio", type=float, default=0.05)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    out_slices = args.out_dir / "slices"
    out_bet = args.out_dir / "hdbet_masks"
    out_slices.mkdir(parents=True, exist_ok=True)
    out_bet.mkdir(parents=True, exist_ok=True)

    pdirs = sorted(p for p in args.cache_nifti_dir.iterdir() if p.is_dir() and (p / "FLAIR.nii.gz").exists() and (p / "wmh.nii.gz").exists())
    pdirs = pdirs[args.shard_idx :: args.num_shards]
    print(f"[wmh-hdbet] shard {args.shard_idx}/{args.num_shards}: {len(pdirs)} patients on device={args.device}", flush=True)

    # Resolve HD-BET device flag (hd-bet v2 accepts 'cuda' or 'cpu'; v1 accepts '0' or 'cpu')
    t0 = time.perf_counter()
    for idx, pdir in enumerate(pdirs, 1):
        pid = pdir.name
        flair_path = pdir / "FLAIR.nii.gz"
        mask_path = pdir / "wmh.nii.gz"
        brain_out = out_bet / f"{pid}_brain.nii.gz"
        meta_p = out_bet / f"{pid}_done.json"
        if meta_p.exists():
            continue

        # Run hd-bet CLI
        bet_mask_file = _run_hdbet_volume(flair_path, brain_out, device=("cuda" if args.device != "cpu" else "cpu"))
        flair_nii = nib.load(str(flair_path))
        wmh_nii = nib.load(str(mask_path))
        bet_nii = nib.load(str(bet_mask_file))

        flair_vol = np.asarray(flair_nii.dataobj, dtype=np.float32)
        wmh_vol = np.asarray(wmh_nii.dataobj, dtype=np.int16)
        bet_vol = np.asarray(bet_nii.dataobj, dtype=np.float32) > 0
        if bet_vol.shape != flair_vol.shape:
            raise ValueError(f"BET shape mismatch for {pid}: {bet_vol.shape} vs {flair_vol.shape}")

        zooms = flair_nii.header.get_zooms()
        dx_mm, dy_mm, dz_mm = float(zooms[0]), float(zooms[1]), float(zooms[2])
        pos_vox = flair_vol[bet_vol & (flair_vol > 0)]
        p995 = float(np.percentile(pos_vox, 99.5)) if pos_vox.size > 0 else 1.0
        vol_norm = np.where(bet_vol, np.clip(flair_vol / max(p995, 1e-6), 0.0, 1.0), 0.0).astype(np.float32)

        # Keep slices with meaningful brain area
        n_saved = 0
        n_pos = 0
        side_orig = max(flair_vol.shape[0], flair_vol.shape[1])
        pix_area_208 = (dx_mm * dy_mm) * ((side_orig / args.input_size) ** 2)
        for z in range(flair_vol.shape[2]):
            br_z = np.rot90(bet_vol[:, :, z], k=1)
            if float(br_z.mean()) < args.min_brain_ratio:
                continue
            im_z = np.rot90(vol_norm[:, :, z], k=1)
            mk_z = np.rot90((wmh_vol[:, :, z] == 1).astype(np.uint8), k=1)
            im_sq = _pad_to_square(im_z, 0.0)
            mk_sq = _pad_to_square(mk_z, 0)
            # Bilinear resize image, nearest resize binary mask -> exact 208x208 aspect-preserving
            im_208 = np.clip(
                np.asarray(Image.fromarray(im_sq, mode="F").resize((args.input_size, args.input_size), Image.BILINEAR), dtype=np.float32),
                0.0, 1.0,
            )
            mk_208 = (
                np.asarray(Image.fromarray(mk_sq * 255, mode="L").resize((args.input_size, args.input_size), Image.NEAREST), dtype=np.uint8) > 127
            ).astype(np.uint8)
            sid = f"{pid}_z{z:03d}"
            np.savez_compressed(
                out_slices / f"{sid}.npz",
                image=im_208,
                mask=mk_208,
                pixel_area_mm2=np.float32(pix_area_208),
            )
            n_saved += 1
            if mk_208.any():
                n_pos += 1

        meta_p.write_text(json.dumps({
            "patient_id": pid,
            "dx_mm": round(dx_mm, 4),
            "dy_mm": round(dy_mm, 4),
            "dz_mm": round(dz_mm, 4),
            "pixel_area_mm2_208": round(pix_area_208, 4),
            "brain_voxels": int(bet_vol.sum()),
            "wmh_voxels_raw": int((wmh_vol == 1).sum()),
            "wmh_vol_mm3_raw": round(float((wmh_vol == 1).sum()) * dx_mm * dy_mm * dz_mm, 2),
            "n_slices": n_saved,
            "n_pos_slices": n_pos,
        }, indent=2))
        if idx % 5 == 0 or idx == len(pdirs):
            print(f"[wmh-hdbet] shard {args.shard_idx} [{idx}/{len(pdirs)}] {pid}: {n_saved} sl ({n_pos} pos) elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
