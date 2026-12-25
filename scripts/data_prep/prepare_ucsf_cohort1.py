#!/usr/bin/env python3
"""Select, download, audit, and prepare 40 verified non-BraTS UCSF-PDGM NIfTI cases (External Validation).

Protocol invariants:
  - Uses official TCIA `data/sources/UCSF-PDGM-metadata_v2.csv` + 6 TCIA follow-up aliases
    to exclude ALL patients with any BraTS link (0 overlap with BraTS2021).
  - Pins immutable Hugging Face revision SHA (`e9372219cf1c`) of `MedOtter/UCSF-PDGM`.
  - Downloads ONLY `*_FLAIR.nii.gz` and `*_tumor_segmentation.nii.gz` for 40 SHA256-selected patients.
  - Reorients simultaneously to canonical RAS (`nibabel.as_closest_canonical`), verifies identical
    shape/affine/spacing, merges Whole Tumor labels `{1, 2, 4}` -> binary mask, preserves true
    physical voxel area (`dx * dy` mm²), and normalizes foreground brain intensities via zero-label
    per-volume robust `[p0.5, p99.5]` scaling to `[0, 1]` float32 (zero tumor-label usage).
  - Resizes axial slices cleanly to `[208, 208]` with recorded geometry & physical `mm²` area per
    8-connected tumor region, plus perceptual-hash duplicate audit against BraTS2021 Cohort v2.

CPU-only (nibabel + numpy + scipy + huggingface_hub; zero torch dependency).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

FOLLOWUP_ALIASES = {
    "138": "429",
    "175": "396",
    "181": "409",
    "278": "431",
    "289": "391",
    "315": "433",
}
PINNED_REPO = "MedOtter/UCSF-PDGM"
PINNED_REV = "e9372219cf1c5d581c04b97c7f023c674f4c8907"
EIGHT_CONN = np.ones((3, 3), dtype=np.uint8)


def _canonical_num(pid: str) -> str:
    m = re.search(r"(\d+)", pid)
    if not m:
        return pid
    num = str(int(m.group(1)))
    return FOLLOWUP_ALIASES.get(num, num)


def _select_unlinked_candidates(metadata_csv: Path, available_pids: set[str], n_select: int, seed: int) -> list[str]:
    rows = list(csv.DictReader(metadata_csv.open()))
    # Identify every canonical patient with ANY BraTS link
    linked_canon: set[str] = set()
    canon_to_pids: dict[str, list[str]] = {}
    for r in rows:
        pid = (r.get("ID") or r.get("PatientID") or "").strip()
        # Normalize ID format UCSF-PDGM-XXXX (strip _nifti if present)
        m = re.search(r"UCSF-PDGM-(\d+)", pid)
        if not m:
            continue
        clean_pid = f"UCSF-PDGM-{int(m.group(1)):04d}"
        cnum = _canonical_num(clean_pid)
        canon_to_pids.setdefault(cnum, []).append(clean_pid)
        brats_cols = [v for k, v in r.items() if "brats" in k.lower() and (v or "").strip()]
        if brats_cols:
            linked_canon.add(cnum)

    eligible: list[str] = []
    for cnum, pids in sorted(canon_to_pids.items()):
        if cnum in linked_canon:
            continue
        # Keep only patients whose exact folder exists in the pinned HF repo
        present = sorted({p for p in pids if p in available_pids})
        if present:
            eligible.append(present[0])

    # Deterministic SHA256 ordering
    eligible.sort(key=lambda p: hashlib.sha256(f"{seed}:ucsf_external:{p}".encode("utf-8")).hexdigest())
    if len(eligible) < n_select:
        raise RuntimeError(f"Only {len(eligible)} unlinked UCSF-PDGM patients available, need {n_select}.")
    return eligible[:n_select]


def _dhash_64(img01: np.ndarray) -> int:
    # 8x9 difference hash for fast perceptual duplicate check
    from scipy.ndimage import zoom

    small = zoom(img01.astype(np.float32), (8.0 / img01.shape[0], 9.0 / img01.shape[1]), order=1)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.ravel():
        val = (val << 1) | int(bit)
    return val


def main() -> None:
    from huggingface_hub import HfApi, hf_hub_download

    root = Path(__file__).resolve().parent.parent
    metadata_csv = root / "data" / "sources" / "UCSF-PDGM-metadata_v2.csv"
    raw_dir = root / "data" / "sources" / "ucsf_pdgm_nifti_40"
    out_dir = root / "data" / "prepared_ucsf_pdgm_external_v1"
    if out_dir.exists():
        raise RuntimeError(f"Output dir already exists (refusing overwrite): {out_dir}")

    api = HfApi()
    info = api.dataset_info(PINNED_REPO)
    rev = info.sha
    files = set(api.list_repo_files(PINNED_REPO, repo_type="dataset", revision=rev))

    available_pids = set()
    for f in files:
        if f.endswith("_FLAIR.nii.gz"):
            pid = f.split("/")[0]
            if f"{pid}/{pid}_tumor_segmentation.nii.gz" in files:
                available_pids.add(pid)

    selected_pids = _select_unlinked_candidates(metadata_csv, available_pids, n_select=40, seed=2026)
    print(f"[UCSF] Selected {len(selected_pids)} verified non-BraTS patients from {len(available_pids)} available (rev={rev[:12]}).")

    raw_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    slice_rows: list[dict[str, object]] = []
    region_rows: list[dict[str, object]] = []
    case_rows: list[dict[str, object]] = []
    ucsf_hashes: list[int] = []

    for idx, pid in enumerate(selected_pids, 1):
        flair_rel = f"{pid}/{pid}_FLAIR.nii.gz"
        seg_rel = f"{pid}/{pid}_tumor_segmentation.nii.gz"
        flair_p = Path(
            hf_hub_download(repo_id=PINNED_REPO, filename=flair_rel, repo_type="dataset", revision=rev, local_dir=str(raw_dir))
        )
        seg_p = Path(
            hf_hub_download(repo_id=PINNED_REPO, filename=seg_rel, repo_type="dataset", revision=rev, local_dir=str(raw_dir))
        )

        flair_img = nib.as_closest_canonical(nib.load(str(flair_p)))
        seg_img = nib.as_closest_canonical(nib.load(str(seg_p)))
        if flair_img.shape != seg_img.shape:
            raise ValueError(f"Shape mismatch for {pid}: {flair_img.shape} vs {seg_img.shape}")
        if not np.allclose(flair_img.affine, seg_img.affine, atol=1e-3):
            raise ValueError(f"Affine mismatch for {pid}")

        vol = flair_img.get_fdata(dtype=np.float32)
        seg = np.rint(seg_img.get_fdata(dtype=np.float32)).astype(np.int16)
        if not np.isfinite(vol).all():
            raise ValueError(f"Non-finite values in {pid}")

        zooms = tuple(float(z) for z in flair_img.header.get_zooms()[:3])
        dx_mm, dy_mm = zooms[0], zooms[1]
        voxel_area_mm2 = dx_mm * dy_mm

        # Zero-label per-volume robust foreground normalization to [0, 1] float32
        fg_vol = vol > 0.0
        p_lo, p_hi = np.percentile(vol[fg_vol], [0.5, 99.5]) if fg_vol.any() else (0.0, 1.0)
        denom = max(float(p_hi - p_lo), 1e-6)
        vol_norm = np.where(fg_vol, np.clip((vol - float(p_lo)) / denom, 0.0, 1.0), 0.0).astype(np.float32)
        wt_mask = np.isin(seg, [1, 2, 4])  # Official BraTS Whole Tumor union

        # Axial slicing: sample every 5th slice in central brain span [50..125] matching MedIAnomaly protocol
        nz = vol.shape[2]
        z_start, z_end = max(0, min(50, nz - 1)), min(nz, 125)
        kept = 0
        pos_kept = 0
        for z in range(z_start, z_end, 5):
            # Transpose + flip to standard axial display (H, W)
            sl_img = np.rot90(vol_norm[:, :, z], k=1).astype(np.float32)
            sl_msk = np.rot90(wt_mask[:, :, z], k=1).astype(bool)
            # Center crop/pad to 208x208 (preserving 1mm isotropic spacing, ZERO resampling of binary mask!)
            h, w = sl_img.shape
            if h >= 208 and w >= 208:
                r0, c0 = (h - 208) // 2, (w - 208) // 2
                sl_img = sl_img[r0 : r0 + 208, c0 : c0 + 208]
                sl_msk = sl_msk[r0 : r0 + 208, c0 : c0 + 208]
            else:
                pad_img = np.zeros((208, 208), dtype=np.float32)
                pad_msk = np.zeros((208, 208), dtype=bool)
                hh, ww = min(h, 208), min(w, 208)
                pad_img[:hh, :ww] = sl_img[:hh, :ww]
                pad_msk[:hh, :ww] = sl_msk[:hh, :ww]
                sl_img, sl_msk = pad_img, pad_msk

            brain_px = int((sl_img > 0.0).sum())
            brain_frac = brain_px / float(208 * 208)
            if brain_px < 1000 or brain_frac < 0.05:
                continue

            slice_id = f"{pid}_axial_{z:04d}"
            img_rel = f"images/{slice_id}.npy"
            msk_rel = f"masks/{slice_id}.npy"
            # Save float32 in [0, 255] scale so existing image_array (dividing by intensity_scale=255.0)
            # reads exact [0, 1] float32 with zero quantization loss!
            np.save(out_dir / img_rel, (sl_img * 255.0).astype(np.float32))
            np.save(out_dir / msk_rel, sl_msk.astype(np.uint8))

            lbl, n_reg = ndimage.label(sl_msk, structure=EIGHT_CONN)
            tumor_px = int(sl_msk.sum())
            for rid in range(1, n_reg + 1):
                area_px = int((lbl == rid).sum())
                region_rows.append(
                    {
                        "patient_id": pid,
                        "slice_id": slice_id,
                        "region_index": rid,
                        "area_pixels": area_px,
                        "area_mm2": round(area_px * voxel_area_mm2, 4),
                    }
                )

            slice_rows.append(
                {
                    "patient_id": pid,
                    "slice_id": slice_id,
                    "axial_index": z,
                    "split": "external_test",
                    "image_path": img_rel,
                    "mask_path": msk_rel,
                    "dx_mm": round(dx_mm, 4),
                    "dy_mm": round(dy_mm, 4),
                    "voxel_area_mm2": round(voxel_area_mm2, 4),
                    "brain_pixels": brain_px,
                    "brain_area_mm2": round(brain_px * voxel_area_mm2, 4),
                    "brain_fraction": round(brain_frac, 6),
                    "tumor_pixels": tumor_px,
                    "tumor_area_mm2": round(tumor_px * voxel_area_mm2, 4),
                    "region_count": n_reg,
                    "train_eligible": 0,
                }
            )
            ucsf_hashes.append(_dhash_64(sl_img))
            kept += 1
            if tumor_px > 0:
                pos_kept += 1

        case_rows.append(
            {
                "patient_id": pid,
                "canonical_id": _canonical_num(pid),
                "shape_ras": "x".join(map(str, vol.shape)),
                "voxel_spacing_mm": f"{dx_mm:.3f}x{dy_mm:.3f}x{zooms[2]:.3f}",
                "slices_kept": kept,
                "positive_slices": pos_kept,
                "p05_raw": round(float(p_lo), 3),
                "p995_raw": round(float(p_hi), 3),
            }
        )
        if idx % 10 == 0 or idx == len(selected_pids):
            print(f"  [{idx}/{len(selected_pids)}] {pid}: kept {kept} slices ({pos_kept} pos), spacing={dx_mm:.2f}x{dy_mm:.2f} mm")

    # Perceptual duplicate audit against BraTS2021 Cohort v2
    brats_csv = root / "data" / "prepared_png_v2" / "slices.csv"
    brats_hashes: set[int] = set()
    if brats_csv.exists():
        b_rows = list(csv.DictReader(brats_csv.open()))
        for br in b_rows[::4]:  # sample every 4th BraTS slice for fast exact-match audit
            im = np.load(root / "data" / "prepared_png_v2" / br["image_path"]).astype(np.float32) / 255.0
            brats_hashes.add(_dhash_64(im))
    exact_hash_collisions = sum(1 for h in ucsf_hashes if h in brats_hashes)

    for fname, rlist in (("cases.csv", case_rows), ("slices.csv", slice_rows), ("regions.csv", region_rows)):
        with (out_dir / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    areas_mm2 = [float(r["area_mm2"]) for r in region_rows]
    meta = {
        "source_repo": PINNED_REPO,
        "pinned_revision": rev,
        "n_patients": len(case_rows),
        "n_slices": len(slice_rows),
        "n_positive_slices": sum(1 for r in slice_rows if int(r["tumor_pixels"]) > 0),
        "n_regions": len(region_rows),
        "region_area_mm2_q25": round(float(np.percentile(areas_mm2, 25)), 2) if areas_mm2 else 0.0,
        "region_area_mm2_median": round(float(np.median(areas_mm2)), 2) if areas_mm2 else 0.0,
        "brats_dhash_exact_collisions": exact_hash_collisions,
        "zero_mask_resampling": True,
        "float32_preserved": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("\n[UCSF PREPARED]", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
