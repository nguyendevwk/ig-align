#!/usr/bin/env python3
"""Prepare 60 strictly untouched non-BraTS UCSF-PDGM NIfTI patients (Fresh Lock n=60).

Uses the exact same RAS + Whole Tumor {1,2,4} + [p0.5, p99.5] + 208x208 (1.0x1.0 mm^2, zero mask
resampling) protocol as `scripts/prepare_external_ucsf_pdgm.py`, while explicitly excluding ALL 40
patients in `data/prepared_ucsf_pdgm_external_v1/cases.csv` and ALL BraTS-linked patients (with 6
official TCIA follow-up aliases).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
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
PINNED_REV = "e9372219cf1cd2fdd52260cd45f7514b4aa7638e"
EIGHT_CONN = np.ones((3, 3), dtype=np.uint8)


def _canonical_num(pid: str) -> str:
    m = re.search(r"(\d+)", pid)
    if not m:
        return pid
    num = str(int(m.group(1)))
    return FOLLOWUP_ALIASES.get(num, num)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-csv", type=Path, default=Path("data/sources/UCSF-PDGM-metadata_v2.csv"))
    ap.add_argument("--old-ucsf-cases", type=Path, default=Path("data/prepared_ucsf_pdgm_external_v1/cases.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/prepared_ucsf_pdgm_fresh_60_v1"))
    ap.add_argument("--n-select", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    old_pids: set[str] = set()
    old_canon: set[str] = set()
    with args.old_ucsf_cases.open(newline="") as f:
        for r in csv.DictReader(f):
            p = str(r["patient_id"]).strip()
            if p:
                old_pids.add(p)
                old_canon.add(_canonical_num(p))

    api = HfApi()
    repo_files = api.list_repo_files(PINNED_REPO, repo_type="dataset", revision=PINNED_REV)
    by_pid: dict[str, dict[str, str]] = {}
    for rf in repo_files:
        m = re.search(r"(UCSF-PDGM-\d+)", rf)
        if not m:
            continue
        pid = f"UCSF-PDGM-{int(m.group(1).split('-')[-1]):04d}"
        low = rf.lower()
        if low.endswith("_flair.nii.gz"):
            by_pid.setdefault(pid, {})["flair"] = rf
        elif low.endswith("_tumor_segmentation.nii.gz"):
            by_pid.setdefault(pid, {})["seg"] = rf
    available = {pid: (d["flair"], d["seg"]) for pid, d in by_pid.items() if "flair" in d and "seg" in d}

    linked_canon: set[str] = set()
    canon_to_pids: dict[str, list[str]] = {}
    with args.metadata_csv.open(newline="") as f:
        for r in csv.DictReader(f):
            pid = (r.get("ID") or r.get("PatientID") or "").strip()
            m = re.search(r"UCSF-PDGM-(\d+)", pid)
            if not m:
                continue
            clean_pid = f"UCSF-PDGM-{int(m.group(1)):04d}"
            cnum = _canonical_num(clean_pid)
            canon_to_pids.setdefault(cnum, []).append(clean_pid)
            if any((v or "").strip() for k, v in r.items() if "brats" in k.lower()):
                linked_canon.add(cnum)

    eligible: list[str] = []
    for cnum, pids in sorted(canon_to_pids.items()):
        if cnum in linked_canon or cnum in old_canon:
            continue
        present = sorted({p for p in pids if p in available and p not in old_pids})
        if present:
            eligible.append(present[0])

    eligible.sort(key=lambda p: hashlib.sha256(f"{args.seed}:ucsf_external:{p}".encode("utf-8")).hexdigest())
    selected = eligible[: int(args.n_select)]
    if len(selected) < int(args.n_select):
        raise RuntimeError(f"Only {len(selected)} fresh non-BraTS UCSF patients available, need {args.n_select}")

    overlap = sorted(set(selected) & old_pids)
    if overlap:
        raise RuntimeError(f"Overlap detected with old UCSF n=40: {overlap}")

    out_dir = args.out_dir
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    case_rows, slice_rows, region_rows = [], [], []
    for idx_p, pid in enumerate(selected, start=1):
        flair_rel, seg_rel = available[pid]
        flair_p = Path(hf_hub_download(PINNED_REPO, flair_rel, repo_type="dataset", revision=PINNED_REV))
        seg_p = Path(hf_hub_download(PINNED_REPO, seg_rel, repo_type="dataset", revision=PINNED_REV))

        flair_img = nib.as_closest_canonical(nib.load(str(flair_p)))
        seg_img = nib.as_closest_canonical(nib.load(str(seg_p)))
        vol = np.asarray(flair_img.get_fdata(dtype=np.float32), dtype=np.float32)
        seg = np.asarray(seg_img.dataobj)
        if vol.shape != seg.shape:
            raise ValueError(f"Shape mismatch for {pid}: {vol.shape} vs {seg.shape}")
        zooms = tuple(float(z) for z in flair_img.header.get_zooms()[:3])
        dx_mm, dy_mm = zooms[0], zooms[1]
        voxel_area_mm2 = dx_mm * dy_mm

        fg_vol = vol > 0.0
        p_lo, p_hi = np.percentile(vol[fg_vol], [0.5, 99.5]) if fg_vol.any() else (0.0, 1.0)
        denom = max(float(p_hi - p_lo), 1e-6)
        vol_norm = np.where(fg_vol, np.clip((vol - float(p_lo)) / denom, 0.0, 1.0), 0.0).astype(np.float32)
        wt_mask = np.isin(seg, [1, 2, 4])

        nz = vol.shape[2]
        z_start, z_end = max(0, min(50, nz - 1)), min(nz, 125)
        kept = pos_kept = 0
        for z in range(z_start, z_end, 5):
            sl_img = np.rot90(vol_norm[:, :, z], k=1).astype(np.float32)
            sl_msk = np.rot90(wt_mask[:, :, z], k=1).astype(bool)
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
            np.save(out_dir / img_rel, (sl_img * 255.0).astype(np.float32))
            np.save(out_dir / msk_rel, sl_msk.astype(np.uint8))

            lbl, n_reg = ndimage.label(sl_msk, structure=EIGHT_CONN)
            tumor_px = int(sl_msk.sum())
            for rid in range(1, n_reg + 1):
                area_px = int((lbl == rid).sum())
                region_rows.append({
                    "patient_id": pid, "slice_id": slice_id, "region_index": rid,
                    "area_pixels": area_px, "area_mm2": round(area_px * voxel_area_mm2, 4),
                })

            slice_rows.append({
                "patient_id": pid, "slice_id": slice_id, "axial_index": z, "split": "external_fresh_test",
                "image_path": img_rel, "mask_path": msk_rel, "dx_mm": round(dx_mm, 4), "dy_mm": round(dy_mm, 4),
                "voxel_area_mm2": round(voxel_area_mm2, 4), "brain_pixels": brain_px,
                "brain_area_mm2": round(brain_px * voxel_area_mm2, 4), "brain_fraction": round(brain_frac, 6),
                "tumor_pixels": tumor_px, "tumor_area_mm2": round(tumor_px * voxel_area_mm2, 4), "region_count": n_reg,
                "has_tumor": int(tumor_px > 0),
            })
            kept += 1
            if tumor_px > 0:
                pos_kept += 1

        case_rows.append({
            "patient_id": pid, "n_slices": kept, "n_pos_slices": pos_kept,
            "dx_mm": round(dx_mm, 4), "dy_mm": round(dy_mm, 4), "voxel_area_mm2": round(voxel_area_mm2, 4),
        })
        if idx_p % 15 == 0 or idx_p == len(selected):
            print(f"[ucsf_fresh_60] prepared {idx_p}/{len(selected)} patients ({len(slice_rows)} slices)", flush=True)

    for fname, rows in [("cases.csv", case_rows), ("slices.csv", slice_rows), ("regions.csv", region_rows)]:
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    meta = {
        "repo": PINNED_REPO, "revision": PINNED_REV, "n_patients": len(case_rows),
        "n_slices": len(slice_rows), "n_regions": len(region_rows),
        "n_old_ucsf_excluded": len(old_pids), "overlap_with_old_ucsf": [],
        "selected_pids": selected,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ucsf_fresh_60] DONE: {len(case_rows)} patients, {len(slice_rows)} slices, {len(region_rows)} regions", flush=True)


if __name__ == "__main__":
    main()
