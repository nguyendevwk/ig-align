"""Standardized loaders for BraTS2021 (MedIAnomaly 4,211/2,776 + Locked Cohort v2) and UCSF-PDGM External."""
from __future__ import annotations

import csv
import io
import pickle
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ig_align.roi import extract_brain_roi_mask


def read_table(path: Path) -> list[dict[str, str]]:
    """Load CSV manifest as a list of row dicts."""
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def select_rows(rows: list[dict[str, str]], maximum: int | None) -> list[dict[str, str]]:
    """Deterministically select up to `maximum` rows round-robin by patient_id."""
    if maximum is None:
        return rows
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["patient_id"]].append(row)
    chosen: list[dict[str, str]] = []
    for index in range(max(map(len, groups.values()), default=0)):
        for patient in sorted(groups):
            if index < len(groups[patient]):
                chosen.append(groups[patient][index])
                if len(chosen) == maximum:
                    return chosen
    return chosen


def image_array(root: Path, row: dict[str, Any], cfg: dict[str, Any]) -> np.ndarray:
    """Load validated float32 2D FLAIR slice normalized to [0, 1]."""
    image = np.load(root / row["image_path"], allow_pickle=False)
    if image.dtype != np.float32 or list(image.shape) != list(cfg["input_size"]) or not np.isfinite(image).all():
        raise ValueError(f"Expected finite float32 {cfg['input_size']} reference image: {row['slice_id']}")
    scale = float(cfg["intensity_scale"])
    if image.min() < 0 or image.max() > scale:
        raise ValueError("Image outside configured intensity scale; normalization cannot be silently changed.")
    return (image / scale).astype(np.float32)


def _load_prepared_split(
    base_dir: Path,
    rows: list[dict[str, Any]],
    *,
    area_unit: str,
    spacing_mm: tuple[float, float] | None,
    intensity_scale: float = 255.0,
) -> dict[str, Any]:
    cfg_norm = {"input_size": [208, 208], "intensity_scale": intensity_scale}
    imgs = np.stack([image_array(base_dir, r, cfg_norm) for r in rows]).astype(np.float32)
    masks = [np.load(base_dir / r["mask_path"], allow_pickle=False).astype(bool) for r in rows]
    rois = [extract_brain_roi_mask(img, foreground_thr_01=0.0) for img in imgs]
    return {
        "imgs": imgs,
        "masks": masks,
        "rois": rois,
        "rows": rows,
        "area_unit": area_unit,
        "spacing_mm": spacing_mm,
    }


def _load_medianomaly_png_dir(
    files: list[Path],
    ann_dir: Path | None = None,
    with_tumor_flag: bool = False,
) -> dict[str, Any]:
    imgs_list, masks_list, rois_list, rows = [], [], [], []
    for p in files:
        with Image.open(p) as im:
            arr = (np.asarray(im.convert("L"), dtype=np.float32) / 255.0).astype(np.float32)
        if arr.shape != (208, 208):
            raise ValueError(f"Unexpected PNG shape {arr.shape} in {p}")
        if with_tumor_flag and p.parent.name == "tumor" and ann_dir is not None:
            seg_path = ann_dir / p.name.replace("_flair_", "_seg_")
            with Image.open(seg_path) as sm:
                msk = np.asarray(sm.convert("L")) > 0
        else:
            msk = np.zeros(arr.shape, dtype=bool)
        parts = p.stem.split("_")
        pid = "_".join(parts[:2]) if len(parts) >= 2 else p.stem
        ax = int(parts[-1]) + 50 if parts[-1].isdigit() else 0
        imgs_list.append(arr)
        masks_list.append(msk)
        rois_list.append(extract_brain_roi_mask(arr, foreground_thr_01=0.0))
        rows.append({"patient_id": pid, "slice_id": p.stem, "axial_index": ax})
    return {
        "imgs": np.stack(imgs_list, axis=0).astype(np.float32),
        "masks": masks_list,
        "rois": rois_list,
        "rows": rows,
        "area_unit": "px",
        "spacing_mm": None,
    }


def _load_medianomaly_from_tar(
    archive_path: Path, prefix: str, ann_prefix: str | None = None
) -> dict[str, Any]:
    imgs_list, masks_list, rois_list, rows = [], [], [], []
    with tarfile.open(archive_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile() and m.name.endswith(".png")}
        targets = sorted(n for n in members if n.startswith(prefix))
        for name in targets:
            raw_bytes = tf.extractfile(members[name]).read()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                arr = (np.asarray(im.convert("L"), dtype=np.float32) / 255.0).astype(np.float32)
            if "/tumor/" in name and ann_prefix is not None:
                seg_name = ann_prefix + Path(name).name.replace("_flair_", "_seg_")
                seg_bytes = tf.extractfile(members[seg_name]).read()
                with Image.open(io.BytesIO(seg_bytes)) as sm:
                    msk = np.asarray(sm.convert("L")) > 0
            else:
                msk = np.zeros(arr.shape, dtype=bool)
            stem = Path(name).stem
            parts = stem.split("_")
            pid = "_".join(parts[:2]) if len(parts) >= 2 else stem
            ax = int(parts[-1]) + 50 if parts[-1].isdigit() else 0
            imgs_list.append(arr)
            masks_list.append(msk)
            rois_list.append(extract_brain_roi_mask(arr, foreground_thr_01=0.0))
            rows.append({"patient_id": pid, "slice_id": stem, "axial_index": ax})
    return {
        "imgs": np.stack(imgs_list, axis=0).astype(np.float32),
        "masks": masks_list,
        "rois": rois_list,
        "rows": rows,
        "area_unit": "px",
        "spacing_mm": None,
    }


def load_unified_cohorts(
    med_brats_root: Path,
    cohort_v2_dir: Path,
    external_ucsf_dir: Path,
    med_brats_archive: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load exact frozen splits with canonical ROI and unit metadata (`px` vs `mm²`)."""
    cache_file = (cache_dir / "unified_bundle_v2.pkl") if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        with cache_file.open("rb") as f:
            return pickle.load(f)

    if (med_brats_root / "train").is_dir():
        train_files = sorted((med_brats_root / "train").glob("*.png"))
        if len(train_files) != 4211:
            raise ValueError(f"Expected 4211 training PNG slices in {med_brats_root / 'train'}, found {len(train_files)}")
        train_4211 = _load_medianomaly_png_dir(train_files)
        norm_files = sorted((med_brats_root / "test" / "normal").glob("*.png"))
        tum_files = sorted((med_brats_root / "test" / "tumor").glob("*.png"))
        full_2776 = _load_medianomaly_png_dir(
            norm_files + tum_files,
            ann_dir=med_brats_root / "test" / "annotation",
            with_tumor_flag=True,
        )
    elif med_brats_archive is not None and med_brats_archive.is_file():
        train_4211 = _load_medianomaly_from_tar(med_brats_archive, "BraTS2021/train/")
        full_2776 = _load_medianomaly_from_tar(med_brats_archive, "BraTS2021/test/", ann_prefix="BraTS2021/test/annotation/")
    else:
        raise FileNotFoundError(f"Neither {med_brats_root / 'train'} nor {med_brats_archive} exists.")

    v2_rows = read_table(cohort_v2_dir / "slices.csv")
    val_rows = select_rows([r for r in v2_rows if r["split"] == "validation"], None)
    test_rows = select_rows([r for r in v2_rows if r["split"] == "test"], None)
    ext_rows = select_rows(read_table(external_ucsf_dir / "slices.csv"), None)

    bundle = {
        "train_4211": train_4211,
        "brats_val": _load_prepared_split(cohort_v2_dir, val_rows, area_unit="px", spacing_mm=None),
        "brats_locked_test": _load_prepared_split(cohort_v2_dir, test_rows, area_unit="px", spacing_mm=None),
        "brats_full_2776": full_2776,
        "ucsf_external": _load_prepared_split(external_ucsf_dir, ext_rows, area_unit="mm²", spacing_mm=(1.0, 1.0)),
    }
    if cache_file is not None and cache_file.parent.exists():
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return bundle
