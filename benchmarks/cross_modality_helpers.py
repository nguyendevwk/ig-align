"""MedIAnomaly Zenodo 12677223 download, checksum verification, and image-level scoring helpers."""
from __future__ import annotations

import hashlib
import json
import math
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ZENODO_DATASETS = {
    "BrainTumor": {
        "url": "https://zenodo.org/records/12677223/files/BrainTumor.tar.gz?download=1",
        "filename": "BrainTumor.tar.gz",
        "md5": "ab6482f646262fc4669b0135d80a0482",
        "modality": "Brain MRI (Multi-Tumor)",
    },
    "LAG": {
        "url": "https://zenodo.org/records/12677223/files/LAG.tar.gz?download=1",
        "filename": "LAG.tar.gz",
        "md5": "0b4034ae8d5275f7723a512adb218f86",
        "modality": "Retinal Fundus (Glaucoma)",
    },
    "RSNA": {
        "url": "https://zenodo.org/records/12677223/files/RSNA.tar.gz?download=1",
        "filename": "RSNA.tar.gz",
        "md5": "5d6b85ce4b2daad8f1760eb23c050a7d",
        "modality": "Chest X-ray (Pneumonia)",
    },
}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify_zenodo(name: str, cache_dir: Path) -> Path:
    spec = ZENODO_DATASETS[name]
    cache_dir.mkdir(parents=True, exist_ok=True)
    tar_path = cache_dir / spec["filename"]
    if not tar_path.exists():
        print(f"[cross_modality] downloading {name} from Zenodo 12677223...", flush=True)
        urllib.request.urlretrieve(spec["url"], tar_path)
    actual_md5 = _md5_file(tar_path)
    if actual_md5 != spec["md5"]:
        raise RuntimeError(f"MD5 mismatch for {name}: expected {spec['md5']}, got {actual_md5}")
    print(f"[cross_modality] verified {name} MD5={actual_md5}", flush=True)

    extract_dir = cache_dir / f"extracted_{name}"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_dir, filter="data")
    return extract_dir


def _collect_images_from_dir(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Discover train_normal, test_normal, and test_anomaly image paths in MedIAnomaly archive layout.

    Prefers the official MedIAnomaly ``data.json`` split manifest (``{"train": {"0": [...]},
    "test": {"0": [...], "1": [...]}}``) when present.
    """
    data_jsons = list(root.rglob("data.json"))
    if data_jsons:
        dj = data_jsons[0]
        base = dj.parent
        img_dir = base / "images" if (base / "images").is_dir() else base
        meta = json.loads(dj.read_text(encoding="utf-8"))

        def _resolve(names: list[str]) -> list[Path]:
            out: list[Path] = []
            for n in names:
                p = img_dir / n
                if not p.exists():
                    p = base / n
                if p.exists():
                    out.append(p)
            return out

        tr_block = meta.get("train", {})
        te_block = meta.get("test", {})
        val_block = meta.get("val", {})
        train_norm = _resolve(tr_block.get("0", []) if isinstance(tr_block, dict) else [])
        test_norm = _resolve(
            (te_block.get("0", []) if isinstance(te_block, dict) else [])
            + (val_block.get("0", []) if isinstance(val_block, dict) else [])
        )
        test_anom = _resolve(
            (te_block.get("1", []) if isinstance(te_block, dict) else [])
            + (val_block.get("1", []) if isinstance(val_block, dict) else [])
        )
        if train_norm and test_norm and test_anom:
            return train_norm, test_norm, test_anom

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    train_norm, test_norm, test_anom = [], [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        parts = [x.lower() for x in p.parts]
        if any(k in parts for k in ("annotation", "mask", "masks", "gt", "label")):
            continue
        is_train = "train" in parts
        is_test = "test" in parts or "val" in parts or "valid" in parts
        is_norm = any(k in parts for k in ("normal", "good", "healthy", "neg", "negative", "0"))
        is_anom = any(k in parts for k in ("ungood", "anomaly", "abnormal", "tumor", "pos", "positive", "disease", "glaucoma", "pneumonia", "1"))
        if is_train and (is_norm or not is_anom):
            train_norm.append(p)
        elif is_test:
            if is_norm and not is_anom:
                test_norm.append(p)
            elif is_anom:
                test_anom.append(p)
    if not train_norm or not test_norm or not test_anom:
        raise RuntimeError(
            f"Unexpected archive layout under {root}: train_norm={len(train_norm)}, "
            f"test_norm={len(test_norm)}, test_anom={len(test_anom)}"
        )
    return train_norm, test_norm, test_anom


def _split_val_test(
    imgs: np.ndarray, rois: list[np.ndarray], labels: np.ndarray, ids: list[str], val_frac: float = 0.30, seed: int = 2026
) -> tuple[dict[str, Any], dict[str, Any]]:
    val_idx, test_idx = [], []
    for lbl in (0, 1):
        idxs = [i for i in range(len(ids)) if int(labels[i]) == lbl]
        idxs.sort(key=lambda i: hashlib.sha256(f"{seed}:split:{ids[i]}".encode("utf-8")).hexdigest())
        n_val = max(10, int(round(len(idxs) * val_frac)))
        val_idx.extend(idxs[:n_val])
        test_idx.extend(idxs[n_val:])
    val_sp = {
        "imgs": imgs[val_idx], "rois": [rois[i] for i in val_idx],
        "labels": labels[val_idx], "ids": [ids[i] for i in val_idx],
    }
    test_sp = {
        "imgs": imgs[test_idx], "rois": [rois[i] for i in test_idx],
        "labels": labels[test_idx], "ids": [ids[i] for i in test_idx],
    }
    return val_sp, test_sp


def _image_level_scores(raw_maps: np.ndarray, rois: list[np.ndarray], top_pct: float = 1.0) -> np.ndarray:
    """Top-1% mean anomaly score inside ROI per image (standard AnomalyDINO image-level scoring)."""
    scores = np.zeros(len(raw_maps), dtype=np.float64)
    for i in range(len(raw_maps)):
        vals = raw_maps[i][rois[i]]
        if vals.size == 0:
            continue
        k = max(1, int(math.ceil(vals.size * (top_pct / 100.0))))
        part = np.partition(vals, -k)[-k:]
        scores[i] = float(part.mean())
    return scores
