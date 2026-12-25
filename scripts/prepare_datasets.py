#!/usr/bin/env python3
"""Official dataset download, checksum verification, extraction, and split-manifest audit CLI.

No third-party patient images are bundled in this repository. This script:
  1. Fetches metadata-only split manifests from `nguyendevwk/ig-align-results`.
  2. Verifies zero patient overlap across BraTS2021 and UCSF-PDGM splits.
  3. With `--download-open`: downloads `BraTS2021.tar.gz` from official Zenodo DOI
     `10.5281/zenodo.12677223`, verifies MD5/SHA-256, extracts raw PNGs to
     `data/medianomaly/BraTS2021/`, and constructs `data/prepared_brats2021/`
     (`reference/{patient_id}/{slice_id}_{flair,wt}.npy` + `slices.csv`) strictly
     guided by `manifests/splits/brats2021_splits.csv`.
  4. Prints exact official DOI instructions for credentialed cohorts.
  5. Writes structured provenance logs to `logs/data_provenance.json` and `.jsonl`.
"""
from __future__ import annotations

import argparse
import csv
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from ig_align.logging_utils import DataProvenanceLogger


def _read_patients(csv_path: Path) -> set[str]:
    with csv_path.open(encoding="utf-8") as f:
        return {r["patient_id"] for r in csv.DictReader(f) if r.get("patient_id")}


def _build_prepared_brats2021(raw_root: Path, split_csv: Path, out_dir: Path) -> int:
    """Construct `prepared_brats2021/` matching `_load_prepared_split` layout."""
    ref_dir = out_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, str]] = []
    with split_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    missing = 0
    for r in rows:
        pid = r["patient_id"]
        sid = r["slice_id"]
        pidx = r["published_index"]
        m_orig = r["mask_origin"]
        if m_orig == "zero_from_published_normal_category":
            flair_p = raw_root / "test" / "normal" / f"{pid}_flair_{pidx}.png"
            seg_p = None
        else:
            flair_p = raw_root / "test" / "tumor" / f"{pid}_flair_{pidx}.png"
            seg_p = raw_root / "test" / "annotation" / f"{pid}_seg_{pidx}.png"

        if not flair_p.is_file() or (seg_p is not None and not seg_p.is_file()):
            missing += 1
            continue

        arr = np.asarray(Image.open(flair_p).convert("L"), dtype=np.float32)
        if seg_p is not None:
            mk = (np.asarray(Image.open(seg_p).convert("L"), dtype=np.uint8) > 0).astype(np.uint8)
        else:
            mk = np.zeros_like(arr, dtype=np.uint8)

        pdir = ref_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
        rel_img = f"reference/{pid}/{sid}_flair.npy"
        rel_mk = f"reference/{pid}/{sid}_wt.npy"
        np.save(out_dir / rel_img, arr)
        np.save(out_dir / rel_mk, mk)

        out_rows.append({
            "patient_id": pid,
            "slice_id": sid,
            "axial_index": r["axial_index"],
            "split": r["split"],
            "published_index": pidx,
            "mask_origin": m_orig,
            "image_path": rel_img,
            "mask_path": rel_mk,
            "tumor_pixels": str(int(mk.sum())),
            "region_count": r.get("region_count", "0"),
            "train_eligible": r.get("train_eligible", "0"),
        })

    if missing:
        raise FileNotFoundError(f"Missing {missing} expected BraTS2021 PNG files under {raw_root}")

    with (out_dir / "slices.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    return len(out_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare and verify official datasets & split manifests.")
    ap.add_argument("--config", type=Path, default=Path("configs/cohorts.yaml"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--local-manifests-dir", type=Path, default=None)
    ap.add_argument("--download-open", action="store_true", help="Download, verify, extract, and prepare BraTS2021 from official Zenodo DOI.")
    ap.add_argument("--provenance-log", type=Path, default=Path("logs/data_provenance.json"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prov = DataProvenanceLogger(args.provenance_log)

    if args.local_manifests_dir is not None:
        man_root = args.local_manifests_dir.resolve()
    else:
        from huggingface_hub import snapshot_download

        dl = snapshot_download(
            repo_id=cfg["hf_manifests_repo"],
            repo_type="dataset",
            allow_patterns=["manifests/*", "checksums_sha256.json"],
        )
        man_root = Path(dl).resolve()

    splits = man_root / "manifests" / "splits"
    br_csv = splits / "brats2021_splits.csv"
    uc1_csv = splits / "ucsf_cohort1_40.csv"
    uc2_csv = splits / "ucsf_cohort2_60.csv"

    # Verify zero patient overlap across BraTS2021 splits
    br_by_split: dict[str, set[str]] = {}
    with br_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            br_by_split.setdefault(r["split"], set()).add(r["patient_id"])
    prov.verify_disjoint_splits("brats2021_internal_splits", {k: sorted(v) for k, v in br_by_split.items()})

    # Verify zero patient overlap across BraTS2021 & UCSF-PDGM cohorts
    all_brats = set().union(*br_by_split.values())
    prov.verify_disjoint_splits(
        "tier1_cross_cohort_disjointness",
        {
            "brats2021": sorted(all_brats),
            "ucsf_cohort1_40": sorted(_read_patients(uc1_csv)),
            "ucsf_cohort2_60": sorted(_read_patients(uc2_csv)),
        },
    )

    if args.download_open:
        src_dir = args.data_dir / "sources"
        src_dir.mkdir(parents=True, exist_ok=True)
        b_cfg = cfg["datasets"]["brats2021"]
        dst = src_dir / "BraTS2021-MedIAnomaly.tar.gz"
        if not dst.is_file():
            print(f"Downloading {b_cfg['download_url']} -> {dst} ...", flush=True)
            urllib.request.urlretrieve(b_cfg["download_url"], dst)
        res = prov.verify_archive(
            "brats2021",
            dst,
            expected_md5=b_cfg["expected_md5"],
            expected_sha256=b_cfg["expected_sha256"],
            official_doi=b_cfg["official_doi"],
        )
        print(f"BraTS2021 archive verified={res['verified']} (md5_match={res['md5_match']}, sha256_match={res['sha256_match']})", flush=True)
        if not res["verified"]:
            raise RuntimeError(f"Checksum verification failed for {dst}: {res}")

        med_parent = args.data_dir / "medianomaly"
        raw_root = med_parent / "BraTS2021"
        if not (raw_root / "train").is_dir():
            med_parent.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {dst} -> {med_parent} ...", flush=True)
            with tarfile.open(dst, "r:gz") as tf:
                tf.extractall(med_parent, filter="data")

        prep_dir = args.data_dir / "prepared_brats2021"
        if not (prep_dir / "slices.csv").is_file():
            print(f"Building {prep_dir} from {br_csv} ...", flush=True)
            n_built = _build_prepared_brats2021(raw_root, br_csv, prep_dir)
            print(f"Built {n_built} slices in {prep_dir}", flush=True)

    print("\nOfficial external dataset acquisition instructions:")
    for name, info in cfg["datasets"].items():
        doi = info.get("official_doi") or info.get("official_source")
        print(f"  - {name:12s} | access={info['access']:21s} | source={doi}")
    print(f"\nData provenance log updated at: {args.provenance_log}")


if __name__ == "__main__":
    main()
