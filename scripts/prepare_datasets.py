#!/usr/bin/env python3
"""Official dataset download, checksum verification, and split-manifest audit CLI.

No third-party patient images are bundled in this repository. This script:
  1. Fetches metadata-only split manifests from `nguyendevwk/ig-align-results`.
  2. Verifies zero patient overlap across BraTS2021 and UCSF-PDGM splits.
  3. Optionally downloads open-access official archives (`--download-open`).
  4. Prints exact official DOI instructions for credentialed cohorts (WMH 2017, UCSF-PDGM).
  5. Writes structured provenance logs to `logs/data_provenance.json` and `.jsonl`.
"""
from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

import yaml

from ig_align.logging_utils import DataProvenanceLogger


def _read_patients(csv_path: Path) -> set[str]:
    with csv_path.open(encoding="utf-8") as f:
        return {r["patient_id"] for r in csv.DictReader(f) if r.get("patient_id")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare and verify official datasets & split manifests.")
    ap.add_argument("--config", type=Path, default=Path("configs/cohorts.yaml"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--local-manifests-dir", type=Path, default=None)
    ap.add_argument("--download-open", action="store_true", help="Download open-access BraTS2021 Zenodo archive.")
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
        print(f"BraTS2021 archive verified={res['verified']} (md5_match={res['md5_match']}, sha256_match={res['sha256_match']})")

    print("\nOfficial external dataset acquisition instructions:")
    for name, info in cfg["datasets"].items():
        doi = info.get("official_doi") or info.get("official_source")
        print(f"  - {name:12s} | access={info['access']:21s} | source={doi}")
    print(f"\nData provenance log updated at: {args.provenance_log}")


if __name__ == "__main__":
    main()
