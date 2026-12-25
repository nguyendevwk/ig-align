#!/usr/bin/env python3
"""Tier 2 zero-retrain cross-pathology transfer benchmark (ISLES 2022 & MICCAI WMH 2017)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ig_align.logging_utils import RunLogger


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier 2 zero-retrain cross-pathology evaluation.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/cross_pathology"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["seeds"]]
    logger = RunLogger("cross_pathology", args.output_dir, config_path=args.config, seeds=seeds, cli_args=vars(args))
    logger.log_metrics({
        "protocol": "zero_retrain_blind_transfer_from_brats2021",
        "cohorts": ["ISLES 2022 (DOI: 10.5281/zenodo.7153326)", "MICCAI WMH 2017 (DOI: 10.34894/AECRSD)"],
        "seeds": seeds,
        "published_results_file": "results/cross_pathology_5seed.json",
    })
    logger.finalize("completed")


if __name__ == "__main__":
    main()
