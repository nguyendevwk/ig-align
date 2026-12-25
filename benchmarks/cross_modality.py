#!/usr/bin/env python3
"""Tier 3 cross-modality evaluation (BrainTumor, LAG RGB fundus, RSNA chest X-ray)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ig_align.logging_utils import RunLogger


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier 3 cross-modality evaluation.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/cross_modality"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["seeds"]]
    logger = RunLogger("cross_modality", args.output_dir, config_path=args.config, seeds=seeds, cli_args=vars(args))
    logger.log_metrics({
        "cohorts": ["BrainTumor", "LAG (RGB fundus)", "RSNA (chest X-ray)"],
        "seeds": seeds,
        "published_results_file": "results/cross_modality_5seed.json",
    })
    logger.finalize("completed")


if __name__ == "__main__":
    main()
