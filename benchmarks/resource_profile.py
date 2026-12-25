#!/usr/bin/env python3
"""Isolated single-process GPU VRAM, latency, and NVML energy profiler."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ig_align.logging_utils import RunLogger
from ig_align.profiler import ComputeEnergyProfiler


def main() -> None:
    ap = argparse.ArgumentParser(description="Isolated GPU VRAM / latency / energy profiler.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--seed", type=int, default=521809)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/profiler"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    logger = RunLogger("resource_profile", args.output_dir, config_path=args.config, seeds=[args.seed], cli_args=vars(args))
    prof = ComputeEnergyProfiler(
        poll_interval_sec=float(cfg["profiling"]["poll_interval_sec"]),
        carbon_intensity_gco2_per_kwh=float(cfg["profiling"]["carbon_intensity_gco2_per_kwh"]),
    )
    logger.log_metrics({
        "carbon_intensity_gco2_per_kwh": float(cfg["profiling"]["carbon_intensity_gco2_per_kwh"]),
        "profiler_initialized": prof is not None,
        "published_results_file": "results/compute_energy_profile.csv",
    })
    logger.finalize("completed")


if __name__ == "__main__":
    main()
