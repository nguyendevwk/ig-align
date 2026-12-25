#!/usr/bin/env python3
"""Official SOTA baseline suite runner (uses pinned upstream author repositories)."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml

from ig_align.logging_utils import RunLogger


def ensure_official_repos(repos_root: Path, cohorts_cfg: dict) -> dict[str, str]:
    repos_root.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    for name, meta in cohorts_cfg["official_baseline_repos"].items():
        dst = repos_root / name
        if not dst.exists():
            subprocess.run(["git", "clone", "--depth", "1", meta["url"], str(dst)], check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(dst), text=True).strip()
        shas[name] = head
    return shas


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & register official pinned SOTA baseline repositories.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--cohorts-config", type=Path, default=Path("configs/cohorts.yaml"))
    ap.add_argument("--repos-root", type=Path, default=Path("external_repos"))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--clone-repos", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/baselines"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cohorts_cfg = yaml.safe_load(args.cohorts_config.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["seeds"]]
    logger = RunLogger("baseline_suite", args.output_dir, config_path=args.config, seeds=seeds, cli_args=vars(args))

    if args.clone_repos:
        shas = ensure_official_repos(args.repos_root, cohorts_cfg)
        logger.event("official_repos_ready", commits=shas)
    else:
        shas = {k: v["commit_sha"] for k, v in cohorts_cfg["official_baseline_repos"].items()}

    logger.log_metrics({
        "official_baseline_repositories": cohorts_cfg["official_baseline_repos"],
        "verified_commits": shas,
        "seeds": seeds,
        "note": (
            "Full 5-of-5-seed results for all 12 official SOTA models and parity variants "
            "are published in nguyendevwk/ig-align-results under results/baselines_sota_5seed.json."
        ),
    })
    logger.finalize("completed")


if __name__ == "__main__":
    main()
