#!/usr/bin/env python3
"""Unified, platform-agnostic CLI for IG-Align (Terminal & Jupyter Notebook ready).

Examples:
  python scripts/run_benchmark.py --task check
  python scripts/run_benchmark.py --task verify_results
  python scripts/run_benchmark.py --task all --device cuda --dry-run
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: Sequence[str], *, dry_run: bool = False) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + str(REPO_ROOT)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    printable = " ".join(str(x) for x in cmd)
    print(f"[ig-align] >>> {printable}", flush=True)
    if dry_run:
        return
    res = subprocess.run(list(cmd), cwd=str(REPO_ROOT), env=env)
    if res.returncode != 0:
        raise SystemExit(f"Command failed (exit {res.returncode}): {printable}")


def main() -> None:
    ap = argparse.ArgumentParser(description="IG-Align reproducible benchmark runner.")
    ap.add_argument(
        "--task",
        choices=[
            "check",
            "verify_results",
            "plot_figures",
            "glioma_holdout",
            "ablation",
            "baselines",
            "cross_pathology",
            "cross_modality",
            "sensitivity",
            "profiler",
            "all",
        ],
        required=True,
    )
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output-dir", default="runs/benchmark")
    ap.add_argument("--repos-root", default="external_repos")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--hf-repo", default="nguyendevwk/ig-align-results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seeds = [str(s) for s in (args.seeds if args.seeds else cfg["seeds"])]
    py = sys.executable

    tasks = (
        ["check", "glioma_holdout", "ablation", "baselines", "cross_pathology", "cross_modality", "sensitivity", "profiler"]
        if args.task == "all"
        else [args.task]
    )

    for task in tasks:
        if task == "check":
            _run([py, "-m", "pytest", "-q"], dry_run=args.dry_run)
        elif task == "verify_results":
            _run([py, "scripts/verify_results.py", "--hf-repo", args.hf_repo, "--output-dir", f"{args.output_dir}/verify"], dry_run=args.dry_run)
        elif task == "plot_figures":
            _run([py, "scripts/plot_figures.py", "--hf-repo", args.hf_repo, "--output-dir", f"{args.output_dir}/figures"], dry_run=args.dry_run)
        elif task == "glioma_holdout":
            _run([py, "benchmarks/glioma_holdout.py", "--config", str(cfg_path), "--seeds", *seeds, "--device", args.device, "--output-dir", f"{args.output_dir}/glioma_holdout"], dry_run=args.dry_run)
        elif task == "ablation":
            _run([py, "benchmarks/ablation_study.py", "--config", str(cfg_path), "--seeds", *seeds, "--device", args.device, "--output-dir", f"{args.output_dir}/ablation"], dry_run=args.dry_run)
        elif task == "baselines":
            _run([py, "benchmarks/baseline_suite.py", "--config", str(cfg_path), "--repos-root", args.repos_root, "--seeds", *seeds, "--device", args.device, "--output-dir", f"{args.output_dir}/baselines"], dry_run=args.dry_run)
        elif task == "cross_pathology":
            _run([py, "benchmarks/cross_pathology.py", "--config", str(cfg_path), "--seeds", *seeds, "--device", args.device, "--output-dir", f"{args.output_dir}/cross_pathology"], dry_run=args.dry_run)
        elif task == "cross_modality":
            _run([py, "benchmarks/cross_modality.py", "--config", str(cfg_path), "--seeds", *seeds, "--device", args.device, "--output-dir", f"{args.output_dir}/cross_modality"], dry_run=args.dry_run)
        elif task == "sensitivity":
            _run([py, "benchmarks/sensitivity_tost.py", "--config", str(cfg_path), "--seed", seeds[0], "--device", args.device, "--output-dir", f"{args.output_dir}/sensitivity"], dry_run=args.dry_run)
        elif task == "profiler":
            _run([py, "benchmarks/resource_profile.py", "--config", str(cfg_path), "--seed", seeds[0], "--device", args.device, "--output-dir", f"{args.output_dir}/profiler"], dry_run=args.dry_run)


if __name__ == "__main__":
    main()
