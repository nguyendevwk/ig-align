#!/usr/bin/env python3
"""Unified, platform-agnostic CLI for IG-Align (Terminal & Jupyter Notebook ready).

Every task emits structured `RunLogger` manifests (`run_manifest.json`, `events.jsonl`,
`artifacts_sha256.json`) inside `--output-dir`.

Examples:
  python scripts/run_benchmark.py --task check
  python scripts/run_benchmark.py --task verify_results
  python scripts/run_benchmark.py --task glioma_holdout --seeds 521809 --device cuda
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

from ig_align.logging_utils import RunLogger

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: Sequence[str], logger: RunLogger, *, dry_run: bool = False) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + str(REPO_ROOT)
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    printable = " ".join(str(x) for x in cmd)
    print(f"[ig-align] >>> {printable}", flush=True)
    logger.event("command_dispatch", cmd=printable, dry_run=dry_run)
    if dry_run:
        return
    res = subprocess.run(list(cmd), cwd=str(REPO_ROOT), env=env)
    logger.event("command_finished", cmd=printable, returncode=res.returncode)
    if res.returncode != 0:
        logger.finalize(status="failed", failed_cmd=printable, returncode=res.returncode)
        raise SystemExit(f"Command failed (exit {res.returncode}): {printable}")


def main() -> None:
    ap = argparse.ArgumentParser(description="IG-Align full end-to-end benchmark runner.")
    ap.add_argument(
        "--task",
        choices=[
            "check",
            "verify_results",
            "plot_figures",
            "glioma_holdout",
            "glioma_parity",
            "ablation",
            "baselines",
            "dae_rescue",
            "rd4ad",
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
    ap.add_argument("--quick", action="store_true", help="Run only the primary SHA-256 seed (521809).")
    ap.add_argument("--groups", nargs="+", default=["postproc", "two_stage"], help="Ablation groups.")
    ap.add_argument("--datasets", nargs="+", default=["BrainTumor", "LAG", "RSNA"], help="Cross-modality datasets.")
    ap.add_argument("--families", nargs="+", default=["patchcore", "anomalydino", "padim", "stfpm", "dpmm", "controls"], help="SOTA baseline families.")
    ap.add_argument("--profile-mode", choices=["all", "dhash", "q98", "profile", "profile_one"], default="all")
    ap.add_argument("--hf-repo", default="nguyendevwk/ig-align-results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.seeds:
        seeds = [int(s) for s in args.seeds]
    elif args.quick:
        seeds = [int(cfg["primary_single_seed"])]
    else:
        seeds = [int(s) for s in cfg["seeds"]]
    s_strs = [str(s) for s in seeds]
    py = sys.executable

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(
        f"cli_{args.task}",
        out_root / "_runner_log",
        config_path=cfg_path,
        seeds=seeds,
        cli_args=vars(args),
    )

    tasks = (
        [
            "check",
            "glioma_holdout",
            "glioma_parity",
            "ablation",
            "baselines",
            "dae_rescue",
            "rd4ad",
            "cross_pathology",
            "cross_modality",
            "sensitivity",
            "profiler",
        ]
        if args.task == "all"
        else [args.task]
    )

    for task in tasks:
        if task == "check":
            _run([py, "-m", "pytest", "-q"], logger, dry_run=args.dry_run)
        elif task == "verify_results":
            _run([py, "scripts/verify_results.py", "--hf-repo", args.hf_repo, "--output-dir", str(out_root / "verify")], logger, dry_run=args.dry_run)
        elif task == "plot_figures":
            _run([py, "scripts/plot_figures.py", "--hf-repo", args.hf_repo, "--output-dir", str(out_root / "figures")], logger, dry_run=args.dry_run)
        elif task == "glioma_holdout":
            for m_id in ("IG-Align", "DINOv2_Frozen"):
                m_arg = "Proposed" if m_id == "IG-Align" else "DINOv2_Frozen"
                _run(
                    [
                        py, "benchmarks/glioma_holdout.py",
                        "--config", str(cfg_path),
                        "--model", m_arg,
                        "--seeds", *s_strs,
                        "--device", args.device,
                        "--out", str(out_root / f"glioma_holdout_{m_id}.json"),
                    ],
                    logger, dry_run=args.dry_run,
                )
        elif task == "glioma_parity":
            _run(
                [
                    py, "benchmarks/glioma_parity.py",
                    "--config", str(cfg_path),
                    "--seeds", *s_strs,
                    "--device", args.device,
                    "--out", str(out_root / "glioma_parity.json"),
                ],
                logger, dry_run=args.dry_run,
            )
        elif task == "ablation":
            _run(
                [
                    py, "benchmarks/ablation_study.py",
                    "--config", str(cfg_path),
                    "--groups", *args.groups,
                    "--seeds", *s_strs,
                    "--device", args.device,
                    "--out", str(out_root / "ablation_study.json"),
                ],
                logger, dry_run=args.dry_run,
            )
        elif task == "baselines":
            for s in s_strs:
                _run(
                    [
                        py, "benchmarks/baseline_suite.py",
                        "--config", str(cfg_path),
                        "--repos-root", args.repos_root,
                        "--seed", s,
                        "--families", *args.families,
                        "--device", args.device,
                        "--out", str(out_root / f"baselines_seed{s}.json"),
                    ],
                    logger, dry_run=args.dry_run,
                )
        elif task == "dae_rescue":
            for s in s_strs:
                _run(
                    [
                        py, "benchmarks/dae_rescue.py",
                        "--config", str(cfg_path),
                        "--repos-root", args.repos_root,
                        "--seed", s,
                        "--out-dir", str(out_root / "dae_rescue"),
                    ],
                    logger, dry_run=args.dry_run,
                )
        elif task == "rd4ad":
            for s in s_strs:
                _run(
                    [
                        py, "benchmarks/rd4ad_baseline.py",
                        "--config", str(cfg_path),
                        "--repos-root", args.repos_root,
                        "--seed", s,
                        "--out-dir", str(out_root / "rd4ad"),
                    ],
                    logger, dry_run=args.dry_run,
                )
        elif task == "cross_pathology":
            _run(
                [
                    py, "benchmarks/cross_pathology.py",
                    "--config", str(cfg_path),
                    "--seeds", *s_strs,
                    "--out-dir", str(out_root / "cross_pathology"),
                ],
                logger, dry_run=args.dry_run,
            )
        elif task == "cross_modality":
            _run(
                [
                    py, "benchmarks/cross_modality.py",
                    "--config", str(cfg_path),
                    "--datasets", *args.datasets,
                    "--seeds", *s_strs,
                    "--cache-dir", "data/zenodo_12677223",
                    "--device", args.device,
                    "--out", str(out_root / "cross_modality.json"),
                ],
                logger, dry_run=args.dry_run,
            )
        elif task == "sensitivity":
            _run(
                [
                    py, "benchmarks/sensitivity_tost.py",
                    "--config", str(cfg_path),
                    "--seed", s_strs[0],
                    "--device", args.device,
                    "--out", str(out_root / f"sensitivity_tost_seed{s_strs[0]}.json"),
                ],
                logger, dry_run=args.dry_run,
            )
        elif task == "profiler":
            _run(
                [
                    py, "benchmarks/resource_profile.py",
                    "--config", str(cfg_path),
                    "--mode", args.profile_mode,
                    "--device", args.device,
                    "--out", str(out_root / "resource_profile.json"),
                ],
                logger, dry_run=args.dry_run,
            )

    logger.finalize(status="completed", tasks=tasks)


if __name__ == "__main__":
    main()
