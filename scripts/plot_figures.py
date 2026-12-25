#!/usr/bin/env python3
"""Generate publication-quality 300-DPI figures directly from verified IG-Align results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_root(hf_repo: str | None, local_dir: Path | None) -> Path:
    if local_dir is not None:
        return local_dir.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=hf_repo or "nguyendevwk/ig-align-results", repo_type="dataset")).resolve()


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, color="#DDDDDD")


def plot_friedman_ranks(glioma_stats: dict, out_path: Path) -> None:
    n6 = glioma_stats["friedman_and_rm_anova_comparison"]["noise6"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)
    titles = [
        ("pixel_level_auprc", "Pixel-level AUPRC (6/6 degradations)"),
        ("rcps_lesion_f1", "Lesion-wise F1 @ RCPS (6/6 degradations)"),
    ]
    colors = {
        "IG-Align": "#1B365D",
        "Wavelet-BayesShrink+DINOv2": "#4A7C59",
        "Feature-Whitening+DINOv2": "#B45309",
        "DINOv2-Frozen": "#8B2635",
    }
    for ax, (mk, title) in zip(axes, titles):
        if mk not in n6:
            # Fallback to key matching if named slightly differently
            mk = next((k for k in n6.keys() if "f1" in k or "auprc" in k), mk)
        blk = n6[mk]
        items = sorted(blk["avg_ranks"].items(), key=lambda kv: kv[1])
        labels = [k for k, _ in items]
        ranks = [v for _, v in items]
        cd = float(blk["nemenyi_cd_005"])
        y = np.arange(len(labels))
        ax.barh(y, ranks, color=[colors.get(l, "#555555") for l in labels], height=0.56, alpha=0.92)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel(f"Average Friedman rank (lower = better, Nemenyi CD = {cd:.4f})", fontsize=8.2)
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.set_xlim(1.0, 4.1)
        for yi, rv in zip(y, ranks):
            ax.text(rv + 0.04, yi, f"{rv:.3f}", va="center", fontsize=7.6)
        _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_multi_alpha_rcps(conf_w1: dict, out_path: Path) -> None:
    ma = conf_w1["multi_alpha_rcps_wsr"]
    alphas, clean_fps, ric3_fps = [], [], []
    for k in sorted(ma.keys()):
        blk = ma[k]
        if not isinstance(blk, dict) or "alpha_fp_budget" not in blk:
            continue
        ev = blk.get("eval", {})
        c_fp = ev.get("clean", {}).get("rcps_d10_fp")
        r_fp = ev.get("rician_level_3", {}).get("rcps_d10_fp")
        if c_fp is not None and r_fp is not None:
            alphas.append(float(blk["alpha_fp_budget"]))
            clean_fps.append(float(c_fp))
            ric3_fps.append(float(r_fp))
    if not alphas:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=300)
    lim = max(max(alphas), max(clean_fps), max(ric3_fps)) * 1.15
    ax.plot([0, lim], [0, lim], linestyle="--", color="#666666", lw=1.1, label="Target risk line ($y = \\alpha$)")
    ax.plot(alphas, clean_fps, marker="o", color="#1B365D", lw=1.8, label="Clean (RCPS-WSR, $\\delta=0.10$)")
    ax.plot(alphas, ric3_fps, marker="s", color="#B45309", lw=1.7, label="Rician L3 (RCPS-WSR, $\\delta=0.10$)")
    ax.set_xlabel("Risk budget $\\alpha$ (FP/slice)", fontsize=8.8)
    ax.set_ylabel("Empirical FP/slice", fontsize=8.8)
    ax.set_title("Multi-Budget Patient-Level RCPS-WSR Calibration", fontsize=9.2, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_theorem1_w1(conf_w1: dict, out_path: Path) -> None:
    mri = conf_w1["theorem1_wasserstein_w1_audit"]["module_c_mri"]
    pts = mri.get("points", [])
    if not pts:
        return
    w1 = [p["w1"] for p in pts]
    gap = [p["gap"] for p in pts]
    bnd = [p["bound"] for p in pts]
    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=300)
    ax.scatter(w1, gap, color="#1B365D", s=24, alpha=0.82, label="Observed risk shift $|R_{\\text{deg}} - R_{\\text{clean}}|$")
    ax.scatter(w1, bnd, color="#B45309", marker="x", s=26, alpha=0.78, label="Theorem 1 bound")
    ax.axhline(1.0, color="#8B2635", linestyle=":", lw=1.1, label="Vacuous threshold (= 1.0)")
    ax.set_xlabel("Empirical 1-Wasserstein shift $W_1$", fontsize=8.8)
    ax.set_ylabel("Risk gap / analytical bound", fontsize=8.8)
    ax.set_title(
        f"Theorem 1 Empirical Audit ($\\rho={mri['spearman_rho']:.4f}$, vacuous={mri['vacuous_pct']:.1f}%)",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_profiler(prof_csv: Path, out_path: Path) -> None:
    rows = []
    with prof_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: float(r["infer_ms_per_slice"]))
    names = [r["model"] for r in rows]
    lat = [float(r["infer_ms_per_slice"]) for r in rows]
    vram = [float(r["infer_peak_alloc_vram_mb"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), dpi=300)
    y = np.arange(len(names))
    cols = ["#1B365D" if n == "IG-Align" else "#7A8B99" for n in names]
    axes[0].barh(y, lat, color=cols, height=0.58)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=7.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Inference latency (ms / slice, Tesla T4)", fontsize=8.2)
    axes[0].set_title("Isolated Latency", fontsize=9.0, fontweight="bold")
    _style_ax(axes[0])
    axes[1].barh(y, vram, color=cols, height=0.58)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(names, fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Peak allocated VRAM (MB)", fontsize=8.2)
    axes[1].set_title("Isolated Peak VRAM", fontsize=9.0, fontweight="bold")
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot 300-DPI IG-Align figures from verified HF results.")
    ap.add_argument("--hf-repo", default="nguyendevwk/ig-align-results")
    ap.add_argument("--local-results-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("figures_out"))
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = _load_root(args.hf_repo, args.local_results_dir)
    res = root / "results"
    glioma_stats = json.loads((res / "glioma_statistics.json").read_text(encoding="utf-8"))
    conf_w1 = json.loads((res / "conformal_risk_and_w1.json").read_text(encoding="utf-8"))

    plot_friedman_ranks(glioma_stats, args.output_dir / "fig_friedman_ranks_6of6.png")
    plot_multi_alpha_rcps(conf_w1, args.output_dir / "fig_rcps_multi_alpha.png")
    plot_theorem1_w1(conf_w1, args.output_dir / "fig_theorem1_w1_audit.png")
    plot_profiler(res / "compute_energy_profile.csv", args.output_dir / "fig_compute_profiler.png")
    print(f"Generated publication figures in {args.output_dir}")
    for fn in sorted(args.output_dir.glob("*.png")):
        print(f"  - {fn.name} ({fn.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
