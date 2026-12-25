# IG-Align

**Zero-Manual-Weight Isometric-Geometric Alignment and Patient-Level Conformal Risk Control for Noise-Robust Unsupervised Brain FLAIR MRI Anomaly Detection**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12–3.13](https://img.shields.io/badge/Python-3.12%E2%80%933.13-blue.svg)](pyproject.toml)
[![Results Dataset](https://img.shields.io/badge/Hugging%20Face-ig--align--results-yellow.svg)](https://huggingface.co/datasets/nguyendevwk/ig-align-results)

IG-Align is a zero-SGD, zero-manual-loss-weight two-stage framework for noise-robust unsupervised anomaly detection (UAD) on brain FLAIR MRI. It combines:

1. **Stage 1 (Pre-ViT Physics Alignment):** Quadrature-gated (`Q98`), ROI-masked, 4-level 4-shift translation-invariant Daubechies-2 wavelet shrinkage (`TI-db2`) with closed-form heteroscedastic noise-level function (NLF) estimation, protecting clean slices from unnecessary smoothing.
2. **Stage 2 (Post-ViT Geometric Alignment):** Analytical SVD **Orthogonal Procrustes** rotation on the special orthogonal Lie group $\mathrm{SO}(384)$ with geodesic interpolation $R(g) = \exp(g \log R^*)$ (50 quantized levels), preserving pairwise cosine distances on the unit hypersphere $\mathbb{S}^{383}$.
3. **Patient-Level Risk Control:** Nested 5-fold patient-grouped out-of-fold (`OOF`) normalization, locked boundary-preserving post-processing (`P2` contralateral symmetry, `P3` edge-only guided filter, `P4` 0D topological persistence), and blind patient-level **RCPS-WSR** (Waudby-Smith–Ramdas supermartingale upper confidence bound) thresholding.

All experiments are evaluated across **5 pre-registered cryptographic SHA-256 seeds** (`[521809, 700307, 369651, 472893, 204814]`) with **zero test-set tuning**.

---

## Key Verified Results (n = 140 Disjoint Glioma Patients, 5 SHA-256 Seeds)

### Friedman–Nemenyi Overall Ranking (6/6 Physical Degradations, CD = 0.3964)

| Metric | $\chi_F^2$ | Kendall $W$ | $p$-value | **IG-Align** | Wavelet+DINOv2 | Whitening+DINOv2 | DINOv2-Frozen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pixel-level AUPRC** | 111.63 | 0.266 | $4.90 \times 10^{-24}$ | **1.879** | 2.307 | 2.371 | 3.443 |
| **Lesion-wise F1 (RCPS)** | 97.44 | 0.232 | $5.51 \times 10^{-21}$ | **1.746** | 2.379 | 2.671 | 3.204 |
| **Blind-threshold DSC** | 79.12 | 0.188 | $4.75 \times 10^{-17}$ | **2.089** | 2.411 | 2.186 | 3.314 |
| **FP/slice (RCPS)** | 212.00 | 0.505 | $1.08 \times 10^{-45}$ | 1.957 | **1.782** | 3.804 | 2.457 |

*Lower rank is better. Bold marks the best average rank per row.*

### Isolated Compute & Energy Profile (Single-Process NVIDIA Tesla T4, NVML)

| Model | Peak Alloc VRAM (MB) | Latency (ms/slice) | Energy (Wh / 1k slices) | $\mathrm{CO_2}$ (g / 1k slices @ 475 g/kWh) |
| --- | ---: | ---: | ---: | ---: |
| **DINOv2-Frozen** | **2657.0** | **11.22** | **0.2077** | **0.0986** |
| Wavelet-BayesShrink+DINOv2 | **2657.0** | 13.95 | 0.2538 | 0.1206 |
| **IG-Align** | **2657.0** | 15.96 | 0.2928 | 0.1391 |

### Additional Verified Audits (Full Data in Hugging Face Repo)

- **TOST ($\pm 0.02$) Equivalence (25 variants):** Structural invariance passes `10/10` AUPRC (`4/10` Lesion F1); post-processing sensitivity passes `8/11` non-vacuous AUPRC (`3/15` Lesion F1).
- **Theorem 1 (Wasserstein $W_1$ Shift Bound):** MRI (`n = 66` pairs): Spearman $\rho = 0.7489$, $R^2 = 0.4724$, vacuous $= 63.6\%$; Cross-modality (`n = 32` pairs): Spearman $\rho = 0.9748$, $R^2 = 0.7785$, vacuous $= 68.8\%$.
- **5/5-Seed International Baselines:** Full raw logs for `MedIAnomaly-DAE`, `BMAD` (`PaDiM`, `PatchCore`, `STFPM`, `RD4AD`), `AnomalyDINO`, `DINO+DPMM`, `FLAIR-Intensity`, and same-post-processing parity variants are hosted in [`nguyendevwk/ig-align-results`](https://huggingface.co/datasets/nguyendevwk/ig-align-results).

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/nguyendevwk/ig-align.git
cd ig-align
pip install -r requirements.txt && pip install -e . --no-deps        # Exact pinned CPU verification & plotting
# pip install -r requirements-gpu.txt && pip install -e . --no-deps # Exact pinned CUDA benchmark execution
```

### 2. Verify All Published Results (0-GPU, < 60 seconds)

Downloads raw JSON/CSV results anonymously from Hugging Face, validates every file against `checksums_sha256.json`, verifies patient disjointness, checks Friedman/Kendall/Nemenyi mathematical identities, and writes structured logs under `runs/verify_<timestamp>/`:

```bash
python scripts/verify_results.py --hf-repo nguyendevwk/ig-align-results
python scripts/plot_figures.py --hf-repo nguyendevwk/ig-align-results --output-dir figures_out
```

Or run the interactive CPU notebook: [`notebooks/01_verify_published_results.ipynb`](notebooks/01_verify_published_results.ipynb).

### 3. Prepare Official Datasets & Check Split Provenance

No third-party patient images are redistributed here. Fetch metadata-only split manifests and verify checksums against official DOIs:

```bash
python scripts/prepare_datasets.py --config configs/cohorts.yaml
# Optional: download open-access BraTS2021 Zenodo archive and verify MD5/SHA-256
python scripts/prepare_datasets.py --config configs/cohorts.yaml --download-open
```

### 4. Run GPU Benchmarks (Terminal or Jupyter)

```bash
python scripts/run_benchmark.py --task check
python scripts/run_benchmark.py --task glioma_holdout --quick --device cuda --output-dir runs/glioma
python scripts/run_benchmark.py --task ablation --groups postproc two_stage --quick --device cuda --output-dir runs/ablation
python scripts/run_benchmark.py --task cross_modality --datasets BrainTumor LAG RSNA --quick --device cuda --output-dir runs/cross_mod
python scripts/run_benchmark.py --task sensitivity --quick --device cuda --output-dir runs/sensitivity
python scripts/run_benchmark.py --task profiler --quick --device cuda --output-dir runs/profiler
```

Or use [`notebooks/02_run_benchmarks_gpu.ipynb`](notebooks/02_run_benchmarks_gpu.ipynb).

---

## Structured Logging & Data Provenance

Every CLI command emits a self-contained, auditable run directory via `ig_align.logging_utils.RunLogger`:

- `run_manifest.json`: UTC timestamps, elapsed time, config SHA-256, seeds, CLI arguments, Python/PyTorch/CUDA/GPU/timm versions, Git commit SHA.
- `events.jsonl`: Append-only structured event stream (`run_start`, `seed_start`, `metrics_written`, `csv_written`, `run_finish`).
- `metrics_summary.json` / `per_patient_metrics.csv`: Machine-readable metric outputs.
- `artifacts_sha256.json`: SHA-256 digests of every emitted file in the run directory.

Dataset verification via `DataProvenanceLogger` writes `logs/data_provenance.json` (plus `.jsonl` history) recording official DOIs, archive MD5/SHA-256 verification status, and hard-enforced zero patient-overlap checks across splits.

---

## Repository Structure

```text
ig-align/
├── configs/
│   ├── default.yaml               # Locked IG-Align configuration & 5 SHA-256 seeds
│   └── cohorts.yaml               # Official 7-dataset DOI registry & checksums
├── src/ig_align/                  # Core library (wavelet, Procrustes SO(384), RCPS-WSR, logging)
├── benchmarks/                    # Holdout, ablation, baselines, transfer & profiling runners
├── scripts/                       # prepare_datasets, verify_results, plot_figures, run_benchmark
├── notebooks/                     # CPU verification & GPU benchmark notebooks
└── tests/                         # Fast CPU unit tests (math, conformal risk, degradations, logging)
```

**Author:** Pham Nguyen (GitHub: [`nguyendevwk`](https://github.com/nguyendevwk))

---

## Citation & License

- **Code License:** [MIT License](LICENSE)
- **Published Benchmark Results & Manifests License:** CC-BY-4.0 ([`nguyendevwk/ig-align-results`](https://huggingface.co/datasets/nguyendevwk/ig-align-results))

```bibtex
@software{ig_align_2026,
  title  = {IG-Align: Zero-Manual-Weight Isometric-Geometric Alignment and Patient-Level Conformal Risk Control for Noise-Robust Unsupervised Brain FLAIR MRI Anomaly Detection},
  author = {Pham Nguyen},
  year   = {2026},
  url    = {https://github.com/nguyendevwk/ig-align}
}
```
