# Reproducibility Guide

This document maps every headline result, statistical audit, and dataset manifest to its exact raw file in [`nguyendevwk/ig-align-results`](https://huggingface.co/datasets/nguyendevwk/ig-align-results) and verification/execution command.

## 1. Public Raw Results & Manifests

All raw numerical outputs and metadata-only split manifests are published with SHA-256 checksums (`checksums_sha256.json`) at:
- `https://huggingface.co/datasets/nguyendevwk/ig-align-results`

| Result Category | Published File (`nguyendevwk/ig-align-results`) | Verification / Runner Command |
| --- | --- | --- |
| Primary 5-seed glioma results (11 degradations, `n = 140`) | `results/glioma_main_5seed.json`, `results/glioma_per_patient.csv` | `python scripts/verify_results.py` / `python scripts/run_benchmark.py --task glioma_holdout` |
| Friedman–Nemenyi (4/4 & 6/6) & RM-ANOVA (GG) | `results/glioma_statistics.json` | `python scripts/verify_results.py` |
| 3D UCSF-PDGM (`n = 100`) & empty-mask audit | `results/glioma_3d_ucsf.json` | `python scripts/verify_results.py` |
| 14-variant orthogonal ablation (5 seeds) | `results/ablation_components_5seed.json` | `python scripts/run_benchmark.py --task ablation` |
| 12 international SOTA baselines & parity (5/5 seeds) | `results/baselines_sota_5seed.json` | `python benchmarks/baseline_suite.py --clone-repos` |
| Zero-retrain Wavelet TI-db2 rescue on U-Net DAE (5 seeds) | `results/dae_plugplay_5seed.json` | Verified in `nguyendevwk/ig-align-results` |
| Tier 2 cross-pathology (`ISLES 2022`, `WMH 2017`, 5 seeds) | `results/cross_pathology_5seed.json` | Verified in `nguyendevwk/ig-align-results` |
| Tier 3 cross-modality (`BrainTumor`, `LAG`, `RSNA`, 5 seeds) | `results/cross_modality_5seed.json` | Verified in `nguyendevwk/ig-align-results` |
| Multi-budget RCPS-WSR & Theorem 1 `W1` audit | `results/conformal_risk_and_w1.json` | `python scripts/plot_figures.py` |
| TOST ($\pm 0.02$) equivalence audit (25 variants) | `results/sensitivity_tost_25variants.json` | `python scripts/verify_results.py` |
| Isolated Tesla T4 VRAM / latency / NVML energy | `results/compute_energy_profile.csv` | `python scripts/plot_figures.py` |
| Official DOIs & MD5 / SHA-1 / SHA-256 digests | `manifests/dataset_provenance.json` | `python scripts/prepare_datasets.py` |
| Cryptographic seeds & locked constants | `manifests/locked_parameters.json` | `configs/default.yaml` |
| Metadata-only patient/slice split manifests | `manifests/splits/*.csv` | `python scripts/prepare_datasets.py` |

## 2. Official Dataset Licensing & Acquisition

Third-party medical images are **not redistributed**. Download each cohort directly from its official release:

1. **BraTS2021 (MedIAnomaly 2D):** Zenodo `10.5281/zenodo.12677223` (`MD5: 237f2aee77e099f7483808ddec49a57c`)
2. **UCSF-PDGM:** Hugging Face `MedOtter/UCSF-PDGM`, pinned Git SHA-1 `e9372219cf1cd2fdd52260cd45f7514b4aa7638e`
3. **ISLES 2022:** Zenodo `10.5281/zenodo.7153326` (`CC-BY-4.0`, `MD5: 302ee280373cdd5c190ab763d72a7a50`)
4. **MICCAI WMH 2017:** DataverseNL `10.34894/AECRSD` (registration required; all 80 NIfTI SHA-256 digests recorded in `manifests/dataset_provenance.json`)
5. **BrainTumor / LAG / RSNA:** See DOIs and MD5 checksums in `configs/cohorts.yaml`

## 3. Full End-to-End Execution Coverage (Zero Stubs)

All benchmark modules under `benchmarks/` execute real training/calibration/evaluation code and all dataset prep scripts live under `scripts/`:

- `scripts/verify_results.py` & `scripts/plot_figures.py`: Complete **CPU-only verification** against `nguyendevwk/ig-align-results` (SHA-256 checks, patient disjointness, Friedman–Nemenyi identities, 4 publication figures).
- `benchmarks/glioma_holdout.py` & `benchmarks/glioma_parity.py`: Full Tier 1 evaluation across all 11 physical degradations (BraTS2021 required; UCSF-PDGM Cohort 1 & 2 included automatically when prepared via `scripts/data_prep/`).
- `benchmarks/ablation_study.py`: Complete 14-variant orthogonal ablation & competitive controls ladder (`--groups postproc two_stage`).
- `benchmarks/baseline_suite.py`, `benchmarks/dae_rescue.py`, `benchmarks/rd4ad_baseline.py`: Full international SOTA benchmark suite using pinned official upstream repos (`MedIAnomaly`, `BMAD`, `AnomalyDINO`, `anomalydino-dpmm`).
- `benchmarks/cross_pathology.py`: Full Tier 2 zero-retrain transfer (`ISLES 2022` & `MICCAI WMH 2017`).
- `benchmarks/cross_modality.py`: Full Tier 3 cross-modality evaluation (`BrainTumor`, `LAG` RGB, `RSNA` chest X-ray; auto-downloads from Zenodo DOI `10.5281/zenodo.12677223`).
- `benchmarks/sensitivity_tost.py`: Full 25-variant `TOST (±0.02)` equivalence & multi-budget `RCPS-WSR` sweep.
- `benchmarks/resource_profile.py`: Isolated single-process NVML VRAM/latency/energy profiler & perceptual-hash leakage audit.

Use [`notebooks/02_run_benchmarks_gpu.ipynb`](notebooks/02_run_benchmarks_gpu.ipynb) with `RUN_MODE = "quick_1seed"` or `"full_5seed"` for one-click interactive execution across all tasks.

## 4. Cryptographic Seeds

All multi-seed runs use five fixed SHA-256-derived seeds (`configs/default.yaml`):
`[521809, 700307, 369651, 472893, 204814]` (primary single-seed anchor: `521809`).
