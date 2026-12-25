"""IG-Align: Zero-Manual-Weight Isometric-Geometric Alignment and
Patient-Level Conformal Risk Control for Noise-Robust Unsupervised
Brain FLAIR MRI Anomaly Detection.
"""
from ig_align.backbone import DinoV2PatchFeatureExtractor
from ig_align.conformal import (
    evaluate_patient_risk_at_threshold,
    select_crc_threshold,
    select_rcps_threshold,
    wsr_upper_confidence_bound,
)
from ig_align.logging_utils import DataProvenanceLogger, RunLogger, verify_sha256_manifest
from ig_align.memory_bank import AnomalyDINODetector
from ig_align.roi import extract_brain_roi_mask
from ig_align.wavelet_align import (
    CleanNoiseFloorCalibrator,
    ClosedFormProcrustesSO384Aligner,
    TIWaveletShrinkage2D,
    TwoStageWaveletSO384Extractor,
    estimate_hh1_sigma,
    estimate_nlf_params_2d,
    fit_closed_form_procrustes_so384,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AnomalyDINODetector",
    "CleanNoiseFloorCalibrator",
    "ClosedFormProcrustesSO384Aligner",
    "DataProvenanceLogger",
    "DinoV2PatchFeatureExtractor",
    "RunLogger",
    "TIWaveletShrinkage2D",
    "TwoStageWaveletSO384Extractor",
    "estimate_hh1_sigma",
    "estimate_nlf_params_2d",
    "evaluate_patient_risk_at_threshold",
    "extract_brain_roi_mask",
    "fit_closed_form_procrustes_so384",
    "select_crc_threshold",
    "select_rcps_threshold",
    "verify_sha256_manifest",
    "wsr_upper_confidence_bound",
]
