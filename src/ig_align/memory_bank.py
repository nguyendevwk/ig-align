"""Faithful frozen AnomalyDINO detector (Damm et al., WACV 2025) with canonical brain ROI."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ig_align.roi import extract_brain_roi_mask

if TYPE_CHECKING:
    import torch


class AnomalyDINODetector:
    """Frozen DINOv2 + fliplr reference bank + cosine k-NN patch scoring (WACV 2025)."""

    def __init__(
        self,
        extractor: Any,
        input_size: tuple[int, int] = (208, 208),
        fg_thresh: float = 0.0,
        k_neighbors: int = 1,
        max_bank_patches: int | None = None,
        patches_per_slice: int | None = None,
        device: str = "cpu",
        seed: int = 2026,
    ) -> None:
        self.extractor = extractor
        self.input_size = tuple(input_size)
        self.fg_thresh = float(fg_thresh)
        self.k_neighbors = int(k_neighbors)
        self.max_bank_patches = max_bank_patches
        self.patches_per_slice = patches_per_slice
        self.device = device
        self.seed = int(seed)
        self.bank: torch.Tensor | None = None

    def fit(
        self,
        train_images: np.ndarray,
        rois: list[np.ndarray] | None = None,
        batch_size: int = 16,
    ) -> float:
        import torch
        from torch.nn import functional as F

        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        roi_list = (
            rois
            if rois is not None
            else [extract_brain_roi_mask(im, self.fg_thresh) for im in train_images]
        )
        aug_images = np.concatenate([train_images, train_images[:, :, ::-1]], axis=0)
        aug_rois = np.concatenate([np.stack(roi_list), np.stack(roi_list)[:, :, ::-1]], axis=0).astype(np.float32)

        candidates: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(aug_images), batch_size):
                batch = aug_images[start : start + batch_size]
                feats = F.normalize(self.extractor(batch), p=2, dim=1, eps=1e-8)
                roi_t = (
                    F.interpolate(
                        torch.from_numpy(aug_rois[start : start + batch_size])[:, None].to(feats.device),
                        size=feats.shape[-2:],
                        mode="nearest",
                    )[:, 0]
                    .bool()
                )
                for feat, fg in zip(feats, roi_t):
                    flat = feat.permute(1, 2, 0)[fg].cpu().numpy()
                    if len(flat):
                        if self.patches_per_slice is not None and len(flat) > self.patches_per_slice:
                            flat = flat[rng.choice(len(flat), self.patches_per_slice, replace=False)]
                        candidates.append(flat)

        all_patches = np.concatenate(candidates, axis=0).astype(np.float32)
        if self.max_bank_patches is not None and len(all_patches) > int(self.max_bank_patches):
            all_patches = all_patches[rng.choice(len(all_patches), int(self.max_bank_patches), replace=False)]
        norms = np.linalg.norm(all_patches, axis=1, keepdims=True)
        all_patches = all_patches / np.maximum(norms, 1e-8)
        dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        self.bank = torch.from_numpy(all_patches).to(device=self.device, dtype=dtype)
        return float(time.perf_counter() - t0)

    def predict_out_of_fold_train(
        self,
        train_images: np.ndarray,
        rois: list[np.ndarray] | None = None,
        n_folds: int = 5,
        batch_size: int = 16,
        patient_ids: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute patient-grouped out-of-fold cosine k-NN anomaly maps on `train_images` (prevents self-match & patient leakage)."""
        import torch
        from torch.nn import functional as F

        n = len(train_images)
        if patient_ids is not None and len(patient_ids) == n:
            uniq_pids = sorted({str(p) for p in patient_ids})
            folds = max(2, min(int(n_folds), len(uniq_pids)))
            pid_to_fold = {pid: (i * folds) // len(uniq_pids) for i, pid in enumerate(uniq_pids)}
            fold_of_idx = np.array([pid_to_fold[str(p)] for p in patient_ids], dtype=np.int64)
        else:
            folds = max(2, min(int(n_folds), n))
            fold_of_idx = np.array([(i * folds) // n for i in range(n)], dtype=np.int64)
        roi_list = (
            rois
            if rois is not None
            else [extract_brain_roi_mask(im, self.fg_thresh) for im in train_images]
        )
        dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32

        orig_feats_list, orig_rois_list = [], []
        bank_tokens_per_fold: list[list[np.ndarray]] = [[] for _ in range(folds)]
        rng = np.random.default_rng(self.seed)

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch = train_images[start : start + batch_size]
                batch_flip = batch[:, :, ::-1].copy()
                f_orig = F.normalize(self.extractor(batch), p=2, dim=1, eps=1e-8)
                f_flip = F.normalize(self.extractor(batch_flip), p=2, dim=1, eps=1e-8)
                rb = np.stack(roi_list[start : start + batch_size], axis=0).astype(np.float32)
                rb_flip = rb[:, :, ::-1].copy()
                hf, wf = f_orig.shape[-2:]
                rt_orig = F.interpolate(torch.from_numpy(rb)[:, None], size=(hf, wf), mode="nearest")[:, 0].bool()
                rt_flip = F.interpolate(torch.from_numpy(rb_flip)[:, None], size=(hf, wf), mode="nearest")[:, 0].bool()

                orig_feats_list.append(f_orig.cpu().numpy().astype(np.float32))
                orig_rois_list.append(rt_orig)

                f_o_np = f_orig.cpu().numpy().astype(np.float32)
                f_f_np = f_flip.cpu().numpy().astype(np.float32)
                for j in range(len(batch)):
                    idx = start + j
                    fid = int(fold_of_idx[idx])
                    for f_arr, fg_arr in ((f_o_np[j], rt_orig[j].numpy()), (f_f_np[j], rt_flip[j].numpy())):
                        flat = f_arr.transpose(1, 2, 0)[fg_arr]
                        if len(flat):
                            if self.patches_per_slice is not None and len(flat) > self.patches_per_slice:
                                flat = flat[rng.choice(len(flat), self.patches_per_slice, replace=False)]
                            bank_tokens_per_fold[fid].append(flat)

        orig_feats = np.concatenate(orig_feats_list, axis=0)
        orig_roi_tok = torch.cat(orig_rois_list, dim=0)
        hf, wf = orig_feats.shape[-2:]
        c = orig_feats.shape[1]

        oof_scores = np.zeros((n, *self.input_size), dtype=np.float32)
        oof_grids = np.zeros((n, hf, wf), dtype=np.float32)

        with torch.inference_mode():
            for f in range(folds):
                slice_mask = fold_of_idx == f
                q_idx = np.flatnonzero(slice_mask)
                other_chunks = [t for fk in range(folds) if fk != f for t in bank_tokens_per_fold[fk]]
                bank_np = np.concatenate(other_chunks, axis=0).astype(np.float32)
                if self.max_bank_patches is not None and len(bank_np) > int(self.max_bank_patches):
                    bank_np = bank_np[rng.choice(len(bank_np), int(self.max_bank_patches), replace=False)]
                bank_np /= np.maximum(np.linalg.norm(bank_np, axis=1, keepdims=True), 1e-8)
                bank_t = torch.from_numpy(bank_np).to(device=self.device, dtype=dtype)
                k = min(self.k_neighbors, int(bank_t.shape[0]))

                for s0 in range(0, len(q_idx), batch_size):
                    sub_idx = q_idx[s0 : s0 + batch_size]
                    q = torch.from_numpy(orig_feats[sub_idx]).to(device=self.device, dtype=dtype)
                    flat = q.permute(0, 2, 3, 1).reshape(-1, c)
                    if k == 1:
                        max_sim = torch.full((flat.shape[0],), -1.0, device=self.device, dtype=dtype)
                        for cs in range(0, bank_t.shape[0], 100000):
                            max_sim = torch.maximum(max_sim, (flat @ bank_t[cs : cs + 100000].T).max(dim=1).values)
                        cos_dist = (1.0 - max_sim.float()).clamp(min=0.0)
                    else:
                        top_vals = []
                        for cs in range(0, bank_t.shape[0], 50000):
                            sim = flat @ bank_t[cs : cs + 50000].T
                            top_vals.append(torch.topk(sim, k=min(k, sim.shape[1]), dim=1, largest=True).values.float())
                        merged = torch.cat(top_vals, dim=1)
                        cos_dist = (1.0 - torch.topk(merged, k=k, dim=1, largest=True).values.mean(dim=1)).clamp(min=0.0)

                    sg = cos_dist.reshape(len(sub_idx), 1, hf, wf).cpu()
                    rt = orig_roi_tok[sub_idx, None].float()
                    num = F.interpolate(sg * rt, size=self.input_size, mode="bilinear", align_corners=False)
                    den = F.interpolate(rt, size=self.input_size, mode="bilinear", align_corners=False)
                    up = torch.where(den > 1e-4, num / den.clamp(min=1e-4), torch.zeros_like(num))[:, 0].numpy()
                    for jj, gi in enumerate(sub_idx):
                        oof_scores[gi] = np.where(roi_list[gi], up[jj], 0.0).astype(np.float32)
                        oof_grids[gi] = sg[jj, 0].numpy().astype(np.float32)

        return oof_scores, orig_feats, oof_grids

    def predict_maps(
        self,
        images: np.ndarray,
        rois: list[np.ndarray] | None = None,
        batch_size: int = 16,
        return_features: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ROI-masked upsampled anomaly distance maps (plus optional token grids)."""
        import torch
        from torch.nn import functional as F

        if self.bank is None:
            raise RuntimeError("AnomalyDINODetector must be fitted before predict_maps.")

        roi_list = (
            rois
            if rois is not None
            else [extract_brain_roi_mask(im, self.fg_thresh) for im in images]
        )
        k = min(self.k_neighbors, int(self.bank.shape[0]))
        outputs: list[np.ndarray] = []
        token_grids: list[np.ndarray] = []
        raw_grids: list[np.ndarray] = []

        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                feats = F.normalize(self.extractor(batch), p=2, dim=1, eps=1e-8)
                b, c, hf, wf = feats.shape
                flat = feats.permute(0, 2, 3, 1).reshape(-1, c).to(dtype=self.bank.dtype)
                max_sim = torch.full((flat.shape[0],), -1.0, device=self.bank.device, dtype=self.bank.dtype)
                if k == 1:
                    for cs in range(0, self.bank.shape[0], 100000):
                        sim = flat @ self.bank[cs : cs + 100000].T
                        max_sim = torch.maximum(max_sim, sim.max(dim=1).values)
                    cos_dist = (1.0 - max_sim.float()).clamp(min=0.0)
                else:
                    # Exact k-NN via chunked top-k merge so full BraTS bank fits in 15 GB T4
                    top_vals = []
                    for cs in range(0, self.bank.shape[0], 50000):
                        sim = flat @ self.bank[cs : cs + 50000].T
                        top_vals.append(torch.topk(sim, k=min(k, sim.shape[1]), dim=1, largest=True).values.float())
                    merged = torch.cat(top_vals, dim=1)
                    cos_dist = (1.0 - torch.topk(merged, k=k, dim=1, largest=True).values.mean(dim=1)).clamp(min=0.0)

                score_grid = cos_dist.reshape(b, 1, hf, wf).cpu()
                rb = np.stack(roi_list[start : start + batch_size], axis=0).astype(np.float32)
                roi_tok = F.interpolate(torch.from_numpy(rb)[:, None], size=(hf, wf), mode="nearest")
                score_grid_masked = score_grid * roi_tok
                num = F.interpolate(score_grid_masked, size=self.input_size, mode="bilinear", align_corners=False)
                den = F.interpolate(roi_tok, size=self.input_size, mode="bilinear", align_corners=False)
                up = torch.where(den > 1e-4, num / den.clamp(min=1e-4), torch.zeros_like(num))[:, 0].numpy()
                for j in range(b):
                    up[j] = np.where(roi_list[start + j], up[j], 0.0)
                outputs.append(up.astype(np.float32))
                if return_features:
                    token_grids.append(feats.cpu().numpy().astype(np.float32))
                    raw_grids.append(score_grid[:, 0].numpy().astype(np.float32))

        scores = np.concatenate(outputs, axis=0)
        if return_features:
            return scores, np.concatenate(token_grids, axis=0), np.concatenate(raw_grids, axis=0)
        return scores
