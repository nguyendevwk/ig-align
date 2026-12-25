"""DM-Spherical V1.2: Bounded spherical PEFT adapters, patient-safe ring buffer, anti-contraction loss,
edge-only guided filter (zero r_fine >= 0 shortcut), contrast-retention gate, and nested 5-fold patient OOF."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Sequence

import numpy as np

from ig_align.pillars import guided_image_filter_2d

try:
    import torch
    from torch import nn
    from torch.nn import functional as F

    _HAS_TORCH = True
    _MODULE_BASE = nn.Module
except ImportError:  # pragma: no cover - CPU-only .venv without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False
    _MODULE_BASE = object  # type: ignore[assignment]


def _require_torch(symbol: str) -> None:
    if not _HAS_TORCH:
        raise ImportError(f"PyTorch is required for {symbol}; run in .venv-gpu or a PyTorch environment.")


def count_trainable_params(*modules: Any) -> int:
    """Count total trainable parameters across one or more PyTorch modules."""
    _require_torch("count_trainable_params")
    seen: set[int] = set()
    total = 0
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                total += int(p.numel())
    return total


class BoundedSphericalAdapter(_MODULE_BASE):
    """Residual spherical MLP with bounded step size ``|alpha| <= alpha_max`` and clipped residual.

    Implements:
        ``f_hat = Normalize(f + alpha * clip(delta(f), clip_eps))``
        ``alpha = alpha_max * tanh(raw_alpha)``
    Accepts either ``(N, C)`` token matrices or ``(B, C, H, W)`` spatial feature grids.
    """

    def __init__(
        self,
        dim: int,
        bottleneck: int = 128,
        alpha_max: float = 0.20,
        clip_eps: float = 1.0,
        eps: float = 1e-8,
        init_raw_alpha: float = 0.05,
    ) -> None:
        _require_torch("BoundedSphericalAdapter")
        super().__init__()
        if int(dim) <= 0 or int(bottleneck) <= 0:
            raise ValueError(f"dim and bottleneck must be positive, got dim={dim}, bottleneck={bottleneck}")
        if not (0.0 < float(alpha_max) <= 1.0):
            raise ValueError(f"alpha_max must be in (0, 1], got {alpha_max}")
        if float(clip_eps) <= 0.0:
            raise ValueError(f"clip_eps must be positive, got {clip_eps}")

        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.alpha_max = float(alpha_max)
        self.clip_eps = float(clip_eps)
        self.eps = float(eps)

        self.down = nn.Linear(self.dim, self.bottleneck, bias=True)
        self.norm = nn.LayerNorm(self.bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(self.bottleneck, self.dim, bias=True)
        self.raw_alpha = nn.Parameter(torch.tensor(float(init_raw_alpha), dtype=torch.float32))

        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.bias)

    def effective_alpha(self) -> Any:
        """Return bounded step scalar ``alpha = alpha_max * tanh(raw_alpha)``."""
        return self.alpha_max * torch.tanh(self.raw_alpha)

    def freeze_for_inference(self) -> "BoundedSphericalAdapter":
        """Switch adapter to eval mode and disable gradients during scoring."""
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def _forward_tokens(self, f: Any) -> Any:
        f_unit = F.normalize(f.float(), p=2, dim=-1, eps=self.eps)
        delta = self.up(self.act(self.norm(self.down(f_unit))))
        delta_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=self.eps)
        scale = torch.clamp(self.clip_eps / delta_norm, max=1.0)
        delta_clipped = delta * scale
        alpha = self.effective_alpha()
        return F.normalize(f_unit + alpha * delta_clipped, p=2, dim=-1, eps=self.eps)

    def forward(self, x: Any) -> Any:
        if x.ndim == 4 and x.shape[1] == self.dim:
            b, c, h, w = x.shape
            tokens = x.permute(0, 2, 3, 1).reshape(-1, c)
            out = self._forward_tokens(tokens)
            return out.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        if x.shape[-1] == self.dim:
            return self._forward_tokens(x)
        raise ValueError(f"Input shape {tuple(x.shape)} incompatible with adapter dim={self.dim}")


class DualSphericalAdapter(_MODULE_BASE):
    """Paired ViT (DINOv2) + CNN (ConvNeXt V2) bounded spherical adapters with < 0.5M total params."""

    def __init__(
        self,
        vit_dim: int = 384,
        cnn_dim: int = 576,
        vit_bottleneck: int = 192,
        cnn_bottleneck: int = 128,
        alpha_max: float = 0.20,
        clip_eps: float = 1.0,
        max_total_params: int = 500_000,
    ) -> None:
        _require_torch("DualSphericalAdapter")
        super().__init__()
        self.g_vit = BoundedSphericalAdapter(
            dim=vit_dim,
            bottleneck=vit_bottleneck,
            alpha_max=alpha_max,
            clip_eps=clip_eps,
        )
        self.g_cnn = BoundedSphericalAdapter(
            dim=cnn_dim,
            bottleneck=cnn_bottleneck,
            alpha_max=alpha_max,
            clip_eps=clip_eps,
        )
        total = self.count_trainable_params()
        if max_total_params is not None and total >= int(max_total_params):
            raise ValueError(
                f"DualSphericalAdapter has {total:,} trainable params, violating < {int(max_total_params):,} limit."
            )

    def count_trainable_params(self) -> int:
        return count_trainable_params(self.g_vit, self.g_cnn)

    def freeze_for_inference(self) -> "DualSphericalAdapter":
        self.g_vit.freeze_for_inference()
        self.g_cnn.freeze_for_inference()
        return self


class PatientSafeRingBuffer:
    """MoCo-style stop-grad FIFO queue storing ``(features, patient_ids)`` with same-patient k-NN exclusion."""

    def __init__(self, capacity: int, dim: int, device: str = "cpu") -> None:
        _require_torch("PatientSafeRingBuffer")
        if int(capacity) <= 0 or int(dim) <= 0:
            raise ValueError(f"capacity and dim must be positive, got capacity={capacity}, dim={dim}")
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.device = torch.device(device)
        self.features = torch.zeros((self.capacity, self.dim), dtype=torch.float32, device=self.device)
        self.patient_codes = torch.full((self.capacity,), -1, dtype=torch.long, device=self.device)
        self._pid_to_code: dict[str, int] = {}
        self._ptr: int = 0
        self._size: int = 0

    @property
    def size(self) -> int:
        return self._size

    def _encode_pids(self, patient_ids: Sequence[str | int]) -> Any:
        codes = []
        for pid in patient_ids:
            key = str(pid)
            code = self._pid_to_code.get(key)
            if code is None:
                code = len(self._pid_to_code)
                self._pid_to_code[key] = code
            codes.append(code)
        return torch.tensor(codes, dtype=torch.long, device=self.device)

    def enqueue(self, features: Any, patient_ids: Sequence[str | int]) -> None:
        """Insert stop-grad L2-normalized features and their patient_ids into the FIFO ring buffer."""
        feats = F.normalize(features.detach().to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        n = int(feats.shape[0])
        if len(patient_ids) != n:
            raise ValueError(f"patient_ids length ({len(patient_ids)}) != features batch ({n})")
        if n == 0:
            return
        codes = self._encode_pids(patient_ids)

        if n >= self.capacity:
            self.features.copy_(feats[-self.capacity :])
            self.patient_codes.copy_(codes[-self.capacity :])
            self._ptr = 0
            self._size = self.capacity
            return

        end = self._ptr + n
        if end <= self.capacity:
            self.features[self._ptr : end].copy_(feats)
            self.patient_codes[self._ptr : end].copy_(codes)
        else:
            first = self.capacity - self._ptr
            second = n - first
            self.features[self._ptr :].copy_(feats[:first])
            self.patient_codes[self._ptr :].copy_(codes[:first])
            self.features[:second].copy_(feats[first:])
            self.patient_codes[:second].copy_(codes[first:])

        self._ptr = end % self.capacity
        self._size = min(self.capacity, self._size + n)

    def query_knn_excluding_patient(
        self,
        queries: Any,
        query_patient_ids: Sequence[str | int],
        k: int = 1,
        chunk_size: int = 4096,
    ) -> Any:
        """Differentiable cosine k-NN distance excluding ALL entries sharing a query's ``patient_id``."""
        if self._size == 0:
            raise ValueError("PatientSafeRingBuffer is empty; enqueue features before querying.")

        q = F.normalize(queries.to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        n_q = int(q.shape[0])
        if len(query_patient_ids) != n_q:
            raise ValueError(f"query_patient_ids length ({len(query_patient_ids)}) != queries ({n_q})")

        q_codes = self._encode_pids(query_patient_ids)
        bank_feats = self.features[: self._size]
        bank_codes = self.patient_codes[: self._size]

        # Validate that every query has at least 1 valid non-same-patient bank entry
        valid_counts = (q_codes[:, None] != bank_codes[None, :]).sum(dim=1)
        min_valid = int(valid_counts.min().item())
        if min_valid < 1:
            raise ValueError("At least one query has no non-same-patient entries in PatientSafeRingBuffer.")

        k_eff = min(int(k), min_valid)
        cs = max(1, int(chunk_size))

        if k_eff == 1:
            max_sim = torch.full((n_q,), -2.0, dtype=torch.float32, device=self.device)
            for s in range(0, self._size, cs):
                bf = bank_feats[s : s + cs]
                bc = bank_codes[s : s + cs]
                sim = torch.matmul(q, bf.T)
                same = q_codes[:, None] == bc[None, :]
                sim = sim.masked_fill(same, -2.0)
                max_sim = torch.maximum(max_sim, sim.max(dim=1).values)
            return (1.0 - max_sim).clamp(min=0.0)

        top_chunks = []
        for s in range(0, self._size, cs):
            bf = bank_feats[s : s + cs]
            bc = bank_codes[s : s + cs]
            sim = torch.matmul(q, bf.T)
            same = q_codes[:, None] == bc[None, :]
            sim = sim.masked_fill(same, -2.0)
            top_chunks.append(torch.topk(sim, k=min(k_eff, sim.shape[1]), dim=1, largest=True).values)
        merged = torch.cat(top_chunks, dim=1)
        topk_vals = torch.topk(merged, k=k_eff, dim=1, largest=True).values
        return (1.0 - topk_vals.mean(dim=1)).clamp(min=0.0)


def create_pseudo_anomaly_features(
    clean_feats: Any,
    patient_ids: Sequence[str | int],
    noise_scale: float = 0.65,
    generator: Any | None = None,
) -> Any:
    """Self-supervised local pseudo-anomaly generator (0 tumor labels): cross-patient patch swap + tangent perturbation."""
    _require_torch("create_pseudo_anomaly_features")
    f_unit = F.normalize(clean_feats.detach().float(), p=2, dim=-1, eps=1e-8)
    n, c = f_unit.shape
    pid_list = [str(p) for p in patient_ids]
    unique_pids = list(dict.fromkeys(pid_list))

    if len(unique_pids) >= 2:
        by_pid: dict[str, list[int]] = defaultdict(list)
        for idx, pid in enumerate(pid_list):
            by_pid[pid].append(idx)
        swap_indices = []
        for idx, pid in enumerate(pid_list):
            other_pids = [p for p in unique_pids if p != pid]
            chosen_pid = other_pids[idx % len(other_pids)]
            pool = by_pid[chosen_pid]
            swap_indices.append(pool[(idx * 7 + 3) % len(pool)])
        swapped = f_unit[torch.tensor(swap_indices, dtype=torch.long, device=f_unit.device)]
        noise = torch.randn(f_unit.shape, dtype=f_unit.dtype, device=f_unit.device, generator=generator)
        noise = noise - (noise * f_unit).sum(dim=-1, keepdim=True) * f_unit
        noise = F.normalize(noise, p=2, dim=-1, eps=1e-8)
        pert = F.normalize(0.6 * swapped + 0.4 * float(noise_scale) * noise, p=2, dim=-1, eps=1e-8)
        return pert

    # Fallback when batch contains a single patient: orthogonal tangent-plane perturbation
    noise = torch.randn(f_unit.shape, dtype=f_unit.dtype, device=f_unit.device, generator=generator)
    noise = noise - (noise * f_unit).sum(dim=-1, keepdim=True) * f_unit
    noise = F.normalize(noise, p=2, dim=-1, eps=1e-8)
    return F.normalize(f_unit + float(noise_scale) * noise, p=2, dim=-1, eps=1e-8)


def compute_dm_spherical_loss(
    f_hat_clean: Any,
    f_hat_noisy: Any,
    f_clean_frozen: Any,
    f_hat_pert: Any,
    ring_buffer: PatientSafeRingBuffer,
    patient_ids: Sequence[str | int],
    *,
    f_pert_frozen: Any = None,
    lambda_inv: float = 1.0,
    lambda_anc: float = 0.5,
    lambda_loc: float = 0.5,
    lambda_scale: float = 0.5,
    lambda_tail: float = 0.0,
    lambda_dist_preserve_pert: float | None = None,
    lambda_tail_normal: float = 0.0,
    tail_normal_quantile: float = 0.75,
    loss_flags: dict[str, bool] | None = None,
    m_loc: float = 0.22,
    tau0: float = 0.05,
    huber_delta: float = 0.25,
    k_neighbors: int = 1,
) -> tuple[Any, dict[str, float]]:
    """Compute DM-Spherical loss with explicit separation of every term:

    - ``L_inv``: cosine invariance between adapted noisy and adapted clean features.
    - ``L_anc``: anchor regularization keeping adapted clean close to frozen backbone clean features.
    - ``L_loc``: self-supervised local pseudo-anomaly repulsion with margin ``m_loc = 0.22`` (0 tumor labels).
    - ``L_scale``: anchor-fixed scale preservation Huber loss on log k-NN distance ratios using the frozen
      denominator ``d_knn(f_clean_frozen, B)`` from ``PatientSafeRingBuffer`` (excluding same-patient entries).
    - ``L_dist_preserve_pert`` (legacy alias ``lambda_tail``): preserves the k-NN distance ratio of
      pseudo-anomaly features ``f_hat_pert`` vs frozen ``f_pert_frozen`` to prevent anomaly contraction.
    - ``L_tail_normal``: true upper-tail normal-tissue W1 compression loss penalizing strictly the
      one-sided rightward excess ``relu(d_noisy - d_ref)`` on the top-(1-q) quantile of degraded
      normal tokens (directly aligning with Proposition 1 without over-suppressing median/lesion scores).
    """
    _require_torch("compute_dm_spherical_loss")
    flags = loss_flags or {}
    w_inv = float(lambda_inv) if flags.get("L_inv", True) else 0.0
    w_anc = float(lambda_anc) if flags.get("L_anc", True) else 0.0
    w_loc = float(lambda_loc) if flags.get("L_loc", True) else 0.0
    w_scale = float(lambda_scale) if flags.get("L_scale", True) else 0.0
    eff_pert = float(lambda_tail) if lambda_dist_preserve_pert is None else float(lambda_dist_preserve_pert)
    w_pert = eff_pert if flags.get("L_dist_preserve_pert", flags.get("L_tail", True)) else 0.0
    w_tail_norm = float(lambda_tail_normal) if flags.get("L_tail_normal", True) else 0.0

    f_c = F.normalize(f_hat_clean.float(), p=2, dim=-1, eps=1e-8)
    f_n = F.normalize(f_hat_noisy.float(), p=2, dim=-1, eps=1e-8)
    f_p = F.normalize(f_hat_pert.float(), p=2, dim=-1, eps=1e-8)
    f_ref = F.normalize(f_clean_frozen.detach().float(), p=2, dim=-1, eps=1e-8)

    l_inv = (1.0 - (f_n * f_c).sum(dim=-1)).mean()
    l_anc = (1.0 - (f_c * f_ref).sum(dim=-1)).mean()
    l_loc = F.relu(float(m_loc) - (1.0 - (f_p * f_c.detach()).sum(dim=-1))).mean()

    t0 = float(tau0)
    d_ref = None
    d_noisy = None
    if w_scale > 0.0 or w_tail_norm > 0.0:
        with torch.no_grad():
            d_ref = ring_buffer.query_knn_excluding_patient(f_ref, patient_ids, k=k_neighbors)
        d_noisy = ring_buffer.query_knn_excluding_patient(f_n, patient_ids, k=k_neighbors)

    if w_scale > 0.0 and d_ref is not None and d_noisy is not None:
        d_clean = ring_buffer.query_knn_excluding_patient(f_c, patient_ids, k=k_neighbors)
        log_ratio_noisy = torch.log((d_noisy + t0) / (d_ref + t0))
        log_ratio_clean = torch.log((d_clean + t0) / (d_ref + t0))
        zeros = torch.zeros_like(log_ratio_noisy)
        l_scale = (
            F.huber_loss(log_ratio_noisy, zeros, delta=float(huber_delta))
            + F.huber_loss(log_ratio_clean, zeros, delta=float(huber_delta))
        )
    else:
        l_scale = torch.zeros((), dtype=torch.float32, device=f_c.device)

    if w_pert > 0.0 and f_pert_frozen is not None:
        f_pert_ref = F.normalize(f_pert_frozen.detach().float(), p=2, dim=-1, eps=1e-8)
        with torch.no_grad():
            d_pert_ref = ring_buffer.query_knn_excluding_patient(f_pert_ref, patient_ids, k=k_neighbors)
        d_pert_noisy = ring_buffer.query_knn_excluding_patient(f_p, patient_ids, k=k_neighbors)
        log_ratio_pert = torch.log((d_pert_noisy + t0) / (d_pert_ref + t0))
        l_pert = F.huber_loss(log_ratio_pert, torch.zeros_like(log_ratio_pert), delta=float(huber_delta))
    else:
        l_pert = torch.zeros((), dtype=torch.float32, device=f_c.device)

    if w_tail_norm > 0.0 and d_ref is not None and d_noisy is not None:
        # One-sided rightward excess on the upper tail of degraded normal tokens only
        excess = F.relu(d_noisy - d_ref)
        q_thr = torch.quantile(d_noisy.detach(), float(tail_normal_quantile))
        tail_mask = d_noisy.detach() >= q_thr
        if bool(tail_mask.any()):
            l_tail_norm = F.huber_loss(excess[tail_mask], torch.zeros_like(excess[tail_mask]), delta=float(huber_delta))
        else:
            l_tail_norm = torch.zeros((), dtype=torch.float32, device=f_c.device)
    else:
        l_tail_norm = torch.zeros((), dtype=torch.float32, device=f_c.device)

    total = w_inv * l_inv + w_anc * l_anc + w_loc * l_loc + w_scale * l_scale + w_pert * l_pert + w_tail_norm * l_tail_norm
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_inv": float(l_inv.detach().item()),
        "loss_anc": float(l_anc.detach().item()),
        "loss_loc": float(l_loc.detach().item()),
        "loss_scale": float(l_scale.detach().item()),
        "loss_dist_preserve_pert": float(l_pert.detach().item()),
        "loss_tail": float(l_pert.detach().item()),
        "loss_tail_normal": float(l_tail_norm.detach().item()),
    }
    return total, metrics


def apply_edge_only_guided_filter(
    img: np.ndarray,
    score_map: np.ndarray,
    roi: np.ndarray,
    radius: int = 3,
    eps: float = 0.005,
) -> np.ndarray:
    """Zero-shortcut edge-preserving guided filter using ``guided_image_filter_2d`` WITHOUT ``r_fine >= 0``.

    Aligns anomaly score boundaries to image edges regardless of whether the anomaly is
    hyperintense or hypointense (sign-agnostic, zero brightness shortcut).
    """
    roi_b = np.asarray(roi, dtype=bool)
    s = np.asarray(score_map, dtype=np.float32)
    if not roi_b.any():
        return np.zeros_like(s, dtype=np.float32)
    guide = np.asarray(img, dtype=np.float32)
    filtered = guided_image_filter_2d(guide, np.where(roi_b, s, 0.0), radius=int(radius), eps=float(eps))
    return np.where(roi_b, np.maximum(filtered, 0.0), 0.0).astype(np.float32)


def compute_contrast_retention_ratio(
    d_tumor_clean: float | np.ndarray,
    d_normal_clean: float | np.ndarray,
    d_tumor_ric3: float | np.ndarray,
    d_normal_ric3: float | np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute anti-contraction Contrast-Retention Ratio:
        ``(d_tumor / d_normal)_ric3 / (d_tumor / d_normal)_clean``.

    DM-Spherical V1.2 Go/No-Go gate requires ``>= 0.90``.
    """
    tc = float(np.mean(d_tumor_clean))
    nc = float(np.mean(d_normal_clean))
    tr = float(np.mean(d_tumor_ric3))
    nr = float(np.mean(d_normal_ric3))
    ratio_clean = tc / max(nc, float(eps))
    ratio_ric3 = tr / max(nr, float(eps))
    return float(ratio_ric3 / max(ratio_clean, float(eps)))


class NestedPatientOOFCalibrator:
    """Strict patient-grouped K-fold nested OOF calibrator on the final 208x208 grid.

    Ensures held-out fold patients are completely unseen by both memory bank and adapter
    when estimating ``(mu_oof, sd_oof)``.
    """

    def __init__(self, n_folds: int = 5, seed: int = 2026) -> None:
        if int(n_folds) < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")
        self.n_folds = int(n_folds)
        self.seed = int(seed)
        self.mu_oof: float = 0.0
        self.sd_oof: float = 1.0
        self.fold_of_patient: dict[str, int] = {}

    def make_patient_folds(
        self,
        patient_ids: Sequence[str],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Partition slice indices strictly by ``patient_id`` into K disjoint folds."""
        pids = [str(p) for p in patient_ids]
        uniq_pids = sorted(set(pids))
        if len(uniq_pids) < 2:
            raise ValueError(f"Need at least 2 unique patients for patient OOF, got {len(uniq_pids)}")

        k_eff = min(self.n_folds, len(uniq_pids))
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(uniq_pids))
        shuffled_pids = [uniq_pids[int(i)] for i in perm]

        self.fold_of_patient = {pid: i % k_eff for i, pid in enumerate(shuffled_pids)}
        fold_arr = np.array([self.fold_of_patient[p] for p in pids], dtype=np.int64)

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for f in range(k_eff):
            val_idx = np.flatnonzero(fold_arr == f)
            train_idx = np.flatnonzero(fold_arr != f)
            train_pids = {pids[int(i)] for i in train_idx}
            val_pids = {pids[int(i)] for i in val_idx}
            if not train_pids.isdisjoint(val_pids):
                raise RuntimeError("Patient leakage detected between OOF train and val folds.")
            folds.append((train_idx, val_idx))
        return folds

    def fit_from_fold_scorer(
        self,
        patient_ids: Sequence[str],
        rois: list[np.ndarray],
        fold_scorer: Callable[[int, np.ndarray, np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, float, float]:
        """Run nested K-fold OOF scoring on the final 208x208 grid and fit ``(mu_oof, sd_oof)``.

        Args:
            patient_ids: Per-slice patient IDs (length N).
            rois: Per-slice boolean ROI masks at final resolution ``(H, W)`` (e.g. 208x208).
            fold_scorer: Callback ``(fold_id, train_idx, val_idx) -> val_score_maps`` returning
                ``(len(val_idx), H, W)`` float32 scores for the held-out fold patients.

        Returns:
            ``(oof_maps, mu_oof, sd_oof)``
        """
        n = len(patient_ids)
        if len(rois) != n:
            raise ValueError(f"rois length ({len(rois)}) != patient_ids length ({n})")
        h, w = rois[0].shape
        oof_maps = np.zeros((n, h, w), dtype=np.float32)
        seen = np.zeros(n, dtype=bool)

        folds = self.make_patient_folds(patient_ids)
        for fold_id, (train_idx, val_idx) in enumerate(folds):
            val_scores = np.asarray(fold_scorer(fold_id, train_idx, val_idx), dtype=np.float32)
            if val_scores.shape != (len(val_idx), h, w):
                raise ValueError(
                    f"fold_scorer returned shape {val_scores.shape}, expected {(len(val_idx), h, w)}"
                )
            for local_i, global_i in enumerate(val_idx):
                gi = int(global_i)
                oof_maps[gi] = np.where(rois[gi], val_scores[local_i], 0.0).astype(np.float32)
                seen[gi] = True

        if not seen.all():
            raise RuntimeError("NestedPatientOOFCalibrator did not cover all slices.")

        roi_stack = np.stack([np.asarray(r, dtype=bool) for r in rois], axis=0)
        roi_vals = oof_maps[roi_stack]
        if roi_vals.size == 0:
            self.mu_oof = 0.0
            self.sd_oof = 1.0
        else:
            self.mu_oof = float(roi_vals.mean())
            self.sd_oof = max(float(roi_vals.std()), 1e-6)
        return oof_maps, self.mu_oof, self.sd_oof

    def standardize(
        self,
        score_maps: np.ndarray,
        rois: list[np.ndarray],
        offset: float = 3.0,
    ) -> np.ndarray:
        """Standardize 208x208 score maps using nested OOF ``(mu_oof, sd_oof)``."""
        arr = np.asarray(score_maps, dtype=np.float32)
        out = np.zeros_like(arr, dtype=np.float32)
        for i, roi in enumerate(rois):
            roi_b = np.asarray(roi, dtype=bool)
            z = ((arr[i] - self.mu_oof) / self.sd_oof) + float(offset)
            out[i] = np.where(roi_b, np.maximum(z, 0.0), 0.0).astype(np.float32)
        return out


# =============================================================================
# DM-Spherical V3: Noise-Aware Gated Fusion + Region-Gated Pixel Refinement
# (Kept strictly separate from V1.2; zero r_fine >= 0 or raw FLAIR shortcut)
# =============================================================================


def extract_slice_noise_statistics(
    img: np.ndarray,
    vit_map: np.ndarray,
    cnn_map: np.ndarray,
    roi: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Extract 4 scale-free, sign-agnostic slice noise & manifold dispersion statistics.

    Features (all strictly inside ``roi``, zero brightness shortcut):
      0. High-frequency Laplacian MAD / ROI-IQR ratio (Rician vs blur indicator).
      1. Local 3x3 gradient-magnitude / ROI-std ratio (fine-grained speckle indicator).
      2. Log dispersion ratio ``log((std_roi(vit) + eps) / (std_roi(cnn) + eps))``.
      3. Log upper-tail contrast ratio ``log((P99 - P50)_vit / (P99 - P50)_cnn)``.
    """
    from scipy.ndimage import binary_erosion, sobel

    img_f = np.asarray(img, dtype=np.float32)
    vit_f = np.asarray(vit_map, dtype=np.float32)
    cnn_f = np.asarray(cnn_map, dtype=np.float32)
    roi_b = np.asarray(roi, dtype=bool)
    if not roi_b.any():
        return np.zeros((4,), dtype=np.float32)

    interior = binary_erosion(roi_b, iterations=2)
    if not interior.any():
        interior = roi_b

    # 1. 4-neighbor high-frequency Laplacian MAD normalized by ROI IQR
    lap = np.zeros_like(img_f, dtype=np.float32)
    lap[1:-1, 1:-1] = img_f[1:-1, 1:-1] - 0.25 * (
        img_f[:-2, 1:-1] + img_f[2:, 1:-1] + img_f[1:-1, :-2] + img_f[1:-1, 2:]
    )
    lap_vals = lap[interior]
    lap_mad = float(np.median(np.abs(lap_vals - np.median(lap_vals))))
    roi_vals = img_f[interior]
    roi_iqr = float(np.percentile(roi_vals, 75) - np.percentile(roi_vals, 25))
    feat_lap = float(np.log1p(lap_mad / max(roi_iqr, float(eps))))

    # 2. Local gradient magnitude relative to ROI std
    gx = sobel(img_f, axis=1, mode="reflect")
    gy = sobel(img_f, axis=0, mode="reflect")
    gmag = np.hypot(gx, gy)[interior]
    roi_std = float(np.std(roi_vals))
    feat_grad = float(np.log1p(float(np.median(gmag)) / max(roi_std, float(eps))))

    # 3 & 4. ViT vs CNN manifold dispersion and upper-tail contrast ratios
    vit_r = vit_f[roi_b]
    cnn_r = cnn_f[roi_b]
    vit_std = float(np.std(vit_r))
    cnn_std = float(np.std(cnn_r))
    feat_std_ratio = float(np.log((vit_std + float(eps)) / (cnn_std + float(eps))))

    vit_tail = float(np.percentile(vit_r, 99) - np.median(vit_r))
    cnn_tail = float(np.percentile(cnn_r, 99) - np.median(cnn_r))
    feat_tail_ratio = float(np.log((max(vit_tail, 0.0) + float(eps)) / (max(cnn_tail, 0.0) + float(eps))))

    stats = np.array([feat_lap, feat_grad, feat_std_ratio, feat_tail_ratio], dtype=np.float32)
    return np.nan_to_num(stats, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)


class NoiseAwareDualManifoldGate(_MODULE_BASE):
    """Ultra-lightweight learnable gate ``g(x) in (0, 1)`` modulating ViT vs CNN fusion per slice."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 32,
        init_vit_weight: float = 0.55,
    ) -> None:
        _require_torch("NoiseAwareDualManifoldGate")
        super().__init__()
        if int(in_features) <= 0 or int(hidden_dim) <= 0:
            raise ValueError(f"in_features and hidden_dim must be positive, got {in_features}, {hidden_dim}")
        p_init = float(np.clip(init_vit_weight, 0.05, 0.95))
        bias_init = float(np.log(p_init / (1.0 - p_init)))

        self.net = nn.Sequential(
            nn.Linear(int(in_features), int(hidden_dim), bias=True),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1, bias=True),
        )
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.normal_(self.net[2].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.net[2].bias, bias_init)

    def freeze_for_inference(self) -> "NoiseAwareDualManifoldGate":
        """Switch gate to eval mode and disable gradients."""
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def forward(self, stats: Any) -> Any:
        logits = self.net(stats.float())
        return torch.sigmoid(logits).squeeze(-1)


def fuse_noise_aware_dual_manifold(
    vit_map: np.ndarray,
    cnn_map: np.ndarray,
    gate_weight: float,
    roi: np.ndarray,
) -> np.ndarray:
    """Fuse ViT and CNN manifold maps dynamically: ``g * S_vit + (1 - g) * S_cnn`` inside ROI."""
    g = float(np.clip(gate_weight, 0.0, 1.0))
    roi_b = np.asarray(roi, dtype=bool)
    vit_f = np.asarray(vit_map, dtype=np.float32)
    cnn_f = np.asarray(cnn_map, dtype=np.float32)
    fused = g * vit_f + (1.0 - g) * cnn_f
    return np.where(roi_b, np.maximum(fused, 0.0), 0.0).astype(np.float32)


def apply_region_gated_pixel_refinement(
    region_score_map: np.ndarray,
    cnn_early_cos_dist_map: np.ndarray,
    roi: np.ndarray,
    *,
    gate_quantile: float = 0.85,
    gate_threshold: float | None = None,
    dilate_radius: int = 2,
    refine_blend: float = 0.45,
    bg_attenuation: float = 0.20,
    eps: float = 1e-6,
) -> np.ndarray:
    """Region-Gated Pixel Refinement (zero raw FLAIR intensity or ``r_fine >= 0`` shortcut).

    1. Uses the noise-robust topological region map ``region_score_map`` to open a spatial
       region gate (dilated by ``dilate_radius``) that suppresses FPs on healthy tissue.
    2. Inside the opened gate, sharpens pixel localization by blending with the early-CNN
       cosine distance map ``cnn_early_cos_dist_map`` (matched in scale to ``region_score_map``).
    """
    from scipy.ndimage import binary_dilation, generate_binary_structure, iterate_structure

    reg = np.asarray(region_score_map, dtype=np.float32)
    cnn_early = np.asarray(cnn_early_cos_dist_map, dtype=np.float32)
    roi_b = np.asarray(roi, dtype=bool)
    if not roi_b.any():
        return np.zeros_like(reg, dtype=np.float32)

    reg_roi = np.where(roi_b, np.maximum(reg, 0.0), 0.0)
    reg_vals = reg_roi[roi_b]
    reg_med = float(np.median(reg_vals))
    if gate_threshold is not None:
        thr = float(gate_threshold)
        gate_seed = (reg_roi >= thr) & roi_b
    else:
        q_thr = float(np.quantile(reg_vals, float(gate_quantile)))
        if q_thr <= reg_med + float(eps):
            gate_seed = (reg_roi > reg_med + float(eps)) & roi_b
        else:
            gate_seed = (reg_roi >= q_thr) & roi_b
    if int(dilate_radius) > 0 and gate_seed.any():
        struct = iterate_structure(generate_binary_structure(2, 1), int(dilate_radius))
        gate_mask = binary_dilation(gate_seed, structure=struct) & roi_b
    else:
        gate_mask = gate_seed

    # Robustly align early-CNN cosine distance scale to region_score_map inside ROI
    cnn_roi = np.where(roi_b, np.maximum(cnn_early, 0.0), 0.0)
    cnn_vals = cnn_roi[roi_b]
    reg_med = float(np.median(reg_vals))
    reg_mad = max(float(np.median(np.abs(reg_vals - reg_med))), float(eps))
    cnn_med = float(np.median(cnn_vals))
    cnn_mad = max(float(np.median(np.abs(cnn_vals - cnn_med))), float(eps))
    cnn_aligned = np.maximum(((cnn_roi - cnn_med) / cnn_mad) * reg_mad + reg_med, 0.0).astype(np.float32)

    lam = float(np.clip(refine_blend, 0.0, 1.0))
    bg = float(np.clip(bg_attenuation, 0.0, 1.0))
    inside_refined = (1.0 - lam) * reg_roi + lam * cnn_aligned
    out = np.where(gate_mask, inside_refined, bg * reg_roi)
    return np.where(roi_b, np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)


class DualManifoldSphericalV3(_MODULE_BASE):
    """DM-Spherical V3 module bundling ``DualSphericalAdapter`` + ``NoiseAwareDualManifoldGate`` (< 0.5M params)."""

    def __init__(
        self,
        vit_dim: int = 384,
        cnn_dim: int = 576,
        vit_bottleneck: int = 192,
        cnn_bottleneck: int = 128,
        alpha_max: float = 0.20,
        clip_eps: float = 1.0,
        gate_hidden_dim: int = 32,
        init_vit_weight: float = 0.55,
        max_total_params: int = 500_000,
    ) -> None:
        _require_torch("DualManifoldSphericalV3")
        super().__init__()
        self.adapters = DualSphericalAdapter(
            vit_dim=vit_dim,
            cnn_dim=cnn_dim,
            vit_bottleneck=vit_bottleneck,
            cnn_bottleneck=cnn_bottleneck,
            alpha_max=alpha_max,
            clip_eps=clip_eps,
            max_total_params=max_total_params,
        )
        self.fusion_gate = NoiseAwareDualManifoldGate(
            in_features=4,
            hidden_dim=gate_hidden_dim,
            init_vit_weight=init_vit_weight,
        )
        total = self.count_trainable_params()
        if max_total_params is not None and total >= int(max_total_params):
            raise ValueError(
                f"DualManifoldSphericalV3 has {total:,} trainable params, violating < {int(max_total_params):,} limit."
            )

    def count_trainable_params(self) -> int:
        return count_trainable_params(self.adapters, self.fusion_gate)

    def freeze_for_inference(self) -> "DualManifoldSphericalV3":
        self.adapters.freeze_for_inference()
        self.fusion_gate.freeze_for_inference()
        return self

    def compute_gate_weights(
        self,
        imgs: np.ndarray,
        vit_maps: np.ndarray,
        cnn_maps: np.ndarray,
        rois: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Compute per-slice dynamic fusion weights ``g(x) in (0, 1)``."""
        stats_arr = np.stack(
            [extract_slice_noise_statistics(imgs[i], vit_maps[i], cnn_maps[i], rois[i]) for i in range(len(imgs))],
            axis=0,
        )
        device = next(self.fusion_gate.parameters()).device
        with torch.no_grad():
            t = torch.from_numpy(stats_arr).to(device=device, dtype=torch.float32)
            weights = self.fusion_gate(t).detach().cpu().numpy().astype(np.float32)
        return np.nan_to_num(weights, nan=0.5, posinf=1.0, neginf=0.0)

    def predict_refined_maps(
        self,
        imgs: np.ndarray,
        vit_maps: np.ndarray,
        cnn_maps: np.ndarray,
        cnn_early_cos_maps: np.ndarray,
        rois: Sequence[np.ndarray],
        *,
        topo_postprocess_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        gate_quantile: float = 0.85,
        gate_threshold: float | None = None,
        dilate_radius: int = 2,
        refine_blend: float = 0.45,
        bg_attenuation: float = 0.20,
    ) -> dict[str, np.ndarray]:
        """Run V3 Noise-Aware Gated Fusion -> (optional 0D Topo) -> Region-Gated Pixel Refinement."""
        n, h, w = vit_maps.shape
        gate_weights = self.compute_gate_weights(imgs, vit_maps, cnn_maps, rois)
        fused_maps = np.zeros((n, h, w), dtype=np.float32)
        region_maps = np.zeros((n, h, w), dtype=np.float32)
        refined_maps = np.zeros((n, h, w), dtype=np.float32)

        for i in range(n):
            fused = fuse_noise_aware_dual_manifold(vit_maps[i], cnn_maps[i], float(gate_weights[i]), rois[i])
            fused_maps[i] = fused
            reg_i = topo_postprocess_fn(fused, np.asarray(rois[i], dtype=bool)) if topo_postprocess_fn else fused
            region_maps[i] = reg_i
            refined_maps[i] = apply_region_gated_pixel_refinement(
                reg_i,
                cnn_early_cos_maps[i],
                rois[i],
                gate_quantile=gate_quantile,
                gate_threshold=gate_threshold,
                dilate_radius=dilate_radius,
                refine_blend=refine_blend,
                bg_attenuation=bg_attenuation,
            )

        return {
            "gate_weights": gate_weights,
            "fused_maps": fused_maps,
            "det_scores": region_maps,
            "seg_scores": refined_maps,
        }


# =============================================================================
# Geometric PEFT on S^{C-1} (Blind Descriptor + Tangent Exp + Cayley SO(C))
# =============================================================================


def compute_blind_degradation_descriptor(
    img_2d: np.ndarray,
    roi_2d: np.ndarray,
    raw_vit_tokens: np.ndarray | None = None,
    clean_feat_centroid: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Extract 3D blind degradation descriptor ``s(x) = [s_hf, s_edge, s_feat]`` (zero noise labels).

    - ``s_hf``: HH-wavelet MAD / 0.6745 inside eroded brain ROI (captures Rician noise).
    - ``s_edge``: Normalized edge energy / Laplacian variance ratio inside ROI (captures Blur & Motion).
    - ``s_feat``: Mean cosine distance of slice's raw DINOv2 ROI tokens to clean train centroid (captures Bias/domain shift).
    """
    from scipy.ndimage import binary_erosion, sobel

    img = np.asarray(img_2d, dtype=np.float32)
    roi = np.asarray(roi_2d, dtype=bool)
    if not roi.any():
        return np.zeros((3,), dtype=np.float32)

    interior = binary_erosion(roi, iterations=2)
    if not interior.any():
        interior = roi

    # 1. HH-wavelet subband MAD / 0.6745
    h2, w2 = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    sub = img[:h2, :w2]
    hh = 0.5 * (sub[0::2, 0::2] - sub[0::2, 1::2] - sub[1::2, 0::2] + sub[1::2, 1::2])
    hh_roi = interior[:h2:2, :w2:2]
    if hh_roi.any():
        hh_vals = hh[hh_roi]
        hh_mad = float(np.median(np.abs(hh_vals - np.median(hh_vals))))
        s_hf = float(hh_mad / 0.6745)
    else:
        s_hf = 0.0

    # 2. Edge energy / normalized Laplacian variance ratio
    gx = sobel(img, axis=1, mode="reflect")
    gy = sobel(img, axis=0, mode="reflect")
    edge_energy = float(np.mean((gx[interior] ** 2) + (gy[interior] ** 2)))
    lap = np.zeros_like(img, dtype=np.float32)
    lap[1:-1, 1:-1] = img[1:-1, 1:-1] - 0.25 * (
        img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:]
    )
    lap_var = float(np.var(lap[interior]))
    s_edge = float(np.log1p(edge_energy / max(lap_var, float(eps))))

    # 3. Mean cosine distance to clean train DINOv2 centroid
    if raw_vit_tokens is not None and clean_feat_centroid is not None and len(raw_vit_tokens) > 0:
        toks = np.asarray(raw_vit_tokens, dtype=np.float32)
        toks = toks / np.maximum(np.linalg.norm(toks, axis=-1, keepdims=True), float(eps))
        cent = np.asarray(clean_feat_centroid, dtype=np.float32)
        cent = cent / max(float(np.linalg.norm(cent)), float(eps))
        s_feat = float(np.mean(1.0 - np.dot(toks, cent)))
    else:
        s_feat = 0.0

    out = np.array([s_hf, s_edge, s_feat], dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


class BlindDegradationDescriptorStats:
    """Fits and locks clean train_4211 mean/std and DINOv2 centroid for blind s(x) normalization."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.clean_feat_centroid: np.ndarray | None = None
        self.mean: np.ndarray = np.zeros((3,), dtype=np.float32)
        self.std: np.ndarray = np.ones((3,), dtype=np.float32)

    def fit(
        self,
        imgs: np.ndarray,
        rois: Sequence[np.ndarray],
        tokens_per_slice: Sequence[np.ndarray] | None = None,
    ) -> "BlindDegradationDescriptorStats":
        if tokens_per_slice is not None and len(tokens_per_slice) > 0:
            valid = [np.asarray(t, dtype=np.float32) for t in tokens_per_slice if len(t) > 0]
            if valid:
                cat = np.concatenate(valid, axis=0)
                cent = cat.mean(axis=0)
                self.clean_feat_centroid = (cent / max(float(np.linalg.norm(cent)), self.eps)).astype(np.float32)

        raw = np.stack(
            [
                compute_blind_degradation_descriptor(
                    imgs[i],
                    rois[i],
                    raw_vit_tokens=tokens_per_slice[i] if tokens_per_slice is not None else None,
                    clean_feat_centroid=self.clean_feat_centroid,
                    eps=self.eps,
                )
                for i in range(len(imgs))
            ],
            axis=0,
        )
        self.mean = raw.mean(axis=0).astype(np.float32)
        self.std = np.maximum(raw.std(axis=0), 1e-4).astype(np.float32)
        return self

    def transform(
        self,
        imgs: np.ndarray,
        rois: Sequence[np.ndarray],
        tokens_per_slice: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        raw = np.stack(
            [
                compute_blind_degradation_descriptor(
                    imgs[i],
                    rois[i],
                    raw_vit_tokens=tokens_per_slice[i] if tokens_per_slice is not None else None,
                    clean_feat_centroid=self.clean_feat_centroid,
                    eps=self.eps,
                )
                for i in range(len(imgs))
            ],
            axis=0,
        )
        normed = (raw - self.mean[None, :]) / self.std[None, :]
        return np.nan_to_num(normed, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)


def compute_site_invariant_descriptor(img: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Compute dimensionless 2D site-invariant degradation descriptor ``[s_nsr, s_hf_ratio]``."""
    from scipy.ndimage import binary_erosion

    arr = np.asarray(img, dtype=np.float32)
    roi_b = np.asarray(roi, dtype=bool)
    if not roi_b.any():
        return np.zeros((2,), dtype=np.float32)

    roi_inner = binary_erosion(roi_b, iterations=2)
    if int(roi_inner.sum()) < 16:
        roi_inner = roi_b

    h, w = arr.shape[:2]
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    a = arr[:h2:2, :w2:2]
    b = arr[:h2:2, 1:w2:2]
    c = arr[1:h2:2, :w2:2]
    d = arr[1:h2:2, 1:w2:2]
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a + b - c - d)
    hl = 0.5 * (a - b + c - d)
    hh = 0.5 * (a - b - c + d)

    r_sub = roi_inner[:h2, :w2]
    mask_2x2 = r_sub[0::2, 0::2] & r_sub[0::2, 1::2] & r_sub[1::2, 0::2] & r_sub[1::2, 1::2]
    if int(mask_2x2.sum()) < 4:
        mask_2x2 = r_sub[0::2, 0::2]
    if int(mask_2x2.sum()) == 0:
        return np.zeros((2,), dtype=np.float32)

    hh_vals = hh[mask_2x2]
    hh_med = float(np.median(hh_vals))
    hh_mad = float(np.median(np.abs(hh_vals - hh_med))) / 0.6745

    roi_vals = arr[roi_inner]
    iqr = float(np.percentile(roi_vals, 75) - np.percentile(roi_vals, 25))
    s_nsr = hh_mad / max(iqr, 1e-4)

    e_ll = float(np.mean(ll[mask_2x2] ** 2))
    e_lh = float(np.mean(lh[mask_2x2] ** 2))
    e_hl = float(np.mean(hl[mask_2x2] ** 2))
    e_hh = float(np.mean(hh_vals ** 2))
    s_hf_ratio = e_hh / max(e_ll + e_lh + e_hl + e_hh, 1e-6)
    return np.array([s_nsr, s_hf_ratio], dtype=np.float32)


class SiteInvariantDegradationDescriptor:
    """Fits clean train_4211 (mean, std) for dimensionless ``s_inv(x) in R^2`` with [-3, clip_max] clipping."""

    def __init__(self, clip_max: float = 6.0) -> None:
        self.clip_max = float(clip_max)
        self.mean: np.ndarray = np.zeros((2,), dtype=np.float32)
        self.std: np.ndarray = np.ones((2,), dtype=np.float32)

    def fit(self, imgs: np.ndarray, rois: Sequence[np.ndarray]) -> "SiteInvariantDegradationDescriptor":
        raw = np.stack([compute_site_invariant_descriptor(imgs[i], rois[i]) for i in range(len(imgs))], axis=0)
        self.mean = raw.mean(axis=0).astype(np.float32)
        self.std = np.maximum(raw.std(axis=0), 1e-6).astype(np.float32)
        return self

    def transform(self, imgs: np.ndarray, rois: Sequence[np.ndarray]) -> np.ndarray:
        raw = np.stack([compute_site_invariant_descriptor(imgs[i], rois[i]) for i in range(len(imgs))], axis=0)
        normed = (raw - self.mean[None, :]) / self.std[None, :]
        normed = np.nan_to_num(normed, nan=0.0, posinf=self.clip_max, neginf=-3.0)
        return np.clip(normed, -3.0, self.clip_max).astype(np.float32)


class DegradationGate(_MODULE_BASE):
    """Lightweight conditional gate mapping ``s(x) in R^3`` to ``(alpha(s), beta(s))``."""

    def __init__(
        self,
        in_dim: int = 3,
        hidden: int = 16,
        theta_max: float = 0.45,
        beta_max: float = 0.50,
        alpha_bias_init: float = -3.0,
        beta_head_std: float = 0.01,
    ) -> None:
        _require_torch("DegradationGate")
        super().__init__()
        self.theta_max = float(theta_max)
        self.beta_max = float(beta_max)
        self.mlp_alpha = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden), bias=True),
            nn.GELU(),
            nn.Linear(int(hidden), 1, bias=True),
        )
        self.mlp_beta = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden), bias=True),
            nn.GELU(),
            nn.Linear(int(hidden), 1, bias=True),
        )
        for mlp, b_init, head_std in (
            (self.mlp_alpha, float(alpha_bias_init), 0.01),
            (self.mlp_beta, 0.0, float(beta_head_std)),
        ):
            nn.init.xavier_uniform_(mlp[0].weight)
            nn.init.zeros_(mlp[0].bias)
            nn.init.normal_(mlp[2].weight, mean=0.0, std=head_std)
            nn.init.constant_(mlp[2].bias, b_init)

    def freeze_for_inference(self) -> "DegradationGate":
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def forward(self, s: Any) -> tuple[Any, Any]:
        sf = s.float()
        alpha = self.theta_max * torch.sigmoid(self.mlp_alpha(sf)).squeeze(-1)
        beta = self.beta_max * torch.tanh(self.mlp_beta(sf)).squeeze(-1)
        return alpha, beta


class TangentExpSphericalAdapter(_MODULE_BASE):
    """Exact Tangent-Space Projection + Exponential Map on ``S^{C-1}`` (Option A)."""

    def __init__(
        self,
        dim: int = 384,
        bottleneck: int = 192,
        theta_max: float = 0.25,
        clip_eps: float = 1.0,
        conditional: bool = False,
        eps: float = 1e-8,
        init_raw_alpha: float = -3.0,
    ) -> None:
        _require_torch("TangentExpSphericalAdapter")
        super().__init__()
        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.theta_max = float(theta_max)
        self.clip_eps = float(clip_eps)
        self.conditional = bool(conditional)
        self.eps = float(eps)

        self.down = nn.Linear(self.dim, self.bottleneck, bias=True)
        self.norm = nn.LayerNorm(self.bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(self.bottleneck, self.dim, bias=True)
        if not self.conditional:
            self.raw_alpha = nn.Parameter(torch.tensor(float(init_raw_alpha), dtype=torch.float32))
        else:
            self.raw_alpha = None

        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.bias)

    def effective_alpha(self, alpha_cond: Any | None = None) -> Any:
        if self.conditional:
            if alpha_cond is None:
                raise ValueError("alpha_cond must be provided when conditional=True")
            return alpha_cond
        return self.theta_max * torch.sigmoid(self.raw_alpha)

    def freeze_for_inference(self) -> "TangentExpSphericalAdapter":
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def _exp_map(self, f: Any, alpha_val: Any | None = None) -> Any:
        import math

        f_unit = F.normalize(f.float(), p=2, dim=-1, eps=self.eps)
        delta = self.up(self.act(self.norm(self.down(f_unit))))
        # Tangent-plane projection: v perp f_unit
        v = delta - (delta * f_unit).sum(dim=-1, keepdim=True) * f_unit
        v_norm = v.norm(p=2, dim=-1, keepdim=True)
        v_tilde = v / torch.clamp(v_norm / self.clip_eps, min=1.0)

        alpha = self.effective_alpha(alpha_val)
        while alpha.ndim < v_tilde.ndim:
            alpha = alpha.unsqueeze(-1)
        u = alpha * v_tilde
        theta = torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-12)
        # torch.sinc(theta / pi) == sin(theta) / theta with exact finite gradient at 0
        out = torch.cos(theta) * f_unit + torch.sinc(theta / math.pi) * u
        return F.normalize(out, p=2, dim=-1, eps=self.eps)

    def forward(self, x: Any, alpha_cond: Any | None = None) -> Any:
        if x.ndim == 4 and x.shape[1] == self.dim:
            b, c, h, w = x.shape
            tokens = x.permute(0, 2, 3, 1).reshape(-1, c)
            ac = alpha_cond.repeat_interleave(h * w) if (alpha_cond is not None and alpha_cond.ndim == 1 and len(alpha_cond) == b) else alpha_cond
            out = self._exp_map(tokens, ac)
            return out.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        if x.shape[-1] == self.dim:
            return self._exp_map(x, alpha_cond)
        raise ValueError(f"Input shape {tuple(x.shape)} incompatible with dim={self.dim}")


class NoiseConditionedOrthogonalAdapter(_MODULE_BASE):
    """Low-rank Cayley-Woodbury orthogonal rotation ``R(s) in SO(C)`` (Option B)."""

    def __init__(self, dim: int = 384, rank: int = 16, eps: float = 1e-8) -> None:
        _require_torch("NoiseConditionedOrthogonalAdapter")
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.eps = float(eps)
        self.U = nn.Parameter(torch.randn(self.dim, self.rank, dtype=torch.float32) * 0.02)
        self.V = nn.Parameter(torch.randn(self.dim, self.rank, dtype=torch.float32) * 0.02)

    def freeze_for_inference(self) -> "NoiseConditionedOrthogonalAdapter":
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def build_matrix(self, beta: float | Any) -> Any:
        """Explicit ``(C, C)`` orthogonal matrix ``R(beta)`` for diagnostics & unit tests."""
        b = float(beta.item()) if hasattr(beta, "item") else float(beta)
        p = torch.cat([self.U, -self.V], dim=1)  # (C, 2r)
        q = torch.cat([self.V, self.U], dim=1)   # (C, 2r)
        eye_2r = torch.eye(2 * self.rank, dtype=p.dtype, device=p.device)
        m = eye_2r - b * (q.T @ p)
        inv_q = torch.linalg.solve(m, q.T)
        eye_c = torch.eye(self.dim, dtype=p.dtype, device=p.device)
        return eye_c + 2.0 * b * (p @ inv_q)

    def _apply_tokens(self, tokens: Any, beta: Any) -> Any:
        # tokens: (N, C), beta: scalar or (N,)
        p = torch.cat([self.U, -self.V], dim=1)  # (C, 2r)
        q = torch.cat([self.V, self.U], dim=1)   # (C, 2r)
        eye_2r = torch.eye(2 * self.rank, dtype=p.dtype, device=p.device)
        qtp = q.T @ p  # (2r, 2r)
        qt_f = tokens.float() @ q  # (N, 2r)

        if not torch.is_tensor(beta):
            b_t = torch.tensor(float(beta), dtype=p.dtype, device=p.device)
        else:
            b_t = beta.float()

        if b_t.ndim == 0:
            m = eye_2r - b_t * qtp
            try:
                z = torch.linalg.solve(m, qt_f.T).T
            except RuntimeError:
                z = torch.linalg.solve(m.cpu(), qt_f.T.cpu()).T.to(device=p.device)
            out = tokens.float() + 2.0 * b_t * (z @ p.T)
            return F.normalize(out, p=2, dim=-1, eps=self.eps)

        m = eye_2r.unsqueeze(0) - b_t.view(-1, 1, 1) * qtp.unsqueeze(0)  # (N, 2r, 2r)
        try:
            z = torch.linalg.solve(m, qt_f.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            z = torch.linalg.solve(m.cpu(), qt_f.unsqueeze(-1).cpu()).squeeze(-1).to(device=p.device)
        out = tokens.float() + 2.0 * b_t.unsqueeze(-1) * (z @ p.T)
        return F.normalize(out, p=2, dim=-1, eps=self.eps)

    def forward(self, x: Any, beta: Any = 0.0) -> Any:
        if x.ndim == 4 and x.shape[1] == self.dim:
            b, c, h, w = x.shape
            tokens = x.permute(0, 2, 3, 1).reshape(-1, c)
            bt = beta.repeat_interleave(h * w) if (torch.is_tensor(beta) and beta.ndim == 1 and len(beta) == b) else beta
            out = self._apply_tokens(tokens, bt)
            return out.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        if x.shape[-1] == self.dim:
            return self._apply_tokens(x, beta)
        raise ValueError(f"Input shape {tuple(x.shape)} incompatible with dim={self.dim}")


class TangentOrthogonalSphericalAdapter(_MODULE_BASE):
    """Combined Geometric PEFT (Option C): ``Exp_{R(s)f}(alpha(s) * v_tilde(R(s)f))`` (< 200k params)."""

    def __init__(
        self,
        dim: int = 384,
        bottleneck: int = 192,
        rank: int = 16,
        theta_max: float = 0.45,
        beta_max: float = 0.50,
        clip_eps: float = 1.0,
        gate_hidden: int = 16,
        gate_in_dim: int = 3,
        alpha_bias_init: float = -3.0,
        beta_head_std: float = 0.01,
        max_total_params: int = 200_000,
        unconditional_gate: bool = False,
    ) -> None:
        _require_torch("TangentOrthogonalSphericalAdapter")
        super().__init__()
        self.dim = int(dim)
        self.unconditional_gate = bool(unconditional_gate)
        self.gate = DegradationGate(
            in_dim=int(gate_in_dim),
            hidden=gate_hidden,
            theta_max=theta_max,
            beta_max=beta_max,
            alpha_bias_init=alpha_bias_init,
            beta_head_std=beta_head_std,
        )
        self.ortho = NoiseConditionedOrthogonalAdapter(dim=dim, rank=rank)
        self.tangent = TangentExpSphericalAdapter(
            dim=dim, bottleneck=bottleneck, theta_max=theta_max, clip_eps=clip_eps, conditional=True
        )
        total = self.count_trainable_params()
        if max_total_params is not None and total >= int(max_total_params):
            raise ValueError(
                f"TangentOrthogonalSphericalAdapter has {total:,} params, violating < {int(max_total_params):,} limit."
            )

    def count_trainable_params(self) -> int:
        return count_trainable_params(self.gate, self.ortho, self.tangent)

    def freeze_for_inference(self) -> "TangentOrthogonalSphericalAdapter":
        self.gate.freeze_for_inference()
        self.ortho.freeze_for_inference()
        self.tangent.freeze_for_inference()
        return self

    def forward(self, x: Any, s: Any) -> Any:
        s_in = torch.zeros_like(s) if self.unconditional_gate else s
        alpha_s, beta_s = self.gate(s_in)
        f_rot = self.ortho(x, beta_s)
        return self.tangent(f_rot, alpha_s)


class EuclideanLoRASphericalControl(_MODULE_BASE):
    """Parameter-matched (~161K params) unconstrained Euclidean bottleneck/LoRA adapter control.

    Replaces both Cayley-Woodbury SO(C) rotation and Riemannian tangent Exp map with a standard
    unconstrained residual MLP + L2 output projection, enabling fair ablation B1 and LoRA baseline.
    """

    def __init__(self, dim: int = 384, bottleneck: int = 208, eps: float = 1e-8) -> None:
        _require_torch("EuclideanLoRASphericalControl")
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.down = nn.Linear(self.dim, int(bottleneck), bias=True)
        self.norm = nn.LayerNorm(int(bottleneck))
        self.act = nn.GELU()
        self.up = nn.Linear(int(bottleneck), self.dim, bias=True)
        self.scale = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.up.bias)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_for_inference(self) -> "EuclideanLoRASphericalControl":
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def forward(self, x: Any, s: Any | None = None) -> Any:
        if x.ndim == 4 and x.shape[1] == self.dim:
            b, c, h, w = x.shape
            tok = x.permute(0, 2, 3, 1).reshape(-1, c).float()
            out = tok + self.scale * self.up(self.act(self.norm(self.down(tok))))
            out = F.normalize(out, p=2, dim=-1, eps=self.eps)
            return out.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        tok = x.float()
        out = tok + self.scale * self.up(self.act(self.norm(self.down(tok))))
        return F.normalize(out, p=2, dim=-1, eps=self.eps)


def create_pseudo_anomaly_grid(
    f_grid: Any,
    roi_grid: Any,
    patient_ids: Sequence[str | int],
    noise_scale: float = 0.65,
    generator: Any | None = None,
) -> Any:
    """Create self-supervised pseudo-anomalies on spatial ``(B, C, H, W)`` grids via cross-patient ROI swap."""
    _require_torch("create_pseudo_anomaly_grid")
    f_unit = F.normalize(f_grid.detach().float(), p=2, dim=1, eps=1e-8)
    b, c, h, w = f_unit.shape
    roi_b = roi_grid[:, 0].bool() if roi_grid.ndim == 4 else roi_grid.bool()
    pid_list = [str(p) for p in patient_ids]

    # Collect per-slice ROI tokens from other patients
    out = f_unit.clone()
    for i in range(b):
        other_slices = [j for j in range(b) if pid_list[j] != pid_list[i] and bool(roi_b[j].any())]
        ri = roi_b[i]
        if not bool(ri.any()):
            continue
        dst_pts = f_unit[i].permute(1, 2, 0)[ri]  # (M, C)
        if other_slices:
            src_j = other_slices[(i * 5 + 1) % len(other_slices)]
            src_pts = f_unit[src_j].permute(1, 2, 0)[roi_b[src_j]]
            idx = torch.arange(len(dst_pts), device=f_unit.device) % len(src_pts)
            swapped = src_pts[idx]
            noise = torch.randn(dst_pts.shape, dtype=dst_pts.dtype, device=f_unit.device, generator=generator)
            noise = noise - (noise * dst_pts).sum(dim=-1, keepdim=True) * dst_pts
            noise = F.normalize(noise, p=2, dim=-1, eps=1e-8)
            pert = F.normalize(0.6 * swapped + 0.4 * float(noise_scale) * noise, p=2, dim=-1, eps=1e-8)
        else:
            noise = torch.randn(dst_pts.shape, dtype=dst_pts.dtype, device=f_unit.device, generator=generator)
            noise = noise - (noise * dst_pts).sum(dim=-1, keepdim=True) * dst_pts
            noise = F.normalize(noise, p=2, dim=-1, eps=1e-8)
            pert = F.normalize(dst_pts + float(noise_scale) * noise, p=2, dim=-1, eps=1e-8)
        tmp = out[i].permute(1, 2, 0).clone()
        tmp[ri] = pert
        out[i] = tmp.permute(2, 0, 1)
    return out


class LocalConvTangentOrthoAdapter(_MODULE_BASE):
    """``TangentOrthogonalSphericalAdapter`` + ROI-masked ``DWConv 3x3`` (< 200k params)."""

    def __init__(
        self,
        dim: int = 384,
        bottleneck: int = 192,
        rank: int = 16,
        theta_max: float = 0.20,
        beta_max: float = 0.50,
        clip_eps: float = 1.0,
        gate_hidden: int = 16,
        max_total_params: int = 200_000,
    ) -> None:
        _require_torch("LocalConvTangentOrthoAdapter")
        super().__init__()
        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.clip_eps = float(clip_eps)
        self.eps = 1e-8

        self.gate = DegradationGate(in_dim=3, hidden=gate_hidden, theta_max=theta_max, beta_max=beta_max)
        self.ortho = NoiseConditionedOrthogonalAdapter(dim=dim, rank=rank)
        self.tangent = TangentExpSphericalAdapter(
            dim=dim, bottleneck=bottleneck, theta_max=theta_max, clip_eps=clip_eps, conditional=True
        )
        self.dwconv = nn.Conv2d(
            self.bottleneck, self.bottleneck, kernel_size=3, padding=1, groups=self.bottleneck, bias=True
        )
        self.gamma_conv = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        total = self.count_trainable_params()
        if max_total_params is not None and total >= int(max_total_params):
            raise ValueError(
                f"LocalConvTangentOrthoAdapter has {total:,} params, violating < {int(max_total_params):,} limit."
            )

    def count_trainable_params(self) -> int:
        return count_trainable_params(self)

    def freeze_for_inference(self) -> "LocalConvTangentOrthoAdapter":
        self.gate.freeze_for_inference()
        self.ortho.freeze_for_inference()
        self.tangent.freeze_for_inference()
        self.dwconv.eval()
        for p in self.dwconv.parameters():
            p.requires_grad_(False)
        self.gamma_conv.requires_grad_(False)
        return self

    def forward(self, x_grid: Any, roi_grid: Any, s: Any) -> Any:
        import math

        if x_grid.ndim != 4 or x_grid.shape[1] != self.dim:
            raise ValueError(f"Expected 4D (B, {self.dim}, H, W) grid, got {tuple(x_grid.shape)}")
        b, c, h_sp, w_sp = x_grid.shape
        alpha_s, beta_s = self.gate(s)
        f_rot = self.ortho(x_grid, beta_s)  # (B, C, H, W), unit norm

        tokens = f_rot.permute(0, 2, 3, 1).reshape(-1, c)
        h_tok = self.tangent.act(self.tangent.norm(self.tangent.down(tokens)))
        h_grid = h_tok.reshape(b, h_sp, w_sp, self.bottleneck).permute(0, 3, 1, 2).contiguous()

        roi_m = roi_grid.to(device=h_grid.device, dtype=h_grid.dtype)
        if roi_m.ndim == 3:
            roi_m = roi_m.unsqueeze(1)
        h_masked = h_grid * roi_m
        h_out = h_grid + self.gamma_conv * self.dwconv(h_masked)

        delta = self.tangent.up(h_out.permute(0, 2, 3, 1).reshape(-1, self.bottleneck))
        v = delta - (delta * tokens).sum(dim=-1, keepdim=True) * tokens
        v_norm = v.norm(p=2, dim=-1, keepdim=True)
        v_tilde = v / torch.clamp(v_norm / self.clip_eps, min=1.0)

        ac = alpha_s.repeat_interleave(h_sp * w_sp) if (alpha_s.ndim == 1 and len(alpha_s) == b) else alpha_s
        while ac.ndim < v_tilde.ndim:
            ac = ac.unsqueeze(-1)
        u = ac * v_tilde
        theta = torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-12)
        out_tok = torch.cos(theta) * tokens + torch.sinc(theta / math.pi) * u
        out_tok = F.normalize(out_tok, p=2, dim=-1, eps=self.eps)
        return out_tok.reshape(b, h_sp, w_sp, c).permute(0, 3, 1, 2).contiguous()


def compute_intra_slice_token_weights(
    d0: Any,
    slice_indices: Any,
    gamma: float = 2.0,
    kappa: float = 2.0,
    mad_scale: float = 1.4826,
    eps: float = 1e-6,
) -> Any:
    """Compute detached tail-preserving token weights ``w_i = sigmoid(-gamma * (d0_i - tau_norm(x)))``.

    ``tau_norm(x) = median(d0(x)) + kappa * (mad_scale * MAD(d0(x)))`` is computed strictly
    intra-slice over ROI tokens, with ``d0.detach()`` so the gate cannot cheat by shrinking ``d0``.
    """
    _require_torch("compute_intra_slice_token_weights")
    d0_det = d0.detach().float()
    si = slice_indices.to(device=d0_det.device, dtype=torch.long)
    tau = torch.zeros_like(d0_det)
    for s_val in torch.unique(si):
        mask = si == s_val
        vals = d0_det[mask]
        med = torch.median(vals)
        mad = torch.median(torch.abs(vals - med)) * float(mad_scale) + float(eps)
        tau[mask] = med + float(kappa) * mad
    return torch.sigmoid(-float(gamma) * (d0_det - tau))


class TokenAdaptiveSphericalAdapter(_MODULE_BASE):
    """Tail-Preserving Token-Adaptive Geometric PEFT on ``S^{C-1}`` (< 200k params).

    Preserves global Cayley-Woodbury orthogonal rotation ``R(s) in SO(C)`` for all tokens while
    modulating the non-isometric tangent step per token:
        ``alpha_i(x) = alpha(s(x)) * sigmoid(-gamma * (d0(f_rot, i).detach() - tau_norm(x)))``.
    """

    def __init__(
        self,
        dim: int = 384,
        bottleneck: int = 192,
        rank: int = 16,
        theta_max: float = 0.08,
        beta_max: float = 0.80,
        clip_eps: float = 1.0,
        gate_hidden: int = 16,
        gate_in_dim: int = 2,
        alpha_bias_init: float = -2.0,
        beta_head_std: float = 0.05,
        gamma: float = 2.0,
        kappa: float = 2.0,
        max_total_params: int = 200_000,
    ) -> None:
        _require_torch("TokenAdaptiveSphericalAdapter")
        super().__init__()
        self.dim = int(dim)
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.gate = DegradationGate(
            in_dim=int(gate_in_dim),
            hidden=gate_hidden,
            theta_max=theta_max,
            beta_max=beta_max,
            alpha_bias_init=alpha_bias_init,
            beta_head_std=beta_head_std,
        )
        self.ortho = NoiseConditionedOrthogonalAdapter(dim=dim, rank=rank)
        self.tangent = TangentExpSphericalAdapter(
            dim=dim, bottleneck=bottleneck, theta_max=theta_max, clip_eps=clip_eps, conditional=True
        )
        total = self.count_trainable_params()
        if max_total_params is not None and total >= int(max_total_params):
            raise ValueError(
                f"TokenAdaptiveSphericalAdapter has {total:,} params, violating < {int(max_total_params):,} limit."
            )

    def count_trainable_params(self) -> int:
        return count_trainable_params(self.gate, self.ortho, self.tangent)

    def freeze_for_inference(self) -> "TokenAdaptiveSphericalAdapter":
        self.gate.freeze_for_inference()
        self.ortho.freeze_for_inference()
        self.tangent.freeze_for_inference()
        return self

    def rotate_only(self, x: Any, s: Any) -> tuple[Any, Any, Any]:
        """Apply global orthogonal rotation ``f_rot = R(s) f`` and return ``(f_rot, alpha_s, beta_s)``."""
        alpha_s, beta_s = self.gate(s)
        f_rot = self.ortho(x, beta_s)
        return f_rot, alpha_s, beta_s

    def apply_token_adaptive_tangent(
        self,
        f_rot: Any,
        alpha_s: Any,
        d0: Any,
        slice_indices: Any | None = None,
        roi_mask: Any | None = None,
    ) -> tuple[Any, Any]:
        """Apply token-adaptive tangent exponential map given detached preliminary 1-NN distances ``d0``."""
        if f_rot.ndim == 4 and f_rot.shape[1] == self.dim:
            b, c, h, w = f_rot.shape
            d0_det = d0.detach().float()
            if d0_det.shape != (b, h, w):
                raise ValueError(f"Expected d0 shape {(b, h, w)}, got {tuple(d0_det.shape)}")
            weights = torch.zeros_like(d0_det)
            for i in range(b):
                if roi_mask is not None:
                    rm = roi_mask[i].bool()
                    vals = d0_det[i][rm] if bool(rm.any()) else d0_det[i].reshape(-1)
                else:
                    vals = d0_det[i].reshape(-1)
                med = torch.median(vals)
                mad = torch.median(torch.abs(vals - med)) * 1.4826 + 1e-6
                tau_i = med + self.kappa * mad
                weights[i] = torch.sigmoid(-self.gamma * (d0_det[i] - tau_i))
            alpha_tok = alpha_s.view(b, 1, 1) * weights
            out = self.tangent(f_rot, alpha_tok.reshape(-1))
            return out, alpha_tok

        if f_rot.shape[-1] == self.dim:
            if slice_indices is None:
                slice_indices = torch.zeros(f_rot.shape[0], dtype=torch.long, device=f_rot.device)
            w_tok = compute_intra_slice_token_weights(
                d0, slice_indices, gamma=self.gamma, kappa=self.kappa
            )
            alpha_tok = alpha_s * w_tok
            return self.tangent(f_rot, alpha_tok), alpha_tok

        raise ValueError(f"Input shape {tuple(f_rot.shape)} incompatible with dim={self.dim}")

    def forward(
        self,
        x: Any,
        s: Any,
        d0: Any | None = None,
        slice_indices: Any | None = None,
        roi_mask: Any | None = None,
    ) -> Any:
        f_rot, alpha_s, _ = self.rotate_only(x, s)
        if d0 is None:
            return self.tangent(f_rot, alpha_s)
        out, _ = self.apply_token_adaptive_tangent(
            f_rot, alpha_s, d0, slice_indices=slice_indices, roi_mask=roi_mask
        )
        return out




