# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from sana_robot.policy.embedding.robot import ROBOT_DIM

# Continuous arm joint + EEF pose slots in robot80:
# Left arm: joints 0..6, eef_pos 7..9, eef_rot6d 10..15 (excludes gripper 16 & dex hand 17..28)
# Right arm: joints 29..35, eef_pos 36..38, eef_rot6d 39..44 (excludes gripper 45 & dex hand 46..57)
# Excludes discrete / velocity / sensor slots: grippers (16, 45), chassis_wz (67), wrist F/T (68..79).
CONTINUOUS_ARM_EEF_SLOTS = tuple(range(0, 16)) + tuple(range(29, 45))


def cubic_bspline_basis(chunk_size: int, num_basis: int, degree: int = 3) -> np.ndarray:
    """Return [chunk_size, num_basis] clamped cubic B-spline basis (C^2 smooth, exact partition of unity)."""
    n = int(chunk_size)
    k = int(num_basis)
    d = int(degree)
    if k < d + 1 or k > n:
        raise ValueError(f"num_basis={k} must satisfy {d + 1} <= num_basis <= chunk_size={n}")
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    n_internal = k - d - 1
    internal = np.linspace(0.0, 1.0, n_internal + 2, dtype=np.float64)[1:-1] if n_internal > 0 else np.empty(0)
    knots = np.concatenate([np.zeros(d + 1, dtype=np.float64), internal, np.ones(d + 1, dtype=np.float64)])
    basis = np.zeros((n, k + d), dtype=np.float64)
    for i in range(k + d):
        if i == k - 1:
            basis[:, i] = ((t >= knots[i]) & (t <= knots[i + 1])).astype(np.float64)
        else:
            basis[:, i] = ((t >= knots[i]) & (t < knots[i + 1])).astype(np.float64)
    for p in range(1, d + 1):
        next_basis = np.zeros((n, k + d - p), dtype=np.float64)
        for i in range(k + d - p):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            t1 = ((t - knots[i]) / d1) * basis[:, i] if d1 > 0 else 0.0
            t2 = ((knots[i + p + 1] - t) / d2) * basis[:, i + 1] if d2 > 0 else 0.0
            next_basis[:, i] = t1 + t2
        basis = next_basis
    return basis[:, :k]


@lru_cache(maxsize=64)
def _projector_and_mask(chunk_size: int, num_basis: int, device_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device_str)
    basis = cubic_bspline_basis(chunk_size, num_basis, degree=3)
    # Orthogonal projector P = B (B^T B)^{-1} B^T: symmetric (P^T = P), idempotent (P^2 = P), P 1 = 1.
    projector_np = basis @ np.linalg.solve(basis.T @ basis, basis.T)
    projector = torch.from_numpy(projector_np.astype(np.float32)).to(device=device)
    mask = torch.zeros(ROBOT_DIM, dtype=torch.float32, device=device)
    mask[list(CONTINUOUS_ARM_EEF_SLOTS)] = 1.0
    return projector, mask


def project_action_chunks(tensor: torch.Tensor, num_basis: int, chunk_size: int = 32) -> torch.Tensor:
    """Project continuous arm/EEF slots of ``tensor`` [..., L * C, 80] onto the C^2 cubic B-spline subspace in FP32.

    Non-continuous slots (grippers, chassis_wz, etc.) are returned unchanged. Works for 2D [L*C, 80] or 3D [B, L*C, 80].
    """
    if int(num_basis) <= 0:
        return tensor
    projector, slot_mask = _projector_and_mask(int(chunk_size), int(num_basis), str(tensor.device))
    orig_dtype = tensor.dtype
    orig_shape = tensor.shape
    c = int(chunk_size)
    if orig_shape[-2] % c != 0:
        raise ValueError(f"Action length {orig_shape[-2]} is not divisible by chunk_size={c}")
    with torch.autocast(device_type=tensor.device.type, enabled=False):
        x = tensor.float().reshape(-1, c, orig_shape[-1])
        projected = torch.matmul(projector, x)
        sm = slot_mask.view(1, 1, -1)
        out = sm * projected + (1.0 - sm) * x
    return out.reshape(orig_shape).to(orig_dtype)


def subspace_flow_velocity(
    v_raw: torch.Tensor,
    x_sigma: torch.Tensor,
    sigma: torch.Tensor,
    num_basis: int,
) -> torch.Tensor:
    """Exact FP32 subspace velocity parameterization for smooth continuous action chunks:

        v_pred = ((I - P) x_sigma) / sigma + P v_raw   (on continuous arm/EEF slots)
        v_pred = v_raw                                  (on gripper / chassis slots)

    Under smooth targets x_0 = P x_0, ||v_pred - v_target||^2 == ||P(v_raw - v_target)||^2 identically,
    while intermediate Euler steps preserve the exact training orthogonal white-noise distribution
    sigma_k (I - P) eps and the final step (sigma -> 0) lands cleanly on range(P) in FP32.
    """
    if int(num_basis) <= 0:
        return v_raw.float()
    chunk_size = int(v_raw.shape[-2])
    projector, slot_mask = _projector_and_mask(chunk_size, int(num_basis), str(v_raw.device))
    with torch.autocast(device_type=v_raw.device.type, enabled=False):
        v_f = v_raw.float()
        x_f = x_sigma.float()
        sig = torch.clamp(sigma.float(), min=1e-4)
        x0_smooth = torch.matmul(projector, x_f - sig * v_f)
        v_sub = (x_f - x0_smooth) / sig
        sm = slot_mask.view(1, 1, -1)
        return sm * v_sub + (1.0 - sm) * v_f


def precompute_wls_operators(
    chunk_size: int,
    num_basis: int,
    row_weights: torch.Tensor | None,
    sigmas: torch.Tensor,
    gamma: float,
    max_guidance_weight: float,
    device: torch.device,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Precompute exact FP32 [C, C] WLS projection matrices once at session init for CUDA-Graph-safe RTC.

    Solves min_c ||B c - x0||^2 + gamma_s ||W^{1/2} (B c - guide)||^2 in closed form on CPU,
    returning (P0, Ax_per_step, Ag_per_step, continuous_slot_mask[1, 1, 80]) on ``device``.
    """
    n, k = int(chunk_size), int(num_basis)
    basis = cubic_bspline_basis(n, k, degree=3)
    eye_k = 1e-8 * np.eye(k, dtype=np.float64)
    p0_np = basis @ np.linalg.solve(basis.T @ basis + eye_k, basis.T)

    w_full = np.zeros(n, dtype=np.float64)
    if row_weights is not None and row_weights.numel() > 0:
        rw = row_weights.detach().cpu().numpy().astype(np.float64)
        shared = min(len(rw), n)
        w_full[:shared] = rw[:shared]

    max_gw = float(max_guidance_weight)
    ax_list, ag_list = [], []
    for s_val in sigmas.detach().cpu().tolist():
        sigma = float(s_val)
        clean = 1.0 - sigma
        if clean <= 1e-8:
            gw = max_gw
        else:
            gw = min(max_gw, (sigma / clean) * ((sigma**2 + clean**2) / max(sigma**2, 1e-8)))
        g_eff = float(gamma) * min(1.0, gw * sigma)
        gw_row = g_eff * w_full
        normal = basis.T @ ((1.0 + gw_row)[:, None] * basis) + eye_k
        normal_inv_bt = np.linalg.solve(normal, basis.T)
        ax = basis @ normal_inv_bt
        ag = ax * gw_row[None, :]
        ax_list.append(torch.from_numpy(ax.astype(np.float32)).to(device))
        ag_list.append(torch.from_numpy(ag.astype(np.float32)).to(device))

    p0_t = torch.from_numpy(p0_np.astype(np.float32)).to(device)
    slot_mask = torch.zeros(ROBOT_DIM, dtype=torch.float32, device=device)
    slot_mask[list(CONTINUOUS_ARM_EEF_SLOTS)] = 1.0
    return p0_t, ax_list, ag_list, slot_mask.view(1, 1, ROBOT_DIM)


def wls_subspace_guided_flow(
    v_pred: torch.Tensor,
    action: torch.Tensor,
    noise_level: torch.Tensor,
    guide: torch.Tensor,
    guide_weights: torch.Tensor,
    p0: torch.Tensor,
    ax: torch.Tensor,
    ag: torch.Tensor,
    slot_mask: torch.Tensor,
    std_max_weight: float = 20.0,
) -> torch.Tensor:
    """Apply precomputed FP32 WLS C^2 B-spline + RTC guidance on continuous arm/EEF slots,
    while keeping grippers and chassis_wz on standard pointwise RTC guidance (100% CUDA Graph safe).

    Because B^T P == B^T, this is algebraically invariant whether ``v_pred`` is raw or already
    subspace-parameterized by ``SanaRobotBackbone.predict_actions``.
    """
    with torch.autocast(device_type=action.device.type, enabled=False):
        sigma = noise_level.float()
        sig = torch.clamp(sigma, min=1e-4)
        v_f = v_pred.float()
        x_f = action.float()
        x0 = x_f - sigma * v_f

        clean = 1.0 - sigma
        ratio = torch.nan_to_num(sigma / clean, posinf=std_max_weight)
        spread = (sigma**2 + clean**2) / torch.clamp(sigma**2, min=1e-8)
        gw = torch.clamp(torch.nan_to_num(ratio * spread, posinf=std_max_weight), max=std_max_weight)
        std_flow = v_f - gw * ((guide.float() - x0) * guide_weights.float())

        w_flag = (guide_weights.amax() > 0).to(torch.float32)
        x0_un = torch.matmul(p0, x0)
        x0_gd = torch.matmul(ax, x0) + torch.matmul(ag, guide.float())
        x0_proj = x0_un + w_flag * (x0_gd - x0_un)
        proj_flow = (x_f - x0_proj) / sig
        return slot_mask * proj_flow + (1.0 - slot_mask) * std_flow
