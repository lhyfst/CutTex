"""Optional end-only two-probe UCB cut revocation."""
from __future__ import annotations

import torch

from .forward import BACKFACE, probabilities, query_normals, tangent_normals
from .geometry import mesh_of


def _cut_masks(model, ids: torch.Tensor, raw: torch.Tensor, xyz: torch.Tensor, disabled: torch.Tensor | None = None):
    normal = tangent_normals(model, ids)
    signed = (
        (normal * (xyz[:, None] - model.kernel_locations[ids])).sum(-1) / model._cut_scales[ids]
        - model._cut_offsets[ids]
    )
    enabled = model._cut_enabled[ids]
    if disabled is not None:
        enabled = enabled & ~disabled[ids]
    mesh = mesh_of(model)
    kernel_normals = mesh.fnorms[model._kernel_face_ids[ids].long()]
    gate = torch.sigmoid((query_normals(xyz)[:, None] * kernel_normals).sum(-1) / BACKFACE["temperature"])
    mask = torch.where(
        enabled, torch.sigmoid(-model._cut_log_sharpnesses[ids].exp() * signed) * gate, torch.ones_like(raw)
    )
    return mask, enabled


def _mix_responses(model, ids: torch.Tensor, current: torch.Tensor, nearest: torch.Tensor) -> torch.Tensor:
    prefix_shape = current.shape[:-1]
    k_outer = current.shape[-1]
    k_inner = min(model.cfg.knn_inner_k, k_outer)
    value, slot = current.reshape(-1, k_outer).topk(k_inner, dim=1)
    ids_flat = (
        ids.reshape(-1, k_outer)
        if ids.shape == current.shape
        else ids[:, None, :].expand(*prefix_shape, k_outer).reshape(-1, k_outer)
    )
    chosen = ids_flat.gather(1, slot)
    ablation = getattr(model, "_cuttex_ablation", "full")
    prob = probabilities(
        value,
        model._height_logits[chosen],
        use_heights=(ablation not in ("rgb_blend", "cut_lines")),
        use_relative_gate=(ablation == "full"),
    )
    mixed = (prob[..., None] * model.kernel_colours[chosen]).sum(dim=1)
    covered = prob.sum(dim=1, keepdim=True) > 0.5
    near_flat = (
        nearest.reshape(-1, 3)
        if nearest.shape[:-1] == prefix_shape
        else nearest[:, None, :].expand(*prefix_shape, 3).reshape(-1, 3)
    )
    return torch.where(covered, mixed, near_flat).clamp(0.0, 1.0).reshape(*prefix_shape, 3)


@torch.no_grad()
def evaluate_single_cut_effects(model, batches, chunk_size: int = 256) -> dict:
    """Measure exact single-cut removal MSE change dL_i and sampling variance proxy V_i on probe A."""
    n_sources = len(model._cut_enabled)
    device = model._cut_offsets.device
    d_loss = torch.zeros(n_sources, dtype=torch.float64, device=device)
    variance = torch.zeros(n_sources, dtype=torch.float64, device=device)
    total_loss = 0.0

    for ids, raw, xyz, target_rgb in batches:
        mask, enabled = _cut_masks(model, ids, raw, xyz)
        current = raw * mask
        nearest = model.kernel_colours[ids[:, 0]]
        pred_base = _mix_responses(model, ids, current, nearest)
        err_base = (pred_base - target_rgb).square().mean(dim=-1)
        total_loss += float(err_base.double().sum())

        removed = raw - current
        active = enabled & (removed > 1e-7)
        affected_rows = torch.nonzero(active.any(dim=1)).flatten()
        k_cand = ids.shape[1]
        diag = torch.arange(k_cand, device=device)
        for start in range(0, len(affected_rows), chunk_size):
            rows = affected_rows[start : start + chunk_size]
            perturbed = current[rows][:, None, :].repeat(1, k_cand, 1)
            perturbed[:, diag, diag] = raw[rows]
            pred = _mix_responses(
                model,
                ids[rows][:, None, :].expand(-1, k_cand, -1).contiguous(),
                perturbed,
                nearest[rows][:, None, :].expand(-1, k_cand, -1).contiguous(),
            )
            delta = (((pred - target_rgb[rows][:, None, :]).square().mean(dim=-1) - err_base[rows][:, None]) * active[rows]).double()
            d_loss.index_add_(0, ids[rows].flatten(), delta.flatten())
            variance.index_add_(0, ids[rows].flatten(), delta.square().flatten())

    return {"dL": d_loss, "V": variance, "L": total_loss}


@torch.no_grad()
def _joint_loss(model, batches, disabled: torch.Tensor) -> float:
    loss = 0.0
    for ids, raw, xyz, target_rgb in batches:
        mask, _ = _cut_masks(model, ids, raw, xyz, disabled=disabled)
        pred = _mix_responses(model, ids, raw * mask, model.kernel_colours[ids[:, 0]])
        loss += float((pred - target_rgb).square().mean(dim=-1).double().sum())
    return loss


@torch.no_grad()
def select_revocable_cuts(
    model, effects_a: dict, verify_batches_fn, tolerance: float = 0.005, z_score: float = 2.0, max_halvings: int = 6
) -> tuple[torch.Tensor, dict]:
    """Select an end-only prefix of cuts via UCB_i = dL_i + z * sqrt(V_i) and verify jointly on probe B."""
    enabled = model._cut_enabled
    candidates = torch.nonzero(enabled).flatten()
    ucb = effects_a["dL"] + z_score * effects_a["V"].sqrt()
    ordered = candidates[torch.argsort(ucb[candidates])]
    cumsum_ucb = torch.cumsum(ucb[ordered], dim=0)
    feasible = torch.nonzero(cumsum_ucb <= tolerance * effects_a["L"] + 1e-12).flatten()
    count = int(feasible.max()) + 1 if len(feasible) else 0

    batches_b = list(verify_batches_fn())
    zero_mask = torch.zeros_like(enabled)
    loss_b0 = _joint_loss(model, batches_b, zero_mask)
    attempts = []
    for _ in range(max_halvings + 1):
        if count == 0:
            return ordered[:0], {"selected": 0, "loss_b": loss_b0, "attempts": attempts}
        subset = ordered[:count]
        dis_mask = zero_mask.clone()
        dis_mask[subset] = True
        rel_inc = (_joint_loss(model, batches_b, dis_mask) - loss_b0) / max(loss_b0, 1e-30)
        attempts.append({"k": count, "joint_rel_increase_b": rel_inc})
        if rel_inc <= tolerance + 1e-12:
            return subset, {"selected": count, "joint_rel_increase_b": rel_inc, "loss_b": loss_b0, "attempts": attempts}
        count //= 2
    return ordered[:0], {"selected": 0, "loss_b": loss_b0, "attempts": attempts}
