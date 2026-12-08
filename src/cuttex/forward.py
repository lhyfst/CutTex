"""Tangent-plane soft cuts, back-face gate, and gated height mixing.

``raw`` and ``ids`` are candidate heat responses from the spectral backend.
This module does not compute those responses. Each query position must carry
``query_normals``, one face normal per row.
"""
from types import SimpleNamespace

import torch

BACKFACE = {"temperature": 0.1}


def mesh_of(model):
    mesh = getattr(model, "mesh", None)
    if mesh is not None:
        return mesh
    mesh = getattr(model, "_HeatKernelTexture__mesh", None)
    if mesh is None:
        raise AttributeError("Model must expose mesh or _HeatKernelTexture__mesh")
    return mesh


def probabilities(value, height, *, use_heights: bool = True, use_relative_gate: bool = True):
    if not use_heights:
        return value / value.sum(1, keepdim=True).clamp(min=1e-20)
    z = height.sigmoid()
    score = value * torch.exp(8 * (z - 0.5))
    if use_relative_gate:
        active = value >= torch.maximum(
            torch.full_like(value[:, :1], 0.01), 0.05 * value.max(1, keepdim=True).values
        )
        ref = torch.where(active, z, torch.full_like(z, -1)).max(1, keepdim=True).values
        gate = torch.sigmoid((0.12 - (ref - z)) / 0.025) / torch.sigmoid(
            torch.tensor(0.12 / 0.025, device=z.device)
        )
        gate = torch.where(active.any(1, keepdim=True), gate, torch.ones_like(gate))
        score = score * gate
    return score / score.sum(1, keepdim=True).clamp(min=1e-20)


def tangent_normals(model, ids):
    mesh = mesh_of(model)
    normals = mesh.fnorms[model._kernel_face_ids[ids].long()]
    normals = normals / normals.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    direction = model._cut_directions[ids]
    tangent = direction - (direction * normals).sum(-1, keepdim=True) * normals
    return tangent / tangent.norm(dim=-1, keepdim=True).clamp(min=1e-10)


def query_normals(xyz):
    normals = getattr(xyz, "query_normals", None)
    if normals is None or normals.shape[0] != xyz.shape[0]:
        raise RuntimeError("xyz.query_normals must contain one face normal per query")
    return normals


def from_alpha_lean(model, ids, raw, xyz):
    normal = tangent_normals(model, ids)
    signed = (
        (normal * (xyz[:, None] - model.kernel_locations[ids])).sum(-1) / model._cut_scales[ids]
        - model._cut_offsets[ids]
    )
    enabled = model._cut_enabled[ids]
    mask = torch.where(
        enabled,
        torch.sigmoid(-model._cut_log_sharpnesses[ids].exp() * signed),
        torch.ones_like(signed),
    )
    mesh = mesh_of(model)
    kernel_normals = mesh.fnorms[model._kernel_face_ids[ids].long()]
    gate = torch.sigmoid((query_normals(xyz)[:, None] * kernel_normals).sum(-1) / BACKFACE["temperature"])
    mask = torch.where(enabled, mask * gate, mask)
    current = raw * mask
    value, slot = current.topk(min(model.cfg.knn_inner_k, raw.shape[1]), 1)
    chosen = ids.gather(1, slot)
    total = value.sum(1)
    ablation = getattr(model, "_cuttex_ablation", "full")
    prob = probabilities(
        value,
        model._height_logits[chosen],
        use_heights=(ablation not in ("rgb_blend", "cut_lines")),
        use_relative_gate=(ablation == "full"),
    )
    mixed = (prob[..., None] * model.kernel_colours[chosen]).sum(1)
    nearest = model.kernel_colours[ids[:, 0]]
    colour = torch.where(prob.sum(1, keepdim=True) > 0.5, mixed, nearest).clamp(0, 1)
    return colour, current, chosen, prob * total[:, None]


def hktex_from_alpha(model, ids, raw):
    """Baseline HKTex signed-residual colour combination on candidate responses."""
    k_use = min(model.cfg.knn_inner_k, raw.shape[1])
    contribs, top = raw.topk(k_use, dim=1)
    chosen = ids.gather(1, top)
    weighted = (contribs[..., None] * model.kernel_colours[chosen]).sum(1)
    residual = weighted / contribs.sum(1, keepdim=True).clamp(min=1.0)
    colour = (model._mean_colour + residual).clamp(0, 1)
    return colour, chosen, contribs


def runtime_from_state(state, inner_k=30, device=None, ablation: str = "full"):
    """Construct a lightweight inference model wrapper from a checkpoint dictionary."""
    prefix = "mesh." if "mesh.fnorms" in state else "_HeatKernelTexture__mesh."
    to_dev = (lambda t: t) if device is None else (lambda t: t.to(device))
    mesh = SimpleNamespace(
        verts=to_dev(state[prefix + "verts"].float()),
        faces=to_dev(state[prefix + "faces"].long()),
        fnorms=to_dev(state[prefix + "fnorms"].float()),
    )
    fields = {
        "cfg": SimpleNamespace(knn_inner_k=inner_k),
        "mesh": mesh,
        "_cuttex_ablation": ablation,
        "kernel_colours": to_dev(state["_kernel_colours"].float()),
        "_mean_colour": to_dev(state.get("_mean_colour", torch.zeros(1, 3)).float()),
    }
    if "_kernel_locations" in state:
        fields["kernel_locations"] = to_dev(state["_kernel_locations"].float())
    if "_kernel_face_ids" in state:
        fields["_kernel_face_ids"] = to_dev(state["_kernel_face_ids"].long())
    for key in (
        "_cut_directions",
        "_cut_scales",
        "_cut_offsets",
        "_cut_log_sharpnesses",
        "_height_logits",
    ):
        if key in state:
            fields[key] = to_dev(state[key].float())
    if "_cut_enabled" in state:
        fields["_cut_enabled"] = to_dev(state["_cut_enabled"].bool())
    return SimpleNamespace(**fields)
