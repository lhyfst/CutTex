"""Boundary-aware 64-bin RGB color entropy and hybrid adaptive density control."""
from __future__ import annotations

import math
import time
import torch

from .dynamics import training_cut_forward
from .geometry import mesh_of


def quantize_rgb_64(colours: torch.Tensor) -> torch.Tensor:
    """Quantize RGB colours in [0, 1]^3 into 4x4x4 = 64 joint color bins."""
    q = (colours.clamp(0.0, 1.0) * 3.999).long()
    return q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]


def weighted_color_entropy(weights: torch.Tensor, codes: torch.Tensor, num_bins: int = 64) -> torch.Tensor:
    """Compute weighted Shannon entropy (in bits) over quantized RGB color bins."""
    hist = torch.zeros(num_bins, device=weights.device, dtype=weights.dtype).index_add_(0, codes, weights)
    prob = hist / hist.sum().clamp(min=1e-20)
    return -(prob * prob.clamp(min=1e-20).log2()).sum()


@torch.no_grad()
def compute_probe_statistics(trainer, probes: dict) -> dict:
    """Evaluate per-kernel 64-bin RGB support entropy, residual error, and local RMS radius."""
    model = trainer.model
    mesh = mesh_of(model)
    device = model.kernel_locations.device
    trainer.prepare_knn()

    rows = {"ids": [], "raw": [], "current": [], "colour": []}
    for start in range(0, len(probes["fid"]), 2048):
        sl = slice(start, start + 2048)
        info = model.prepare_points(
            mesh=trainer.mesh,
            eigalbo_interp=trainer.eigalbo_interp,
            face_ids=probes["fid"][sl],
            barys=probes["bary"][sl],
            pts=None,
        )
        ids = info["indices"]
        heat, heat_norm = trainer.eigalbo_interp.diffuse_heat(
            info["albo_evals"], info["albo_evecs"], ids, weights=info["weights"]
        )
        diffused = (heat_norm if heat_norm is not None else heat) ** model.cfg.power_diffused_diracs
        raw = model.kernel_filter_func(
            diffused, epsilon=model.thresholds[ids], sharpness=model.sharpnesses[ids]
        )
        xyz_chunk = probes["xyz"][sl].clone()
        xyz_chunk.query_normals = mesh.fnorms[probes["fid"][sl].long()]
        colour, current, _, _ = training_cut_forward(model, ids, raw, xyz_chunk)
        rows["ids"].append(ids)
        rows["raw"].append(raw)
        rows["current"].append(current)
        rows["colour"].append(colour)

    ids = torch.cat(rows["ids"], dim=0)
    raw = torch.cat(rows["raw"], dim=0)
    current = torch.cat(rows["current"], dim=0)
    pred = torch.cat(rows["colour"], dim=0)

    n_sources = model.N_sources
    codes = quantize_rgb_64(probes["y"])
    weights = current / current.sum(dim=1, keepdim=True).clamp(min=1.0)
    mass = torch.zeros(n_sources, device=device).index_add_(0, ids.flatten(), weights.flatten())
    hist = (
        torch.zeros(n_sources * 64, device=device)
        .index_add_(0, (ids * 64 + codes[:, None]).flatten(), weights.flatten())
        .view(n_sources, 64)
    )
    prob = hist / mass[:, None].clamp(min=1e-12)
    entropy = -(prob * prob.clamp(min=1e-12).log2()).sum(dim=1).clamp(min=0.0)

    sq_err = (pred - probes["y"]).square().sum(dim=1)
    kernel_error = torch.zeros(n_sources, device=device).index_add_(
        0, ids.flatten(), (weights * sq_err[:, None]).flatten()
    )
    d2 = (probes["xyz"][:, None] - model.kernel_locations[ids]).square().sum(dim=-1)
    raw_sum = torch.zeros(n_sources, device=device).index_add_(0, ids.flatten(), raw.flatten())
    radius = (
        torch.zeros(n_sources, device=device).index_add_(0, ids.flatten(), (raw * d2).flatten())
        / raw_sum.clamp(min=1e-12)
    ).sqrt().clamp(min=0.002)

    order = torch.argsort(ids.flatten())
    k_cand = ids.shape[1]
    sorted_ids = ids.flatten()[order]
    bounds = torch.searchsorted(sorted_ids, torch.arange(n_sources + 1, device=device)).cpu().numpy()
    return {
        "ids": ids,
        "current": current,
        "raw": raw,
        "H": entropy,
        "error": kernel_error,
        "mass": mass,
        "radius": radius,
        "rows": order // k_cand,
        "slots": order % k_cand,
        "bounds": bounds,
        "code": codes,
    }


@torch.no_grad()
def propose_boundary_partition(probes: dict, stats: dict, kernel_idx: int) -> dict | None:
    """Evaluate candidate edge cuts for kernel_idx using ESS >= 6 and RGB entropy gain."""
    lo, hi = stats["bounds"][kernel_idx : kernel_idx + 2]
    rr = stats["rows"][lo:hi]
    sl = stats["slots"][lo:hi]
    w = stats["current"][rr, sl]
    keep = w > 0.02
    rr, w = rr[keep], w[keep]
    if len(rr) < 24:
        return None
    edge_candidates = torch.where(probes["valid"][rr])[0]
    if len(edge_candidates) < 3:
        return None

    top_idx = edge_candidates[
        (w[edge_candidates] * probes["strength"][rr[edge_candidates]])
        .topk(min(16, len(edge_candidates)))
        .indices
    ]
    xyz = probes["xyz"][rr]
    normals = probes["normal"][rr[top_idx]]
    edges = probes["edge"][rr[top_idx]]
    sides = ((xyz[None] - edges[:, None]) * normals[:, None]).sum(dim=-1) <= 0
    w_neg = sides * w
    w_pos = (~sides) * w
    m_neg = w_neg.sum(dim=1)
    m_pos = w_pos.sum(dim=1)
    total = w.sum()
    balance = torch.minimum(m_neg, m_pos) / total
    ess_neg = m_neg.square() / w_neg.square().sum(dim=1).clamp(min=1e-12)
    ess_pos = m_pos.square() / w_pos.square().sum(dim=1).clamp(min=1e-12)
    valid = (
        (balance >= 0.05)
        & (ess_neg >= 6.0)
        & (ess_pos >= 6.0)
        & (sides.sum(dim=1) >= 6)
        & ((~sides).sum(dim=1) >= 6)
    )

    onehot = torch.nn.functional.one_hot(stats["code"][rr], 64).float()

    def batch_entropy(weights_mat: torch.Tensor) -> torch.Tensor:
        hist = weights_mat @ onehot
        hist = hist / hist.sum(dim=1, keepdim=True).clamp(min=1e-20)
        return -(hist * hist.clamp(min=1e-20).log2()).sum(dim=1)

    h_neg = batch_entropy(w_neg)
    h_pos = batch_entropy(w_pos)
    h_parent = weighted_color_entropy(w, stats["code"][rr], num_bins=64)
    gain = h_parent - (m_neg * h_neg + m_pos * h_pos) / total
    score = torch.where(valid, gain + 0.25 * balance, torch.full_like(gain, -1e9))
    best = int(score.argmax())
    if not bool(valid[best]):
        return None

    parts = []
    for side_mask in (sides[best], ~sides[best]):
        r_sub = rr[side_mask]
        w_sub = w[side_mask]
        centroid = (probes["xyz"][r_sub] * w_sub[:, None]).sum(dim=0) / w_sub.sum()
        medoid = r_sub[(probes["xyz"][r_sub] - centroid).square().sum(dim=1).argmin()]
        parts.append(
            {
                "position": probes["xyz"][medoid].clone(),
                "fid": probes["fid"][medoid].clone(),
                "colour": probes["y"][medoid].clone(),
            }
        )
    return {
        "normal": normals[best].clone(),
        "point": edges[best].clone(),
        "H": float(h_parent),
        "H0": float(h_neg[best]),
        "H1": float(h_pos[best]),
        "gain": float(gain[best]),
        "balance": float(balance[best]),
        "ESS_min": float(torch.minimum(ess_neg[best], ess_pos[best])),
        "parts": parts,
    }


@torch.no_grad()
def apply_inplace_cut(model, kernel_idx: int, prop: dict, radius: torch.Tensor):
    """Update a kernel's cut line in place without adding new primitives."""
    normal = prop["normal"].clone()
    offset = ((prop["point"] - model.kernel_locations[kernel_idx]) * normal).sum()
    if float(offset) < 0.0:
        normal = -normal
        offset = -offset
    model._cut_directions[kernel_idx] = normal
    model._cut_offsets[kernel_idx] = offset / radius
    model._cut_scales[kernel_idx] = radius
    model._cut_log_sharpnesses[kernel_idx] = math.log(16.0)
    model._cut_enabled[kernel_idx] = True


@torch.no_grad()
def reset_cut_optimizer_state(trainer, indices: torch.Tensor):
    """Zero stale optimizer moments for kernels whose cut parameters changed discretely."""
    model = trainer.model
    for name in ("_cut_angles", "_cut_offsets", "_cut_log_sharpnesses"):
        param = getattr(model, name)
        if param.grad is not None:
            param.grad[indices] = 0
        for opt in trainer.optimizers:
            state = opt.state.get(param, {})
            for val in state.values():
                if isinstance(val, torch.Tensor) and val.shape == param.shape:
                    val[indices] = 0


@torch.no_grad()
def boundary_guided_split(dc, indices: list[int], proposals: dict[int, dict], trainer) -> int:
    """Split boundary-straddling kernels into two opposing half-space children across the edge."""
    dc.refresh_state()
    model = trainer.model
    n_sources = model.N_sources
    device = model.kernel_locations.device
    sel = torch.as_tensor(indices, device=device, dtype=torch.long)
    rest = torch.where(~torch.isin(torch.arange(n_sources, device=device), sel))[0]
    parent_map = torch.cat([rest, sel, sel])

    children = {}
    for name, param in dc._params.items():
        if name == "_mean_colour":
            continue
        children[name] = param[parent_map].detach().clone()

    fids = model._kernel_face_ids[parent_map].clone()
    boundary_start = len(rest)
    mesh = mesh_of(model)

    for j, k in enumerate(indices):
        prop = proposals[k]
        for side in (0, 1):
            ix = boundary_start + j + side * len(indices)
            part = prop["parts"][side]
            children["_kernel_locations"][ix] = part["position"]
            fids[ix] = part["fid"]
            children["_thresholds"][ix] = 1.0 - (1.0 - model.thresholds[k]) / 1.6
            children["_kernel_colours"][ix] = part["colour"].clamp(0.0, 1.0)
            sign = 1.0 if side == 0 else -1.0
            child_dir = prop["normal"] * sign
            children["_cut_directions"][ix] = child_dir
            rad = model._cut_scales[k].clamp(min=0.002)
            d_val = ((prop["point"] - part["position"]) * child_dir).sum() / rad
            children["_cut_offsets"][ix] = d_val.clamp(min=0.0, max=2.0)
            children["_cut_log_sharpnesses"][ix] = math.log(16.0)

    # Synchronize child _cut_angles with their new host faces and cut directions
    from .geometry import angle_from_direction, source_frames

    e1_c, e2_c, nrm_c = source_frames(mesh, fids[boundary_start:])
    phi_c, unit_c = angle_from_direction(
        children["_cut_directions"][boundary_start:], e1_c, e2_c, nrm_c
    )
    children["_cut_angles"][boundary_start:] = phi_c
    children["_cut_directions"][boundary_start:] = unit_c

    def param_fn(name, p):
        return torch.nn.Parameter(children[name], requires_grad=p.requires_grad)

    def buffer_fn(name, b):
        x = b[parent_map.to(b.device)].clone()
        if name == "_kernel_face_ids":
            x = fids
        elif name == "_cut_angle_face_ids":
            x = fids.clone()
        elif name == "_cut_generation":
            x[boundary_start:] += 1
        elif name == "_cut_enabled":
            x[boundary_start:] = True
        return torch.nn.Buffer(x, persistent=True)

    def optimizer_fn(key, v):
        zeros = torch.zeros((2 * len(sel), *v.shape[1:]), device=v.device, dtype=v.dtype)
        return torch.cat([v[rest], zeros])

    dc._update_param_with_optimizer(param_fn, optimizer_fn, buffer_fn)
    model.N_sources = n_sources + len(sel)
    for ctl in trainer.density_controllers:
        for key, val in list(ctl._state.items()):
            if isinstance(val, torch.Tensor) and val.ndim and val.shape[0] == n_sources:
                ctl._state[key] = val[parent_map.to(val.device)]
        ctl.refresh_state()
    return len(sel)


def _select_native_candidates(dc, mask: torch.Tensor) -> torch.Tensor:
    model = dc._model
    error = model._error_accumulator.abs().flatten()
    eligible = torch.where((error > dc.cfg.error_threshold) & mask)[0]
    max_allowed = min(int(model.N_sources * dc.cfg.max_densify_ratio), dc.cfg.max_kernels - model.N_sources)
    if len(eligible) > max_allowed:
        if max_allowed <= 0:
            eligible = torch.empty(0, dtype=torch.long, device=error.device)
        else:
            top = torch.topk(error[eligible], max_allowed, largest=True).indices
            eligible = eligible[top]
    selected = torch.zeros(model.N_sources, dtype=torch.bool, device=error.device)
    selected[eligible] = True
    return selected


def install_hybrid_density_controller(trainer, probes: dict, events_log: list | None = None):
    """Install CutTex boundary-aware hybrid ADC on trainer's ErrorDensificationController."""
    next_uid = [int(trainer.model.N_sources)]

    def record_lineage(start_idx: int, parent_uids: torch.Tensor):
        count = len(parent_uids)
        begin = next_uid[0]
        device = trainer.model._kernel_uid.device
        trainer.model._kernel_uid[start_idx:] = torch.arange(begin, begin + count, device=device)
        trainer.model._kernel_parent[start_idx:] = parent_uids
        next_uid[0] += count

    for dc in trainer.density_controllers:
        orig_clone = dc.clone
        orig_split = dc.split

        def wrapped_clone(mask, _orig=orig_clone):
            n_before = trainer.model.N_sources
            parents = trainer.model._kernel_uid[mask].clone()
            res = _orig(mask)
            record_lineage(n_before, parents)
            return res

        def wrapped_split(mask, *args, _orig=orig_split, **kwargs):
            sel = torch.where(mask)[0]
            rest = torch.where(~mask)[0]
            parents = trainer.model._kernel_uid[mask].clone().repeat(2)
            old_center = trainer.model.kernel_locations[sel].detach().clone()
            old_dir = trainer.model._cut_directions[sel].detach().clone()
            old_dir = old_dir / old_dir.norm(dim=1, keepdim=True).clamp(min=1e-10)
            old_scale = trainer.model._cut_scales[sel].detach().clone()
            old_offset = trainer.model._cut_offsets[sel].detach().clone()
            res = _orig(mask, *args, **kwargs)
            with torch.no_grad():
                new_center = trainer.model.kernel_locations[len(rest) :]
                shifted = old_offset.repeat(2) + (
                    old_dir.repeat(2, 1) * (old_center.repeat(2, 1) - new_center)
                ).sum(dim=-1) / old_scale.repeat(2)
                trainer.model._cut_offsets[len(rest) :].copy_(shifted)
                record_lineage(len(rest), parents)
            return res

        dc.clone = wrapped_clone
        dc.split = wrapped_split

    from hktex.density_controllers.error_densification import ErrorDensificationController

    for dc in trainer.density_controllers:
        if not isinstance(dc, ErrorDensificationController):
            continue

        @torch.no_grad()
        def hybrid_densify(eigalbo_interp, kernel_info, tracer, _dc=dc):
            t0 = time.perf_counter()
            model = trainer.model
            n_before = model.N_sources
            device = model.kernel_locations.device
            selected = _select_native_candidates(_dc, torch.ones(n_before, dtype=torch.bool, device=device))
            cand_ids = torch.where(selected)[0]
            if len(cand_ids) == 0:
                return

            stats = compute_probe_statistics(trainer, probes)
            order = cand_ids[torch.argsort(model._error_accumulator.abs().flatten()[cand_ids], descending=True)]
            cuts, splits, proposals = [], [], {}
            for k in order.tolist():
                if float(stats["H"][k]) < 0.15:
                    continue
                prop = propose_boundary_partition(probes, stats, k)
                if prop is None:
                    continue
                if max(prop["H0"], prop["H1"]) <= 0.35 and prop["gain"] > 0.03:
                    apply_inplace_cut(model, k, prop, stats["radius"][k])
                    cuts.append(k)
                elif int(model._cut_generation[k]) < 6 and (prop["gain"] > 0.03 or prop["balance"] >= 0.2):
                    splits.append(k)
                    proposals[k] = prop

            if cuts:
                reset_cut_optimizer_state(trainer, torch.as_tensor(cuts, device=device, dtype=torch.long))

            handled = torch.zeros(n_before, dtype=torch.bool, device=device)
            if cuts:
                handled[torch.as_tensor(cuts, device=device, dtype=torch.long)] = True
            if splits:
                handled[torch.as_tensor(splits, device=device, dtype=torch.long)] = True

            native_sel = selected & ~handled
            small = (1.0 - model.thresholds) <= _dc.cfg.size_threshold
            clone_mask = native_sel & small
            split_mask = native_sel & ~small
            n_native_clone = int(clone_mask.sum())
            n_native_split = int(split_mask.sum())

            split_uids = (
                model._kernel_uid[torch.as_tensor(splits, device=device, dtype=torch.long)].clone()
                if splits
                else None
            )
            if n_native_clone:
                _dc.clone(clone_mask)
            if n_native_split:
                if n_native_clone:
                    split_mask = torch.cat(
                        [split_mask, torch.zeros(n_native_clone, dtype=torch.bool, device=device)]
                    )
                _dc.split(
                    split_mask,
                    eigalbo_interp=eigalbo_interp,
                    kernel_info=kernel_info,
                    tracer=tracer,
                    base_radius=_dc.cfg.split_radius,
                )

            n_boundary_split = 0
            if splits:
                current_rows = [
                    int(torch.nonzero(model._kernel_uid == uid).flatten()[0]) for uid in split_uids
                ]
                remapped = {row: proposals[orig] for row, orig in zip(current_rows, splits)}
                n_mid = model.N_sources
                n_boundary_split = boundary_guided_split(_dc, current_rows, remapped, trainer)
                record_lineage(n_mid - n_boundary_split, split_uids.repeat(2))

            if events_log is not None:
                events_log.append(
                    {
                        "N_before": n_before,
                        "N_after": model.N_sources,
                        "inplace_cuts": len(cuts),
                        "boundary_splits": n_boundary_split,
                        "native_clones": n_native_clone,
                        "native_splits": n_native_split,
                        "seconds": time.perf_counter() - t0,
                    }
                )

        dc._densify = hybrid_densify
