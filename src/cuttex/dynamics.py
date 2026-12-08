"""Tangent-angle optimization, cross-face frame transport, and periodic scale refresh."""
from __future__ import annotations

import math
import torch

from .forward import BACKFACE, probabilities, query_normals
from .geometry import angle_from_direction, direction_from_angle, mesh_of, source_frames

SCALE_REFRESH_INTERVAL = 50
SCALE_EMA_DECAY = 0.98
MIN_CUT_SCALE = 0.002
MAX_LOG_SHARPNESS = math.log(128.0)


@torch.no_grad()
def accumulate_support_scale(model, ids: torch.Tensor, raw: torch.Tensor, xyz: torch.Tensor):
    """Update EMA raw-response mass M_s and weighted squared distance Q_s."""
    if not hasattr(model, "_scale_mass") or not hasattr(model, "_scale_sq_dist"):
        return
    sq_dist = (xyz[:, None] - model.kernel_locations.detach()[ids]).square().sum(-1)
    model._scale_mass.mul_(SCALE_EMA_DECAY).index_add_(0, ids.flatten(), raw.double().flatten())
    model._scale_sq_dist.mul_(SCALE_EMA_DECAY).index_add_(
        0, ids.flatten(), (raw * sq_dist).double().flatten()
    )


def training_cut_forward(model, ids: torch.Tensor, raw: torch.Tensor, xyz: torch.Tensor):
    """Differentiable CutTex forward parameterized by source-face cut angles phi_s."""
    mesh = mesh_of(model)
    e1, e2, face_normals = source_frames(mesh, model._kernel_face_ids)
    phi = model._cut_angles
    cut_normals = direction_from_angle(phi, e1, e2)[ids]
    signed = (
        (cut_normals * (xyz[:, None] - model.kernel_locations[ids])).sum(-1)
        / model._cut_scales[ids]
        - model._cut_offsets[ids]
    )
    enabled = model._cut_enabled[ids]
    mask = torch.where(
        enabled,
        torch.sigmoid(-model._cut_log_sharpnesses[ids].exp() * signed),
        torch.ones_like(signed),
    )
    bf_gate = torch.sigmoid(
        (query_normals(xyz)[:, None] * face_normals[ids]).sum(-1) / BACKFACE["temperature"]
    )
    mask = torch.where(enabled, mask * bf_gate, mask)
    if torch.is_grad_enabled():
        accumulate_support_scale(model, ids, raw.detach(), xyz.detach())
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


def _zero_optimizer_rows(optimizer: torch.optim.Optimizer, param: torch.Tensor, rows: torch.Tensor):
    state = optimizer.state.get(param, {})
    for val in state.values():
        if isinstance(val, torch.Tensor) and val.shape == param.shape:
            val[rows] = 0


@torch.no_grad()
def sync_angles_before_step(model, optimizer: torch.optim.Optimizer):
    """Adopt discrete cut edits from ADC events before Adam steps phi_s."""
    mesh = mesh_of(model)
    e1_ref, e2_ref, _ = source_frames(mesh, model._cut_angle_face_ids)
    expected = direction_from_angle(model._cut_angles, e1_ref, e2_ref)
    unit_dir = model._cut_directions / model._cut_directions.norm(dim=1, keepdim=True).clamp(min=1e-10)
    edited = (unit_dir - expected).norm(dim=1) > 1e-4
    if bool(edited.any()):
        rows = torch.nonzero(edited).flatten()
        e1_cur, e2_cur, normal_cur = source_frames(mesh, model._kernel_face_ids[rows])
        phi_new, unit_cur = angle_from_direction(
            model._cut_directions[rows], e1_cur, e2_cur, normal_cur
        )
        model._cut_angles[rows] = phi_new
        model._cut_directions[rows] = unit_cur
        model._cut_angle_face_ids[rows] = model._kernel_face_ids[rows]
        if model._cut_angles.grad is not None:
            model._cut_angles.grad[rows] = 0
        _zero_optimizer_rows(optimizer, model._cut_angles, rows)


@torch.no_grad()
def sync_angles_after_step(model):
    """Transfer phi_s across triangle boundaries after GeodesicOpt steps."""
    mesh = mesh_of(model)
    e1_old, e2_old, _ = source_frames(mesh, model._cut_angle_face_ids)
    e1_new, e2_new, normal_new = source_frames(mesh, model._kernel_face_ids)
    crossed = model._kernel_face_ids != model._cut_angle_face_ids
    if bool(crossed.any()):
        old_dir = direction_from_angle(model._cut_angles[crossed], e1_old[crossed], e2_old[crossed])
        proj = old_dir - (old_dir * normal_new[crossed]).sum(1, keepdim=True) * normal_new[crossed]
        valid = proj.norm(dim=1) >= 1e-6
        unit = torch.where(
            valid[:, None],
            proj / proj.norm(dim=1, keepdim=True).clamp(min=1e-12),
            e1_new[crossed],
        )
        phi_transferred = torch.atan2(
            (unit * e2_new[crossed]).sum(1), (unit * e1_new[crossed]).sum(1)
        )
        model._cut_angles[crossed] = phi_transferred
    model._cut_angles.copy_(torch.remainder(model._cut_angles + math.pi, 2.0 * math.pi) - math.pi)
    model._cut_directions.copy_(direction_from_angle(model._cut_angles, e1_new, e2_new))
    model._cut_angle_face_ids.copy_(model._kernel_face_ids)


@torch.no_grad()
def refresh_cut_scales(model, optimizer: torch.optim.Optimizer | None = None) -> int:
    """Refresh auxiliary RMS support scales R_s (preserving forward cuts within sharpness bounds)."""
    ready = model._scale_mass >= 1.0
    if not bool(ready.any()):
        return 0
    new_scale = (
        (model._scale_sq_dist[ready] / model._scale_mass[ready]).sqrt().float().clamp(min=MIN_CUT_SCALE)
    )
    ratio = model._cut_scales[ready] / new_scale
    model._cut_scales[ready] = new_scale
    model._cut_offsets[ready] *= ratio
    model._cut_log_sharpnesses[ready] = (
        model._cut_log_sharpnesses[ready] - ratio.log()
    ).clamp(0.0, MAX_LOG_SHARPNESS)
    if optimizer is not None:
        state = optimizer.state.get(model._cut_offsets, {})
        if "exp_avg" in state:
            state["exp_avg"][ready] *= ratio
        if "exp_avg_sq" in state:
            state["exp_avg_sq"][ready] *= ratio.square()
    return int(ready.sum())


class CutParameterAdam(torch.optim.Adam):
    """Adam optimizer for (_cut_angles, _cut_offsets, _cut_log_sharpnesses, _height_logits).

    Runs sync_angles_before_step right before stepping (after ADC events) and defers
    cross-face transport until GeodesicOpt has updated _kernel_face_ids.
    """

    def __init__(self, params, model):
        super().__init__(params)
        self._cuttex_model = model

    @torch.no_grad()
    def step(self, closure=None):
        sync_angles_before_step(self._cuttex_model, self)
        return super().step(closure)


def attach_cut_parameters(trainer, lr_angle=0.004, lr_offset=0.001, lr_sharpness=0.002, lr_height=0.002):
    """Attach learnable CutTex parameters, buffers, and CutParameterAdam to an HKTex trainer."""
    model = trainer.model
    n = model.N_sources
    device = model.kernel_locations.device

    init_dir = torch.zeros((n, 3), dtype=torch.float32, device=device)
    init_dir[:, 0] = 1.0
    model.register_parameter("_cut_directions", torch.nn.Parameter(init_dir, requires_grad=False))
    model.register_parameter("_cut_angles", torch.nn.Parameter(torch.zeros(n, device=device)))
    model.register_parameter("_cut_offsets", torch.nn.Parameter(torch.ones(n, device=device)))
    model.register_parameter(
        "_cut_log_sharpnesses", torch.nn.Parameter(torch.full((n,), math.log(16.0), device=device))
    )
    model.register_parameter("_height_logits", torch.nn.Parameter(torch.zeros(n, device=device)))

    model.register_buffer("_cut_enabled", torch.zeros(n, dtype=torch.bool, device=device))
    model.register_buffer("_cut_scales", torch.full((n,), 0.05, dtype=torch.float32, device=device))
    model.register_buffer("_cut_angle_face_ids", model._kernel_face_ids.clone())
    model.register_buffer("_scale_mass", torch.zeros(n, dtype=torch.float64, device=device))
    model.register_buffer("_scale_sq_dist", torch.zeros(n, dtype=torch.float64, device=device))
    model.register_buffer("_cut_generation", torch.zeros(n, dtype=torch.long, device=device))
    model.register_buffer("_kernel_uid", torch.arange(n, dtype=torch.long, device=device))
    model.register_buffer("_kernel_parent", torch.full((n,), -1, dtype=torch.long, device=device))

    cut_opt = CutParameterAdam(
        [
            {"params": [model._cut_angles], "lr": lr_angle, "name": "model._cut_angles"},
            {"params": [model._cut_offsets], "lr": lr_offset, "name": "model._cut_offsets"},
            {
                "params": [model._cut_log_sharpnesses],
                "lr": lr_sharpness,
                "name": "model._cut_log_sharpnesses",
            },
            {"params": [model._height_logits], "lr": lr_height, "name": "model._height_logits"},
        ],
        model=model,
    )
    trainer.optimizers.append(cut_opt)
    trainer.schedulers.append(torch.optim.lr_scheduler.StepLR(cut_opt, step_size=1000, gamma=0.5))

    with torch.no_grad():
        model._kernel_colours.copy_((model._mean_colour + model.kernel_colours).clamp(0.0, 1.0))
        model._mean_colour.zero_()
    model.cfg.allow_negative_colours = False

    for dc in trainer.density_controllers:
        dc._optimizers = trainer.optimizers
        dc.refresh_state()
        dc.check_sanity()
    return cut_opt


def sync_initial_angles(model):
    """Initialize _cut_angles and _cut_directions in the host triangle frame after TLS cut fitting."""
    with torch.no_grad():
        mesh = mesh_of(model)
        e1, e2, normal = source_frames(mesh, model._kernel_face_ids)
        phi, unit_dir = angle_from_direction(model._cut_directions, e1, e2, normal)
        model._cut_angles.copy_(phi)
        model._cut_directions.copy_(unit_dir)
        model._cut_angle_face_ids.copy_(model._kernel_face_ids)
