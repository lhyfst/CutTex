"""End-to-end HKTex and CutTex fitting & side-by-side comparison pipelines."""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# FAISS must bind the environment's C++ runtime before PyTorch/SciPy on some
# conda installations. Keep import optional so codec-only CPU use still works.
try:
    import faiss as _faiss  # noqa: F401
except ImportError:
    _faiss = None

import numpy as np
import torch

from .codec import decode, encode
from .density_control import install_hybrid_density_controller
from .dynamics import (
    MAX_LOG_SHARPNESS,
    SCALE_REFRESH_INTERVAL,
    attach_cut_parameters,
    refresh_cut_scales,
    sync_angles_after_step,
    sync_initial_angles,
    training_cut_forward,
)
from .export import export_clean_state_dict
from .forward import from_alpha_lean, runtime_from_state
from .geometry import (
    install_deterministic_albo,
    install_float64_tracer,
    install_mesh_barycentrics,
    repair_kernel_barycentrics,
)
from .initialization import (
    build_multiview_surface_probes,
    build_uv_surface_probes,
    fit_initial_cuts_from_probes,
)
from .pruning import evaluate_single_cut_effects, select_revocable_cuts
from .visualize import (
    build_3d_turntable_queries,
    build_uv_atlas_queries,
    compose_3d_view,
    evaluate_surface_rgb,
    sample_gt_uv_rgb,
    save_multiview_comparison_figure,
    save_uv_comparison_figure,
    scatter_uv_atlas,
)


from . import HKTEX_PINNED_COMMIT, HKTEX_PINNED_REPOSITORY


def ensure_hktex_on_path(hktex_root: str | Path | None = None) -> Path:
    """Locate the external HKTex checkout and register it on sys.path."""
    repo_root = Path(__file__).resolve().parents[2]
    if hktex_root is not None:
        root = Path(hktex_root).expanduser().resolve()
    elif os.environ.get("HKTEX_ROOT"):
        root = Path(os.environ["HKTEX_ROOT"]).expanduser().resolve()
    else:
        root = repo_root / "external" / "hktex"

    if not (root / "hktex").is_dir():
        raise FileNotFoundError(
            f"HKTex package directory not found at {root}.\n"
            "Clone the external HKTex repository with:\n"
            f"  git clone {HKTEX_PINNED_REPOSITORY} external/hktex\n"
            f"  git -C external/hktex checkout {HKTEX_PINNED_COMMIT}\n"
            "or pass --hktex-root /path/to/hktex (or set HKTEX_ROOT)."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def install_cuttex_knn_dispatch():
    """Install instance-scoped warm-up RGB and CutTex forward hooks on HeatKernelTextureKNN."""
    from hktex.modules.heat_kernel_texture_knn import HeatKernelTextureKNN

    if getattr(HeatKernelTextureKNN, "_cuttex_dispatch_installed", False):
        return
    orig_prepare = HeatKernelTextureKNN.prepare_points
    orig_diffuse = HeatKernelTextureKNN.diffuse_heat_kernels

    def prepare_points(self, *args, **kwargs):
        info = orig_prepare(self, *args, **kwargs)
        if getattr(self, "_cuttex_mode", None) == "cuttex":
            mesh = kwargs["mesh"]
            face_ids = kwargs["face_ids"]
            pts = kwargs.get("pts")
            xyz = (
                pts.clone()
                if pts is not None
                else mesh.barycentric_to_cartesian(kwargs["barys"], mesh.get_face_vertices(face_ids))
            )
            xyz.query_normals = mesh.fnorms[face_ids.long()]
            info["_cuttex_xyz"] = xyz
        return info

    def diffuse_heat_kernels(self, eigalbo_interp, pts_info):
        mode = getattr(self, "_cuttex_mode", None)
        if mode is None:
            return orig_diffuse(self, eigalbo_interp=eigalbo_interp, pts_info=pts_info)

        ids = pts_info["indices"]
        heat, heat_norm = eigalbo_interp.diffuse_heat(
            pts_info["albo_evals"], pts_info["albo_evecs"], ids, weights=pts_info["weights"]
        )
        diffused = (heat_norm if heat_norm is not None else heat) ** self.cfg.power_diffused_diracs
        raw = self.kernel_filter_func(
            diffused, epsilon=self.thresholds[ids], sharpness=self.sharpnesses[ids]
        )
        if mode == "warmup_rgb":
            k_use = min(self.cfg.knn_inner_k, raw.shape[1])
            value, slot = raw.topk(k_use, dim=1)
            chosen = ids.gather(1, slot)
            total = value.sum(dim=1)
            prob = value / total[:, None].clamp(min=1e-20)
            cov = total.clamp(max=1.0)
            colour = (cov[:, None] * (prob[..., None] * self.kernel_colours[chosen]).sum(dim=1)).clamp(
                0.0, 1.0
            )
            return colour, None, chosen.T[..., None], value.T[..., None]
        if mode == "rgb_blend":
            k_use = min(self.cfg.knn_inner_k, raw.shape[1])
            value, slot = raw.topk(k_use, dim=1)
            chosen = ids.gather(1, slot)
            total = value.sum(dim=1)
            prob = value / total[:, None].clamp(min=1e-20)
            mixed = (prob[..., None] * self.kernel_colours[chosen]).sum(dim=1)
            nearest = self.kernel_colours[ids[:, 0]]
            colour = torch.where(prob.sum(dim=1, keepdim=True) > 0.5, mixed, nearest).clamp(0.0, 1.0)
            return colour, None, chosen.T[..., None], (prob * total[:, None]).T[..., None]
        if mode == "cuttex":
            colour, _, chosen, contrib = training_cut_forward(self, ids, raw, pts_info["_cuttex_xyz"])
            return colour, None, chosen.T[..., None], contrib.T[..., None]
        raise ValueError(f"Unknown _cuttex_mode: {mode}")

    HeatKernelTextureKNN.prepare_points = prepare_points
    HeatKernelTextureKNN.diffuse_heat_kernels = diffuse_heat_kernels
    HeatKernelTextureKNN._cuttex_dispatch_installed = True


def _install_uv_init_safeguards():
    """Preserve original UV seam coordinates at step 0; convert to bounded RGB only for CutTex."""
    from hktex.modules.mesh import Mesh
    from hktex.trainers.uv_texture import UvTextureTrainer

    if getattr(UvTextureTrainer, "_cuttex_init_patched", False):
        return
    orig_init = UvTextureTrainer.data_dependent_initialisation

    def patched_init(self, random_ratio=0.5):
        dataset = self.datamodule.train_dataloader().dataset
        inner = dataset
        while not hasattr(inner, "tex_img") and hasattr(inner, "inner_dataset"):
            inner = inner.inner_dataset
        attached = False
        if hasattr(inner, "tex_img") and not hasattr(dataset, "tex_img"):
            dataset.tex_img = inner.tex_img
            attached = True

        tm = self.datamodule.mesh
        old_mesh = self.mesh
        temp_mesh = Mesh(
            tm.original_vertices,
            tm.original_faces,
            tm.face_normals,
            np.zeros_like(tm.original_vertices),
            uv=torch.as_tensor(tm.original_uv, device=self.device).float(),
            device=self.device,
        )
        orig_choice = np.random.choice

        def safe_choice(a, size=None, replace=True, p=None):
            if p is not None and size is not None and not replace:
                pos = int((p > 0).sum())
                if size > pos:
                    size = pos
            return orig_choice(a, size=size, replace=replace, p=p)

        self.mesh = temp_mesh
        np.random.choice = safe_choice
        try:
            res = orig_init(self, random_ratio=random_ratio)
        finally:
            np.random.choice = orig_choice
            self.mesh = old_mesh
            if attached:
                del dataset.tex_img

        # Keep native signed-residual colours for baseline HKTex; switch to bounded [0, 1] RGB for CutTex
        if getattr(self.model, "_cuttex_mode", None) is not None:
            with torch.no_grad():
                self.model._kernel_colours.copy_(
                    (self.model._mean_colour + self.model.kernel_colours).clamp(0.0, 1.0)
                )
                self.model._mean_colour.zero_()
            self.model.cfg.allow_negative_colours = False
            self.model._mean_colour.requires_grad_(False)
        return res

    UvTextureTrainer.data_dependent_initialisation = patched_init
    UvTextureTrainer._cuttex_init_patched = True


VALID_ABLATIONS = ("full", "rgb_blend", "cut_lines", "virtual_heights")


def _psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(mse, 1e-12))


def _resolve_cuttex_options(cfg, *, ablation: str | None, warmup_iters: int | None, warmup_steps: int | None, revoke_cuts_tol: float | None):
    """Merge CutTex options from YAML `variables.cuttex` with explicit CLI/API arguments."""
    raw_vars = getattr(cfg, "variables", None) or {}
    ct_vars = raw_vars.get("cuttex", {}) if hasattr(raw_vars, "get") else {}
    eff_ablation = str(ablation if ablation is not None else ct_vars.get("ablation", "full"))
    if eff_ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unsupported ablation stage {eff_ablation!r}; choose from {VALID_ABLATIONS}")
    eff_warmup_iters = int(warmup_iters if warmup_iters is not None else ct_vars.get("warmup_iters", 400))
    eff_warmup_steps = int(warmup_steps if warmup_steps is not None else ct_vars.get("warmup_steps", 256))
    raw_tol = revoke_cuts_tol if revoke_cuts_tol is not None else ct_vars.get("revoke_cuts_tol", None)
    eff_tol = float(raw_tol) if raw_tol is not None else None
    return eff_ablation, eff_warmup_iters, eff_warmup_steps, eff_tol


@torch.no_grad()
def _verify_ctxlean_roundtrip(
    model_proxy, clean_state: dict, blob: bytes, power: int, n_eval: int = 8192, ablation: str = "full"
) -> dict:
    """Verify cold-start CTXLEAN2 decoding matches the trained model on random surface queries."""
    decoded_state, dec_power = decode(blob, clean_state)
    if dec_power != power:
        raise RuntimeError(f"Decoded power {dec_power} != expected {power}")
    model = model_proxy.model
    mesh = model_proxy.mesh
    eig = model_proxy.eigalbo_interp
    device = model.kernel_locations.device
    live_rt = runtime_from_state(clean_state, inner_k=model.cfg.knn_inner_k, device=device, ablation=ablation)
    dec_rt = runtime_from_state(decoded_state, inner_k=model.cfg.knn_inner_k, device=device, ablation=ablation)

    rng = np.random.default_rng(101)
    f_verts = mesh.verts[mesh.faces.long()].cpu().numpy()
    areas = np.linalg.norm(
        np.cross(f_verts[:, 1] - f_verts[:, 0], f_verts[:, 2] - f_verts[:, 0]), axis=1
    )
    fids_np = rng.choice(len(areas), size=n_eval, replace=True, p=areas / areas.sum())
    u = np.sqrt(rng.random(n_eval, dtype=np.float32))
    v = rng.random(n_eval, dtype=np.float32)
    barys_np = np.stack([1.0 - u, u * (1.0 - v), u * v], axis=1)

    enabled = clean_state["_cut_enabled"].bool()
    order = torch.cat([torch.nonzero(enabled).flatten(), torch.nonzero(~enabled).flatten()])
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(len(order))
    inv_order = inv_order.to(device)

    model_proxy.prepare_knn()
    max_diff = 0.0
    try:
        for start in range(0, n_eval, 2048):
            fid = torch.as_tensor(fids_np[start : start + 2048], device=device, dtype=torch.long)
            bary = torch.as_tensor(barys_np[start : start + 2048], device=device, dtype=torch.float32)
            info = model.prepare_points(
                mesh=mesh, eigalbo_interp=eig, face_ids=fid, barys=bary, pts=None
            )
            ids = info["indices"]
            heat, heat_norm = eig.diffuse_heat(
                info["albo_evals"], info["albo_evecs"], ids, weights=info["weights"]
            )
            diffused = (heat_norm if heat_norm is not None else heat) ** power
            raw = model.kernel_filter_func(
                diffused, epsilon=model.thresholds[ids], sharpness=model.sharpnesses[ids]
            )
            xyz = mesh.barycentric_to_cartesian(bary, mesh.get_face_vertices(fid))
            xyz.query_normals = mesh.fnorms[fid]
            col_live = from_alpha_lean(live_rt, ids, raw, xyz)[0]
            col_dec = from_alpha_lean(dec_rt, inv_order[ids], raw, xyz)[0]
            max_diff = max(max_diff, float((col_live - col_dec).abs().max()))
    finally:
        model_proxy.reset_knn()

    if max_diff > 1e-4:
        raise RuntimeError(f"CTXLEAN2 cold-start verification exceeded tolerance: {max_diff}")
    return {"checked_points": n_eval, "maxabs_rgb": max_diff}


def _evaluate_surface_32k(trainer) -> tuple[float, float]:
    """Evaluate area-uniform 32,768-point surface MSE and PSNR against the UV texture."""
    eval_rng = np.random.default_rng(102)
    f_verts = trainer.mesh.verts[trainer.mesh.faces.long()].cpu().numpy()
    areas = np.linalg.norm(
        np.cross(f_verts[:, 1] - f_verts[:, 0], f_verts[:, 2] - f_verts[:, 0]), axis=1
    )
    fids = eval_rng.choice(len(areas), size=32768, replace=True, p=areas / areas.sum())
    u = np.sqrt(eval_rng.random(32768, dtype=np.float32))
    v = eval_rng.random(32768, dtype=np.float32)
    barys = np.stack([1.0 - u, u * (1.0 - v), u * v], axis=1)

    pred_rgb = evaluate_surface_rgb(trainer, fids, barys, batch_size=2048)
    tm = trainer.datamodule.mesh
    tex_img = getattr(trainer.datamodule.train_dataset, "tex_img", None) or tm.visual.material.image
    gt_rgb = sample_gt_uv_rgb(tm, tex_img, fids, barys)
    mse = float(np.square(pred_rgb - gt_rgb).mean())
    return mse, _psnr_from_mse(mse)


@torch.no_grad()
def _apply_optional_cut_revocation(trainer, tolerance: float, n_probe: int = 8192) -> dict:
    """Optionally revoke low-impact cuts on two independent UV surface probe sets."""
    model = trainer.model
    mesh = trainer.mesh
    eig = trainer.eigalbo_interp
    device = model.kernel_locations.device
    power = int(model.cfg.power_diffused_diracs)
    before_cuts = int(model._cut_enabled.sum())
    if before_cuts == 0:
        return {"before_cuts": 0, "after_cuts": 0, "revoked": 0, "tolerance": tolerance}

    rng = np.random.default_rng(104)
    f_verts = mesh.verts[mesh.faces.long()].cpu().numpy()
    areas = np.linalg.norm(
        np.cross(f_verts[:, 1] - f_verts[:, 0], f_verts[:, 2] - f_verts[:, 0]), axis=1
    )
    total = 2 * n_probe
    fids_np = rng.choice(len(areas), size=total, replace=True, p=areas / areas.sum())
    u = np.sqrt(rng.random(total, dtype=np.float32))
    v = rng.random(total, dtype=np.float32)
    barys_np = np.stack([1.0 - u, u * (1.0 - v), u * v], axis=1)

    tm = trainer.datamodule.mesh
    tex_img = getattr(trainer.datamodule.train_dataset, "tex_img", None) or tm.visual.material.image
    gt_np = sample_gt_uv_rgb(tm, tex_img, fids_np, barys_np)

    def _make_batches(sl: slice):
        batches = []
        sub_f = fids_np[sl]
        sub_b = barys_np[sl]
        sub_gt = gt_np[sl]
        for start in range(0, len(sub_f), 1024):
            fid = torch.as_tensor(sub_f[start : start + 1024], device=device, dtype=torch.long)
            bary = torch.as_tensor(sub_b[start : start + 1024], device=device, dtype=torch.float32)
            tgt = torch.as_tensor(sub_gt[start : start + 1024], device=device, dtype=torch.float32)
            info = model.prepare_points(mesh=mesh, eigalbo_interp=eig, face_ids=fid, barys=bary, pts=None)
            ids = info["indices"]
            heat, heat_norm = eig.diffuse_heat(
                info["albo_evals"], info["albo_evecs"], ids, weights=info["weights"]
            )
            diffused = (heat_norm if heat_norm is not None else heat) ** power
            raw = model.kernel_filter_func(
                diffused, epsilon=model.thresholds[ids], sharpness=model.sharpnesses[ids]
            )
            xyz = mesh.barycentric_to_cartesian(bary, mesh.get_face_vertices(fid))
            xyz.query_normals = mesh.fnorms[fid]
            batches.append((ids, raw, xyz, tgt))
        return batches

    trainer.prepare_knn()
    try:
        batches_a = _make_batches(slice(0, n_probe))
        batches_b = _make_batches(slice(n_probe, total))
        effects_a = evaluate_single_cut_effects(model, batches_a)
        revoked_ids, rev_info = select_revocable_cuts(
            model, effects_a, lambda: batches_b, tolerance=tolerance
        )
        if len(revoked_ids) > 0:
            model._cut_enabled[revoked_ids] = False
    finally:
        trainer.reset_knn()

    after_cuts = int(model._cut_enabled.sum())
    return {
        "before_cuts": before_cuts,
        "after_cuts": after_cuts,
        "revoked": int(len(revoked_ids)),
        "tolerance": tolerance,
        "joint_rel_increase_b": rev_info.get("joint_rel_increase_b", 0.0),
    }


def _setup_uv_trainer(
    mesh_path: str | Path,
    eigen_cache_dir: Path,
    config_path: str | Path | None,
    n_sources: int | None,
    max_kernels: int | None,
    total_iters: int | None,
    power: int | None,
    seed: int,
    hktex_root: str | Path | None,
    cli_overrides: list[str] | tuple[str, ...] | None = None,
):
    import faiss  # noqa: F401

    hktex_dir = ensure_hktex_on_path(hktex_root)
    import hktex
    from hktex.utils.config import load_config
    from hktex.utils.misc import seed_everything

    install_deterministic_albo()
    install_mesh_barycentrics()
    install_float64_tracer()
    install_cuttex_knn_dispatch()
    _install_uv_init_safeguards()

    repo_root = Path(__file__).resolve().parents[2]
    cfg_file = (
        Path(config_path)
        if config_path is not None
        else repo_root / "configs" / "texture_cuttex.yaml"
    )
    render_cfg_file = hktex_dir / "configs" / "render.yaml"
    mesh_abs = Path(mesh_path).resolve()
    eigen_cache_dir.mkdir(parents=True, exist_ok=True)
    eigen_cache_anchor = eigen_cache_dir / mesh_abs.name

    overrides = [
        f"exp_root_dir={eigen_cache_dir / '_trial'}",
        f"seed={seed}",
        "use_timestamp=False",
        "optim.save_model=False",
        "optim.save_logs=False",
    ]
    if cli_overrides:
        overrides.extend(cli_overrides)
    overrides.extend(
        [
            f"data.mesh_path={mesh_abs}",
            f"trainer.eigen_albo.mesh_path={eigen_cache_anchor}",
        ]
    )
    if n_sources is not None:
        overrides.append(f"trainer.model.n_sources={n_sources}")
    if total_iters is not None:
        overrides.append(f"optim.iters={total_iters}")
    cfg = load_config(str(cfg_file), str(render_cfg_file), cli_args=overrides, n_gpus=1)
    eff_power = int(power) if power is not None else int(cfg.trainer.model.get("power_diffused_diracs", 1))
    cfg.trainer.model.power_diffused_diracs = eff_power
    n_src_cfg = int(cfg.trainer.model.n_sources)
    for dc_cfg in cfg.trainer.density_controllers:
        for interval_key in (
            "prune_interval",
            "accumulation_interval",
            "densify_interval",
            "error_accumulation_interval",
        ):
            if interval_key in dc_cfg.args and int(dc_cfg.args[interval_key]) < 1:
                dc_cfg.args[interval_key] = 1
        if "max_kernels" in dc_cfg.args:
            target_max = int(max_kernels) if max_kernels is not None else int(dc_cfg.args.max_kernels)
            dc_cfg.args.max_kernels = max(target_max, n_src_cfg)

    seed_everything(int(cfg.seed))
    datamodule = hktex.find(cfg.data_type)(cfg.data)
    datamodule.prepare_data()
    datamodule.setup("fit")
    trainer = hktex.find(cfg.trainer_type)(cfg.trainer, datamodule, renderer_cfg=cfg.renderer)
    return cfg, trainer


def fit_hktex_uv_texture(
    mesh_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    n_sources: int | None = None,
    max_kernels: int | None = None,
    total_iters: int | None = None,
    power: int | None = None,
    seed: int = 0,
    hktex_root: str | Path | None = None,
    eigen_cache_dir: str | Path | None = None,
    log_interval: int = 250,
    return_trainer: bool = False,
    cli_overrides: list[str] | tuple[str, ...] | None = None,
):
    """Train baseline HKTex on a UV-textured 3D mesh under identical budget & spectral basis."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(eigen_cache_dir) if eigen_cache_dir is not None else out_dir / "_eigen_cache"

    t_start = time.perf_counter()
    cfg, trainer = _setup_uv_trainer(
        mesh_path=mesh_path,
        eigen_cache_dir=cache_dir,
        config_path=config_path,
        n_sources=n_sources,
        max_kernels=max_kernels,
        total_iters=total_iters,
        power=power,
        seed=seed,
        hktex_root=hktex_root,
        cli_overrides=cli_overrides,
    )
    eff_power = int(cfg.trainer.model.power_diffused_diracs)
    iters = int(cfg.optim.iters)
    trainer.model._cuttex_mode = None
    trainer.data_dependent_initialisation(random_ratio=cfg.trainer.data_initialisation_random_ratio)
    repair_kernel_barycentrics(trainer.model, trainer.mesh)

    dataloader = trainer.datamodule.train_dataloader()
    batch_iter = iter(dataloader)

    for step in range(iters):
        batch = next(batch_iter)
        ki = trainer.prepare_knn()
        batch = trainer.prepare_batch(batch)
        pred, k_con, k_idx, k_weight = trainer.forward_knn(batch)
        loss, err = trainer.compute_loss(pred, batch["colour"], data=batch)
        for dc in trainer.density_controllers:
            dc.pre_backward_step(
                step=step,
                rendered_colours=pred,
                gt_colours=batch["colour"],
                kernel_contributions=k_con,
                topk_kernel_idxs=k_idx,
                topk_kernel_contribs=k_weight,
            )
        loss.backward()
        for dc in trainer.density_controllers:
            dc.refresh_state()
            dc.post_backward_step(
                step=step, eigalbo_interp=trainer.eigalbo_interp, kernel_info=ki, tracer=trainer.tracer
            )
        for opt in trainer.optimizers:
            opt.step()
            opt.zero_grad()
        for sch in trainer.schedulers:
            sch.step()
        trainer.model.post_optimizer_step()
        repair_kernel_barycentrics(trainer.model, trainer.mesh)
        trainer.mark_knn_dirty()
        trainer.datamodule.update_errors(batch["pool_indices"], err.detach())
        trainer.reset_knn()
        if log_interval and ((step + 1) % log_interval == 0 or step + 1 == iters):
            print(
                f"[HKTex  {step + 1:4d}/{iters}] N={trainer.model.N_sources} loss={float(loss.detach()):.6f}",
                flush=True,
            )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    surface_mse, surface_psnr = _evaluate_surface_32k(trainer)

    clean_state = export_clean_state_dict(trainer.model)
    torch.save(clean_state, out_dir / "model.pt")
    if eigen_cache_dir is None and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    summary = {
        "method": "hktex",
        "task": "uv_texture_fitting",
        "mesh_path": Path(mesh_path).name,
        "seed": int(cfg.seed),
        "power": eff_power,
        "total_iters": iters,
        "N": int(trainer.model.N_sources),
        "surface_32k_mse": surface_mse,
        "surface_32k_psnr": surface_psnr,
        "train_seconds": elapsed,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if return_trainer:
        return summary, trainer
    return summary


def fit_uv_texture(
    mesh_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    n_sources: int | None = None,
    max_kernels: int | None = None,
    total_iters: int | None = None,
    warmup_iters: int | None = None,
    power: int | None = None,
    seed: int = 0,
    ablation: str | None = None,
    revoke_cuts_tol: float | None = None,
    hktex_root: str | Path | None = None,
    eigen_cache_dir: str | Path | None = None,
    log_interval: int = 250,
    return_trainer: bool = False,
    cli_overrides: list[str] | tuple[str, ...] | None = None,
):
    """Train CutTex end-to-end on a UV-textured 3D mesh and export model.pt + model.ctxlean."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(eigen_cache_dir) if eigen_cache_dir is not None else out_dir / "_eigen_cache"

    t_start = time.perf_counter()
    cfg, trainer = _setup_uv_trainer(
        mesh_path=mesh_path,
        eigen_cache_dir=cache_dir,
        config_path=config_path,
        n_sources=n_sources,
        max_kernels=max_kernels,
        total_iters=total_iters,
        power=power,
        seed=seed,
        hktex_root=hktex_root,
        cli_overrides=cli_overrides,
    )
    eff_power = int(cfg.trainer.model.power_diffused_diracs)
    eff_ablation, cfg_warmup_iters, _, eff_revoke_tol = _resolve_cuttex_options(
        cfg,
        ablation=ablation,
        warmup_iters=warmup_iters,
        warmup_steps=None,
        revoke_cuts_tol=revoke_cuts_tol,
    )
    iters = int(cfg.optim.iters)
    eff_warmup = cfg_warmup_iters if cfg_warmup_iters < iters else max(20, iters // 5)

    trainer.model._cuttex_ablation = eff_ablation
    trainer.model._cuttex_mode = "warmup_rgb"
    trainer.data_dependent_initialisation(random_ratio=cfg.trainer.data_initialisation_random_ratio)

    dataloader = trainer.datamodule.train_dataloader()
    sampler = dataloader.dataset
    batch_iter = iter(dataloader)

    for step in range(eff_warmup):
        batch = next(batch_iter)
        ki = trainer.prepare_knn()
        batch = trainer.prepare_batch(batch)
        pred, k_con, k_idx, k_weight = trainer.forward_knn(batch)
        loss, err = trainer.compute_loss(pred, batch["colour"], data=batch)
        for dc in trainer.density_controllers:
            dc.pre_backward_step(
                step=step,
                rendered_colours=pred,
                gt_colours=batch["colour"],
                kernel_contributions=k_con,
                topk_kernel_idxs=k_idx,
                topk_kernel_contribs=k_weight,
            )
        loss.backward()
        for dc in trainer.density_controllers:
            dc.refresh_state()
            dc.post_backward_step(
                step=step, eigalbo_interp=trainer.eigalbo_interp, kernel_info=ki, tracer=trainer.tracer
            )
        for opt in trainer.optimizers:
            opt.step()
            opt.zero_grad()
        for sch in trainer.schedulers:
            sch.step()
        trainer.model.post_optimizer_step()
        with torch.no_grad():
            trainer.model._kernel_colours.clamp_(0.0, 1.0)
        repair_kernel_barycentrics(trainer.model, trainer.mesh)
        trainer.mark_knn_dirty()
        trainer.datamodule.update_errors(batch["pool_indices"], err.detach())
        trainer.reset_knn()
        if log_interval and (step + 1) % log_interval == 0:
            print(
                f"[Warmup {step + 1:4d}/{iters}] N={trainer.model.N_sources} loss={float(loss.detach()):.6f}",
                flush=True,
            )

    repair_kernel_barycentrics(trainer.model, trainer.mesh)
    adc_events = []
    if eff_ablation == "rgb_blend":
        cut_opt = None
        init_stats = {"enabled": 0, "stage": "rgb_blend"}
        trainer.model._cuttex_mode = "rgb_blend"
    else:
        probes = build_uv_surface_probes(trainer, sampler)
        lr_height = 0.0 if eff_ablation == "cut_lines" else 0.002
        cut_opt = attach_cut_parameters(trainer, lr_height=lr_height)
        if eff_ablation == "cut_lines":
            trainer.model._height_logits.requires_grad_(False)
        init_stats = fit_initial_cuts_from_probes(trainer, probes)
        sync_initial_angles(trainer.model)
        install_hybrid_density_controller(trainer, probes, events_log=adc_events)
        trainer.model._cuttex_mode = "cuttex"
    trainer.reset_knn()

    for step in range(eff_warmup, iters):
        batch = next(batch_iter)
        ki = trainer.prepare_knn()
        batch = trainer.prepare_batch(batch)
        pred, k_con, k_idx, k_weight = trainer.forward_knn(batch)
        loss, err = trainer.compute_loss(pred, batch["colour"], data=batch)
        for dc in trainer.density_controllers:
            dc.pre_backward_step(
                step=step,
                rendered_colours=pred,
                gt_colours=batch["colour"],
                kernel_contributions=k_con,
                topk_kernel_idxs=k_idx,
                topk_kernel_contribs=k_weight,
            )
        loss.backward()
        for dc in trainer.density_controllers:
            dc.refresh_state()
            dc.post_backward_step(
                step=step, eigalbo_interp=trainer.eigalbo_interp, kernel_info=ki, tracer=trainer.tracer
            )
        for opt in trainer.optimizers:
            opt.step()
            opt.zero_grad()
        for sch in trainer.schedulers:
            sch.step()
        trainer.model.post_optimizer_step()
        if eff_ablation != "rgb_blend":
            sync_angles_after_step(trainer.model)
        with torch.no_grad():
            trainer.model._kernel_colours.clamp_(0.0, 1.0)
            if eff_ablation != "rgb_blend":
                trainer.model._cut_log_sharpnesses.clamp_(0.0, MAX_LOG_SHARPNESS)
        repair_kernel_barycentrics(trainer.model, trainer.mesh)
        if eff_ablation != "rgb_blend" and (step + 1 - eff_warmup) % SCALE_REFRESH_INTERVAL == 0:
            refresh_cut_scales(trainer.model, cut_opt)
        trainer.mark_knn_dirty()
        trainer.datamodule.update_errors(batch["pool_indices"], err.detach())
        trainer.reset_knn()
        if log_interval and ((step + 1) % log_interval == 0 or step + 1 == iters):
            n_cuts = int(trainer.model._cut_enabled.sum()) if eff_ablation != "rgb_blend" else 0
            print(
                f"[CutTex {step + 1:4d}/{iters}] N={trainer.model.N_sources} cuts={n_cuts} loss={float(loss.detach()):.6f}",
                flush=True,
            )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start

    revocation_info = None
    if eff_ablation != "rgb_blend" and eff_revoke_tol is not None and eff_revoke_tol > 0.0:
        revocation_info = _apply_optional_cut_revocation(trainer, tolerance=eff_revoke_tol)

    clean_state = export_clean_state_dict(trainer.model)
    if eff_ablation != "rgb_blend":
        blob, codec_info = encode(clean_state, power=eff_power)
        roundtrip = _verify_ctxlean_roundtrip(
            trainer, clean_state, blob, power=eff_power, ablation=eff_ablation
        )
        (out_dir / "model.ctxlean").write_bytes(blob)
        ctx_bytes = len(blob)
        n_final = int(clean_state["_cut_enabled"].numel())
        c_final = int(clean_state["_cut_enabled"].sum())
    else:
        codec_info, roundtrip, ctx_bytes = None, None, 0
        n_final = int(trainer.model.N_sources)
        c_final = 0
    surface_mse, surface_psnr = _evaluate_surface_32k(trainer)

    torch.save(clean_state, out_dir / "model.pt")
    if eigen_cache_dir is None and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    summary = {
        "method": "cuttex",
        "ablation": eff_ablation,
        "task": "uv_texture_fitting",
        "mesh_path": Path(mesh_path).name,
        "seed": int(cfg.seed),
        "power": eff_power,
        "warmup_iters": eff_warmup,
        "total_iters": iters,
        "N": n_final,
        "C": c_final,
        "ctxlean_bytes": ctx_bytes,
        "surface_32k_mse": surface_mse,
        "surface_32k_psnr": surface_psnr,
        "ctxlean_roundtrip": roundtrip,
        "cut_initialization": init_stats,
        "adc_events": len(adc_events),
        "cut_revocation": revocation_info,
        "train_seconds": elapsed,
        "codec": codec_info,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if return_trainer:
        return summary, trainer
    return summary


def compare_uv_fitting(
    mesh_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    n_sources: int | None = None,
    max_kernels: int | None = None,
    total_iters: int | None = None,
    warmup_iters: int | None = None,
    power: int | None = None,
    seed: int = 0,
    ablation: str | None = None,
    revoke_cuts_tol: float | None = None,
    atlas_res: int = 512,
    view_res: int = 384,
    show: bool = False,
    keep_eigen_cache: bool = False,
    hktex_root: str | Path | None = None,
    log_interval: int = 250,
    cli_overrides: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Fit both HKTex and CutTex on the given textured mesh and save side-by-side results."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_cache = out_dir / "_eigen_cache"

    print(f"=== [1/3] Fitting baseline HKTex on {Path(mesh_path).name} ===", flush=True)
    hk_summary, hk_trainer = fit_hktex_uv_texture(
        mesh_path=mesh_path,
        output_dir=out_dir / "hktex",
        config_path=config_path,
        n_sources=n_sources,
        max_kernels=max_kernels,
        total_iters=total_iters,
        power=power,
        seed=seed,
        hktex_root=hktex_root,
        eigen_cache_dir=shared_cache,
        log_interval=log_interval,
        return_trainer=True,
        cli_overrides=cli_overrides,
    )

    tm = hk_trainer.datamodule.mesh
    tex_img = getattr(hk_trainer.datamodule.train_dataset, "tex_img", None) or tm.visual.material.image
    atlas_q = build_uv_atlas_queries(tm, tex_img, atlas_res=atlas_res, device=hk_trainer.device)
    view_qs = build_3d_turntable_queries(hk_trainer.mesh, img_res=view_res)

    atlas_hk = scatter_uv_atlas(atlas_q, evaluate_surface_rgb(hk_trainer, atlas_q["face_ids"], atlas_q["barys"]))
    views_gt = [
        compose_3d_view(vq, sample_gt_uv_rgb(tm, tex_img, vq["face_ids"], vq["barys"])) for vq in view_qs
    ]
    views_hk = [
        compose_3d_view(vq, evaluate_surface_rgb(hk_trainer, vq["face_ids"], vq["barys"])) for vq in view_qs
    ]

    del hk_trainer
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== [2/3] Fitting CutTex (Ours) on {Path(mesh_path).name} ===", flush=True)
    ct_summary, ct_trainer = fit_uv_texture(
        mesh_path=mesh_path,
        output_dir=out_dir / "cuttex",
        config_path=config_path,
        n_sources=n_sources,
        max_kernels=max_kernels,
        total_iters=total_iters,
        warmup_iters=warmup_iters,
        power=power,
        seed=seed,
        ablation=ablation,
        revoke_cuts_tol=revoke_cuts_tol,
        hktex_root=hktex_root,
        eigen_cache_dir=shared_cache,
        log_interval=log_interval,
        return_trainer=True,
        cli_overrides=cli_overrides,
    )

    print("\n=== [3/3] Rendering side-by-side comparison figures ===", flush=True)
    atlas_ct = scatter_uv_atlas(atlas_q, evaluate_surface_rgb(ct_trainer, atlas_q["face_ids"], atlas_q["barys"]))
    views_ct = [
        compose_3d_view(vq, evaluate_surface_rgb(ct_trainer, vq["face_ids"], vq["barys"])) for vq in view_qs
    ]

    del ct_trainer
    gc.collect()
    torch.cuda.empty_cache()
    if (not keep_eigen_cache) and shared_cache.exists():
        shutil.rmtree(shared_cache, ignore_errors=True)

    figures = save_uv_comparison_figure(
        out_dir=out_dir,
        mesh_name=Path(mesh_path).stem,
        views_gt=views_gt,
        views_hk=views_hk,
        views_ct=views_ct,
        atlas_gt=atlas_q["gt_atlas"],
        atlas_hk=atlas_hk,
        atlas_ct=atlas_ct,
        valid_mask=atlas_q["valid_mask"],
        hk_summary=hk_summary,
        ct_summary=ct_summary,
        show=show,
    )

    report = {
        "task": "uv_texture_fitting_comparison",
        "mesh_path": Path(mesh_path).name,
        "hktex": hk_summary,
        "cuttex": ct_summary,
        "figures": figures,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _render_multiview_eval(trainer, n_eval_views: int) -> tuple[np.ndarray, np.ndarray]:
    """Render held-out evaluation views for ground truth and fitted model."""
    import mitsuba as mi
    from hktex.rendering.heat_kernels_renderer_knn import HeatKernelsRendererKNN
    from hktex.rendering.uv_texture_renderer import UVTextureRenderer
    from hktex.utils import load_mesh
    from hktex.utils.image import mibitmaps2torch

    trainer.renderer.cfg.camera_config.tile_size = 64
    trainer.renderer.cfg.camera_config.tile_size_heatkernels = 32
    trainer.cfg.renderer.camera_config.tile_size = 64
    trainer.cfg.renderer.camera_config.tile_size_heatkernels = 32
    trainer.gt_renderer.cfg.camera_config.tile_size = 64
    trainer.gt_renderer.cfg.camera_config.tile_size_heatkernels = 32
    torch.cuda.empty_cache()

    try:
        gt_bmps = trainer.render_gt(n_eval_views)
        pred_bmps = trainer.render_result(n_eval_views)
        if not isinstance(gt_bmps, (list, tuple)):
            gt_bmps = [gt_bmps]
        if not isinstance(pred_bmps, (list, tuple)):
            pred_bmps = [pred_bmps]
        gt_t = mibitmaps2torch(gt_bmps).float()[..., :3].cpu().numpy()
        pred_t = mibitmaps2torch(pred_bmps).float()[..., :3].cpu().numpy()
        return gt_t, pred_t
    except Exception:
        uv_renderer = UVTextureRenderer(trainer.cfg.renderer)
        raw_mesh = load_mesh(
            trainer.datamodule.cfg.mesh_path, show=False, merge_tex=False, bake_vert_colors=False
        )
        gt_mi_mesh = uv_renderer.mesh_to_mitsuba(raw_mesh)

        hk_renderer = HeatKernelsRendererKNN(trainer.cfg.renderer)
        hk_renderer.mega_kernel(False, no_loops=True, no_opt_calls=True)
        pred_mi_mesh = hk_renderer.mesh_to_mitsuba(
            trainer.datamodule.mesh, trainer.mesh, trainer.model.model, trainer.model.eigalbo_interp
        )
        trainer.prepare_knn()
        az0 = trainer.cfg.renderer.camera_config.azimuth_deg
        el0 = trainer.cfg.renderer.camera_config.elevation_deg
        gt_list, pred_list = [], []
        for i in range(n_eval_views):
            az = az0 + (i / max(n_eval_views, 1)) * 360.0
            uv_renderer.change_camera_param(azimuth_deg=az, elevation_deg=el0)
            hk_renderer.change_camera_param(azimuth_deg=az, elevation_deg=el0)
            gt_bmp = mi.Bitmap(uv_renderer.render(gt_mi_mesh, denoise=False)).convert(
                pixel_format=mi.Bitmap.PixelFormat.RGB,
                component_format=mi.Struct.Type.UInt8,
                srgb_gamma=True,
            )
            pred_bmp = mi.Bitmap(hk_renderer.render(pred_mi_mesh, denoise=False)).convert(
                pixel_format=mi.Bitmap.PixelFormat.RGB,
                component_format=mi.Struct.Type.UInt8,
                srgb_gamma=True,
            )
            gt_list.append(gt_bmp)
            pred_list.append(pred_bmp)
        trainer.reset_knn()
        gt_t = mibitmaps2torch(gt_list).float()[..., :3].cpu().numpy()
        pred_t = mibitmaps2torch(pred_list).float()[..., :3].cpu().numpy()
        return gt_t, pred_t


def _run_multiview_single(
    method: str,
    mesh_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    n_sources: int | None = None,
    max_kernels: int | None = None,
    epochs: int | None = None,
    warmup_steps: int | None = None,
    n_train_views: int | None = None,
    n_eval_views: int = 4,
    img_resolution: int = 256,
    power: int | None = None,
    seed: int = 0,
    ablation: str | None = None,
    eigen_cache_dir: str | Path | None = None,
    hktex_root: str | Path | None = None,
    return_views: bool = False,
    cli_overrides: list[str] | tuple[str, ...] | None = None,
):
    import faiss  # noqa: F401
    import mitsuba as mi
    import torch.nn.functional as F

    mi.set_variant("cuda_ad_rgb")

    hktex_dir = ensure_hktex_on_path(hktex_root)
    import hktex
    from hktex.utils.config import load_config
    from hktex.utils.misc import seed_everything
    from torchmetrics.functional.image import structural_similarity_index_measure

    install_deterministic_albo()
    install_mesh_barycentrics()
    install_float64_tracer()
    install_cuttex_knn_dispatch()

    repo_root = Path(__file__).resolve().parents[2]
    cfg_file = (
        Path(config_path)
        if config_path is not None
        else repo_root / "configs" / "multiview_cuttex.yaml"
    )
    render_cfg_file = hktex_dir / "configs" / "render.yaml"
    mesh_abs = Path(mesh_path).resolve()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(eigen_cache_dir) if eigen_cache_dir is not None else out_dir / "_eigen_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    eigen_anchor = cache_dir / mesh_abs.name

    overrides = [
        f"data.img_width={img_resolution}",
        f"data.img_height={img_resolution}",
        f"renderer.camera_config.img_width={img_resolution}",
        f"renderer.camera_config.img_height={img_resolution}",
        f"exp_root_dir={out_dir / 'scratch'}",
        f"seed={seed}",
        "use_timestamp=False",
        "optim.save_model=False",
        "optim.save_logs=False",
    ]
    if cli_overrides:
        overrides.extend(cli_overrides)
    overrides.extend(
        [
            f"data.mesh_path={mesh_abs}",
            f"trainer.network.eigen_albo.mesh_path={eigen_anchor}",
        ]
    )
    if n_train_views is not None:
        overrides.append(f"data.batch_size={n_train_views}")
    if n_sources is not None:
        overrides.append(f"trainer.network.model.n_sources={n_sources}")
    if epochs is not None:
        overrides.append(f"optim.iters={epochs}")
    cfg = load_config(str(cfg_file), str(render_cfg_file), cli_args=overrides, n_gpus=1)
    eff_power = (
        int(power)
        if power is not None
        else int(cfg.trainer.network.model.get("power_diffused_diracs", 1))
    )
    cfg.trainer.network.model.power_diffused_diracs = eff_power
    eff_ablation, _, cfg_warmup_steps, _ = _resolve_cuttex_options(
        cfg,
        ablation=ablation,
        warmup_iters=None,
        warmup_steps=warmup_steps,
        revoke_cuts_tol=None,
    )
    n_src_mv = int(cfg.trainer.network.model.n_sources)
    for dc_cfg in cfg.trainer.density_controllers:
        for interval_key in (
            "prune_interval",
            "accumulation_interval",
            "densify_interval",
            "error_accumulation_interval",
        ):
            if interval_key in dc_cfg.args and int(dc_cfg.args[interval_key]) < 1:
                dc_cfg.args[interval_key] = 1
        if "max_kernels" in dc_cfg.args:
            target_max = int(max_kernels) if max_kernels is not None else int(dc_cfg.args.max_kernels)
            dc_cfg.args.max_kernels = max(target_max, n_src_mv)

    initial_n_sources = int(cfg.trainer.network.model.n_sources)
    configured_max_kernels = max(
        (
            int(dc_cfg.args.max_kernels)
            for dc_cfg in cfg.trainer.density_controllers
            if "max_kernels" in dc_cfg.args
        ),
        default=initial_n_sources,
    )
    configured_train_views = int(cfg.data.batch_size)
    eff_img_res = int(cfg.data.img_width)

    seed_everything(int(cfg.seed))
    t_start = time.perf_counter()
    datamodule = hktex.find(cfg.data_type)(cfg.data)
    datamodule.prepare_data()
    datamodule.setup("fit")
    trainer = hktex.find(cfg.trainer_type)(cfg.trainer, datamodule, renderer_cfg=cfg.renderer)

    model = trainer.model.model
    repair_kernel_barycentrics(model, trainer.mesh)
    state_box = {"step": 0, "attached": False, "cut_opt": None, "cut_init": {}, "adc_events": []}
    orig_post = trainer._post_optimizer_step

    if method == "hktex":
        model._cuttex_mode = None

        def on_post_hk():
            orig_post()
            repair_kernel_barycentrics(model, trainer.mesh)
            state_box["step"] += 1

        trainer._post_optimizer_step = on_post_hk
        tex_proxy = None
    elif method == "cuttex":
        model._cuttex_ablation = eff_ablation
        model._cuttex_mode = "warmup_rgb"
        with torch.no_grad():
            model._kernel_colours.copy_((model._mean_colour + model.kernel_colours).clamp(0.0, 1.0))
            model._mean_colour.zero_()
            model._mean_colour.requires_grad_(False)
        model.cfg.allow_negative_colours = False
        for opt in trainer.optimizers:
            for group in opt.param_groups:
                if group.get("name") == "model._mean_colour":
                    group["lr"] = 0.0
                    group["initial_lr"] = 0.0

        tex_proxy = SimpleNamespace(
            model=model,
            mesh=trainer.mesh,
            eigalbo_interp=trainer.model.eigalbo_interp,
            tracer=trainer.model.tracer,
            datamodule=trainer.datamodule,
            optimizers=trainer.optimizers,
            schedulers=trainer.schedulers,
            density_controllers=trainer.density_controllers,
            prepare_knn=trainer.prepare_knn,
            reset_knn=trainer.reset_knn,
        )

        # Adapt warmup_steps gracefully if user runs a short quick-check epoch count
        steps_per_epoch = max(
            1,
            int(
                round(
                    cfg.data.batch_size
                    * eff_img_res
                    * eff_img_res
                    * cfg.trainer.ray_sample_rate
                    / cfg.trainer.batch_size
                )
            ),
        )
        est_total_steps = int(cfg.optim.iters) * steps_per_epoch
        eff_warmup_steps = (
            cfg_warmup_steps if cfg_warmup_steps < est_total_steps else max(8, est_total_steps // 4)
        )

        def on_post_ct():
            orig_post()
            with torch.no_grad():
                model._kernel_colours.clamp_(0.0, 1.0)
                model._mean_colour.zero_()
                if state_box["attached"] and eff_ablation != "rgb_blend":
                    sync_angles_after_step(model)
                    model._cut_log_sharpnesses.clamp_(0.0, MAX_LOG_SHARPNESS)
            repair_kernel_barycentrics(model, trainer.mesh)
            state_box["step"] += 1

            if (
                state_box["attached"]
                and eff_ablation != "rgb_blend"
                and (state_box["step"] - eff_warmup_steps) % SCALE_REFRESH_INTERVAL == 0
            ):
                refresh_cut_scales(model, state_box["cut_opt"])

            if (not state_box["attached"]) and state_box["step"] == eff_warmup_steps:
                trainer.reset_knn()
                if eff_ablation == "rgb_blend":
                    model._cuttex_mode = "rgb_blend"
                    init_stats = {"enabled": 0, "stage": "rgb_blend"}
                    cut_opt = None
                else:
                    probes = build_multiview_surface_probes(
                        trainer, n_cam_batches=1, max_points=65536, probe_spp=2
                    )
                    lr_height = 0.0 if eff_ablation == "cut_lines" else 0.002
                    cut_opt = attach_cut_parameters(tex_proxy, lr_height=lr_height)
                    if eff_ablation == "cut_lines":
                        model._height_logits.requires_grad_(False)
                    tex_proxy.schedulers[-1].step_size = 15
                    init_stats = fit_initial_cuts_from_probes(tex_proxy, probes)
                    sync_initial_angles(model)
                    install_hybrid_density_controller(tex_proxy, probes, events_log=state_box["adc_events"])
                    model._cuttex_mode = "cuttex"
                trainer.reset_knn()
                state_box["attached"] = True
                state_box["cut_opt"] = cut_opt
                state_box["cut_init"] = init_stats
                print(
                    f"[MultiView] Attached CutTex ({eff_ablation}) at step={state_box['step']} N={model.N_sources} init={init_stats}",
                    flush=True,
                )

        trainer._post_optimizer_step = on_post_ct
    else:
        raise ValueError(f"Unknown method: {method}")

    trainer.optimise(n_iter=int(cfg.optim.iters), debug_log_dir=None)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start

    gt_np, pred_np = _render_multiview_eval(trainer, n_eval_views)
    gt_t = torch.from_numpy(gt_np)
    pred_t = torch.from_numpy(pred_np)
    mse = float(F.mse_loss(pred_t, gt_t, reduction="mean"))
    psnr = _psnr_from_mse(mse)
    ssim_val = float(
        structural_similarity_index_measure(
            pred_t.permute(0, 3, 1, 2), gt_t.permute(0, 3, 1, 2), data_range=1.0
        )
    )

    clean_state = export_clean_state_dict(model)
    if method == "cuttex" and state_box["attached"] and eff_ablation != "rgb_blend":
        blob, codec_info = encode(clean_state, power=eff_power)
        roundtrip = _verify_ctxlean_roundtrip(
            tex_proxy, clean_state, blob, power=eff_power, ablation=eff_ablation
        )
        (out_dir / "model.ctxlean").write_bytes(blob)
        ctx_bytes = len(blob)
    else:
        codec_info, roundtrip, ctx_bytes = None, None, 0

    torch.save(clean_state, out_dir / "model.pt")
    shutil.rmtree(out_dir / "scratch", ignore_errors=True)
    if eigen_cache_dir is None and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    summary = {
        "method": method,
        "ablation": eff_ablation if method == "cuttex" else None,
        "task": "multiview_image_fitting",
        "mesh_path": Path(mesh_path).name,
        "seed": int(cfg.seed),
        "power": eff_power,
        "epochs": int(cfg.optim.iters),
        "total_ray_steps": state_box["step"],
        "train_views": configured_train_views,
        "initial_n_sources": initial_n_sources,
        "max_kernels": configured_max_kernels,
        "image_resolution": eff_img_res,
        "N": int(model.N_sources),
        "C": int(clean_state["_cut_enabled"].sum()) if "_cut_enabled" in clean_state else 0,
        "ctxlean_bytes": ctx_bytes,
        "test_psnr": psnr,
        "test_ssim": ssim_val,
        "ctxlean_roundtrip": roundtrip,
        "cut_initialization": state_box["cut_init"],
        "adc_events": len(state_box["adc_events"]),
        "train_seconds": elapsed,
        "codec": codec_info,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    if return_views:
        return summary, gt_np, pred_np
    return summary


def fit_hktex_multiview(mesh_path: str | Path, output_dir: str | Path, **kwargs) -> dict:
    """Fit baseline HKTex directly from rendered multi-view images."""
    return _run_multiview_single("hktex", mesh_path=mesh_path, output_dir=output_dir, **kwargs)


def fit_multiview_images(mesh_path: str | Path, output_dir: str | Path, **kwargs) -> dict:
    """Fit CutTex directly from rendered multi-view images without UV texture supervision."""
    return _run_multiview_single("cuttex", mesh_path=mesh_path, output_dir=output_dir, **kwargs)


def compare_multiview_fitting(
    mesh_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    n_sources: int | None = None,
    max_kernels: int | None = None,
    epochs: int | None = None,
    warmup_steps: int | None = None,
    n_train_views: int | None = None,
    n_eval_views: int = 4,
    img_resolution: int = 256,
    power: int | None = None,
    seed: int = 0,
    ablation: str | None = None,
    show: bool = False,
    keep_eigen_cache: bool = False,
    hktex_root: str | Path | None = None,
    cli_overrides: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Fit both HKTex and CutTex from multi-view images and save side-by-side results."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_cache = out_dir / "_eigen_cache"

    print(f"=== [1/3] Multi-View Fitting baseline HKTex on {Path(mesh_path).name} ===", flush=True)
    hk_summary, gt_views, hk_views = _run_multiview_single(
        "hktex",
        mesh_path=mesh_path,
        output_dir=out_dir / "hktex",
        config_path=config_path,
        n_sources=n_sources,
        max_kernels=max_kernels,
        epochs=epochs,
        warmup_steps=warmup_steps,
        n_train_views=n_train_views,
        n_eval_views=n_eval_views,
        img_resolution=img_resolution,
        power=power,
        seed=seed,
        eigen_cache_dir=shared_cache,
        hktex_root=hktex_root,
        return_views=True,
        cli_overrides=cli_overrides,
    )

    print(f"\n=== [2/3] Multi-View Fitting CutTex (Ours) on {Path(mesh_path).name} ===", flush=True)
    ct_summary, _, ct_views = _run_multiview_single(
        "cuttex",
        mesh_path=mesh_path,
        output_dir=out_dir / "cuttex",
        config_path=config_path,
        n_sources=n_sources,
        max_kernels=max_kernels,
        epochs=epochs,
        warmup_steps=warmup_steps,
        n_train_views=n_train_views,
        n_eval_views=n_eval_views,
        img_resolution=img_resolution,
        power=power,
        seed=seed,
        ablation=ablation,
        eigen_cache_dir=shared_cache,
        hktex_root=hktex_root,
        return_views=True,
        cli_overrides=cli_overrides,
    )

    if (not keep_eigen_cache) and shared_cache.exists():
        shutil.rmtree(shared_cache, ignore_errors=True)

    print("\n=== [3/3] Rendering side-by-side multi-view comparison figure ===", flush=True)
    figures = save_multiview_comparison_figure(
        out_dir=out_dir,
        mesh_name=Path(mesh_path).stem,
        gt_views=gt_views,
        hk_views=hk_views,
        ct_views=ct_views,
        hk_summary=hk_summary,
        ct_summary=ct_summary,
        show=show,
    )

    report = {
        "task": "multiview_fitting_comparison",
        "mesh_path": Path(mesh_path).name,
        "hktex": hk_summary,
        "cuttex": ct_summary,
        "figures": figures,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
