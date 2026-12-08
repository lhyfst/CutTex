"""Bounded-RGB warm-up, Sobel/NMS surface edge probes (UV & multi-view), and TLS cut fitting."""
from __future__ import annotations

import numpy as np
import torch


def extract_sobel_nms_ridges(image_rgb: np.ndarray, threshold: float = 0.08):
    """Extract sub-pixel non-maximum-suppressed Sobel gradient ridges from an [H, W, 3] float image."""
    from scipy.ndimage import map_coordinates, sobel

    im = np.asarray(image_rgb, dtype=np.float32)
    gx = np.stack([sobel(im[..., c], axis=1, mode="nearest") / 8.0 for c in range(3)], axis=-1)
    gy = np.stack([sobel(im[..., c], axis=0, mode="nearest") / 8.0 for c in range(3)], axis=-1)
    channel = (gx * gx + gy * gy).argmax(axis=-1)[..., None]
    grad_x = np.take_along_axis(gx, channel, axis=-1)[..., 0]
    grad_y = np.take_along_axis(gy, channel, axis=-1)[..., 0]
    magnitude = np.hypot(grad_x, grad_y)
    yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
    nx = grad_x / np.maximum(magnitude, 1e-8)
    ny = grad_y / np.maximum(magnitude, 1e-8)
    before = map_coordinates(magnitude, [yy - ny, xx - nx], order=1, mode="nearest")
    after = map_coordinates(magnitude, [yy + ny, xx + nx], order=1, mode="nearest")
    mask = (magnitude > threshold) & (magnitude >= before) & (magnitude >= after)
    rows, cols = np.where(mask)
    return np.column_stack([cols, rows]), magnitude[mask], gx, gy


def map_uv_gradient_to_surface(
    uv_triangles: np.ndarray, world_triangles: np.ndarray, uv_gradients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map 2D UV gradients onto 3D triangle tangent planes via rank-safe SVD pseudoinverse."""
    duv = np.stack(
        [uv_triangles[:, 1] - uv_triangles[:, 0], uv_triangles[:, 2] - uv_triangles[:, 0]], axis=2
    )
    dxyz = np.stack(
        [world_triangles[:, 1] - world_triangles[:, 0], world_triangles[:, 2] - world_triangles[:, 0]],
        axis=2,
    )
    u_uv, s_uv, vt_uv = np.linalg.svd(duv)
    valid_uv = s_uv[:, 1] > 1e-8 * np.maximum(s_uv[:, 0], 1e-30)
    inv_s_uv = np.where(valid_uv[:, None], 1.0 / np.maximum(s_uv, 1e-30), 0.0)
    duv_inv = np.einsum("pij,pj,pjk->pik", vt_uv.transpose(0, 2, 1), inv_s_uv, u_uv.transpose(0, 2, 1))
    world_jacobian = dxyz @ duv_inv

    u_w, s_w, vt_w = np.linalg.svd(world_jacobian, full_matrices=False)
    valid_metric = valid_uv & (s_w[:, 1] > 1e-8 * np.maximum(s_w[:, 0], 1e-30))
    inv_s_w2 = np.where(valid_metric[:, None], 1.0 / np.maximum(s_w * s_w, 1e-30), 0.0)
    mapped = np.einsum(
        "pij,pjk,pk,plk,pl->pi", world_jacobian, vt_w.transpose(0, 2, 1), inv_s_w2, vt_w, uv_gradients
    )
    lengths = np.linalg.norm(mapped, axis=1, keepdims=True)
    valid = valid_metric & (lengths[:, 0] > 1e-12) & np.isfinite(mapped).all(axis=1)
    normals = np.where(valid[:, None], mapped / np.maximum(lengths, 1e-30), 0.0)
    normals[~valid, 0] = 1.0
    return normals, valid


@torch.no_grad()
def build_uv_surface_probes(trainer, sampler, n_probes: int = 65536, seed: int = 103) -> dict:
    """Sample surface probes from the training pool and associate UV texture edges."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    count = min(n_probes, sampler.pool_size)
    idx = rng.choice(sampler.pool_size, count, replace=False)
    pool = {k: v[idx] for k, v in sampler.pool.items()}
    device = trainer.model.kernel_locations.device
    fid = pool["face_id"].to(device).long()
    bary = pool["bary"].to(device).float()
    xyz = trainer.mesh.barycentric_to_cartesian(bary, trainer.mesh.get_face_vertices(fid))

    dm = trainer.datamodule
    fid_np = fid.cpu().numpy()
    bary_np = bary.cpu().numpy()
    orig_faces = np.asarray(dm.mesh.original_faces)[fid_np]
    uv_tri = np.asarray(dm.mesh.original_uv)[orig_faces]
    uv = (uv_tri * bary_np[..., None]).sum(axis=1)

    tex_source = getattr(dm.train_dataset, "tex_img", None)
    if tex_source is None:
        material = dm.mesh.visual.material
        tex_source = getattr(material, "image", None) or getattr(material, "baseColorTexture", None)
    im = np.asarray(tex_source.convert("RGB"), dtype=np.float32) / 255.0
    height, width = im.shape[:2]
    ridges, strength, gx, gy = extract_sobel_nms_ridges(im)

    verts = np.asarray(dm.mesh.vertices)
    faces = np.asarray(dm.mesh.faces)[fid_np]
    world_tri = verts[faces]

    if len(ridges) == 0:
        zeros = np.zeros_like(xyz.cpu().numpy())
        zeros[:, 0] = 1.0
        return {
            "fid": fid,
            "bary": bary,
            "xyz": xyz,
            "y": pool["colour"].to(device).float(),
            "edge": xyz.clone(),
            "normal": torch.as_tensor(zeros, device=device, dtype=torch.float32),
            "valid": torch.zeros(count, device=device, dtype=torch.bool),
            "strength": torch.zeros(count, device=device, dtype=torch.float32),
            "uv": uv,
        }

    uv_wrapped = np.mod(uv, 1.0)
    pixels = np.column_stack([uv_wrapped[:, 0] * width - 0.5, (1.0 - uv_wrapped[:, 1]) * height - 0.5])
    dist, nearest = cKDTree(ridges).query(pixels)
    ridge_uv_base = np.column_stack(
        [(ridges[nearest, 0] + 0.5) / width, 1.0 - (ridges[nearest, 1] + 0.5) / height]
    )
    wrap_shift = np.floor(uv)
    ridge_uv = ridge_uv_base + wrap_shift

    edge_a = uv_tri[:, 1] - uv_tri[:, 0]
    edge_b = uv_tri[:, 2] - uv_tri[:, 0]
    rel = ridge_uv - uv_tri[:, 0]
    det = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    denom = np.where(np.abs(det) > 1e-12, det, 1.0)
    b1 = (rel[:, 0] * edge_b[:, 1] - rel[:, 1] * edge_b[:, 0]) / denom
    b2 = (edge_a[:, 0] * rel[:, 1] - edge_a[:, 1] * rel[:, 0]) / denom
    ridge_bary = np.column_stack([1.0 - b1 - b2, b1, b2])
    in_face = (dist < 2.0) & (np.abs(det) > 1e-12) & (ridge_bary >= -1e-6).all(axis=1)
    edge_xyz = (world_tri * ridge_bary[..., None]).sum(axis=1)

    px = ridges[nearest].astype(int)
    cx = gx[px[:, 1], px[:, 0]]
    cy = gy[px[:, 1], px[:, 0]]
    dom = (cx * cx + cy * cy).argmax(axis=1)
    uv_grad = np.column_stack([cx[np.arange(len(dom)), dom] * width, -cy[np.arange(len(dom)), dom] * height])
    normals, valid_grad = map_uv_gradient_to_surface(uv_tri, world_tri, uv_grad)
    valid = in_face & valid_grad

    return {
        "fid": fid,
        "bary": bary,
        "xyz": xyz,
        "y": pool["colour"].to(device).float(),
        "edge": torch.as_tensor(edge_xyz, device=device, dtype=torch.float32),
        "normal": torch.as_tensor(normals, device=device, dtype=torch.float32),
        "valid": torch.as_tensor(valid, device=device, dtype=torch.bool),
        "strength": torch.as_tensor(strength[nearest], device=device, dtype=torch.float32),
        "uv": uv,
    }


@torch.no_grad()
def build_multiview_surface_probes(
    ray_trainer, n_cam_batches: int = 1, max_points: int = 65536, probe_spp: int = 2, seed: int = 103
) -> dict:
    """Build 3D surface probes and edge normals solely from rendered multi-view training rays."""
    import drjit as dr
    import hktex.rendering as rendering
    import mitsuba as mi
    from scipy.ndimage import map_coordinates, sobel
    from scipy.spatial import cKDTree

    dm = ray_trainer.datamodule
    cam_iter = iter(dm.train_dataloader())
    mesh = ray_trainer.mesh
    gt_scene = ray_trainer.gt_scene
    integrator = ray_trainer.integrator
    spp = max(1, int(probe_spp))
    img_h = int(dm.cfg.img_height)
    img_w = int(dm.cfg.img_width)
    device = mesh.verts.device

    all_fid, all_bary, all_xyz, all_y = [], [], [], []
    all_edge, all_norm, all_valid, all_strength = [], [], [], []
    fallback_fid, fallback_bary, fallback_xyz, fallback_y = [], [], [], []
    ray_seed = 9001

    fnorms_np = mesh.fnorms.cpu().numpy().astype(np.float64)

    with dr.suspend_grad():
        for _ in range(n_cam_batches):
            data = next(cam_iter)
            batch_views = int(data["batch_size"])
            sensors = []
            for idx in range(batch_views):
                cam = {k: v[idx].item() for k, v in data["cameras"].items()}
                sensor = ray_trainer.renderer.get_camera_params(**cam, **data["extra_overrides"])
                sensors.append(mi.load_dict(sensor))

            origins, dirs, wavelengths, pos, sensor_idx, hit_fids, hit_pts, seed_off = (
                rendering.sample_intersecting_rays_multiple_sensors(
                    integrator, gt_scene, sensors, seed=ray_seed
                )
            )
            ray_seed += int(seed_off) + 1
            if origins.shape[0] == 0:
                continue

            n_rays = origins.shape[0]
            cols = []
            for i0 in range(0, n_rays, 65536):
                i1 = min(n_rays, i0 + 65536)
                idx_c = torch.arange(i0, i1, device="cpu")
                ray_c, _, _ = ray_trainer._make_rays(
                    origins, dirs, idx_c, spp, wavelengths, pos, sensor_idx
                )
                ray_seed += 1
                rad = rendering.render_ray(gt_scene, integrator=integrator, ray=ray_c, spp=spp, seed=ray_seed)
                rad_int = dr.clip(rendering.integrate_ray_samples(rad, spp), 0.0, 1.0)
                cols.append(rad_int.torch().permute(1, 0).float().cpu())
            y_np = torch.cat(cols, dim=0).numpy().astype(np.float64)

            pos_np = pos.cpu().numpy().astype(np.int64)
            sidx_np = sensor_idx.cpu().numpy().astype(np.int64)
            pts_np = hit_pts.cpu().numpy().astype(np.float64)
            fids_np = hit_fids.cpu().numpy().astype(np.int64)

            for s_id in range(batch_views):
                view_mask = sidx_np == s_id
                if not view_mask.any():
                    continue
                xs = np.clip(pos_np[view_mask, 0], 0, img_w - 1)
                ys = np.clip(pos_np[view_mask, 1], 0, img_h - 1)

                img = np.zeros((img_h, img_w, 3), dtype=np.float32)
                img[ys, xs] = y_np[view_mask].astype(np.float32)
                hit_grid = np.zeros((img_h, img_w), dtype=bool)
                hit_grid[ys, xs] = True
                pt_grid = np.zeros((img_h, img_w, 3), dtype=np.float64)
                pt_grid[ys, xs] = pts_np[view_mask]

                gx = np.stack([sobel(img[..., c], axis=1, mode="nearest") / 8.0 for c in range(3)], -1)
                gy = np.stack([sobel(img[..., c], axis=0, mode="nearest") / 8.0 for c in range(3)], -1)
                ch = (gx * gx + gy * gy).argmax(-1)[..., None]
                gx_m = np.take_along_axis(gx, ch, -1)[..., 0]
                gy_m = np.take_along_axis(gy, ch, -1)[..., 0]
                mag = np.hypot(gx_m, gy_m)
                yy, xx = np.mgrid[:img_h, :img_w]
                nx = gx_m / np.maximum(mag, 1e-8)
                ny = gy_m / np.maximum(mag, 1e-8)
                before = map_coordinates(mag, [yy - ny, xx - nx], order=1, mode="nearest")
                after = map_coordinates(mag, [yy + ny, xx + nx], order=1, mode="nearest")
                rmask = hit_grid & (mag > 0.08) & (mag >= before) & (mag >= after)
                r_row, r_col = np.where(rmask)
                if len(r_row) == 0:
                    fids_s = fids_np[view_mask]
                    fid_fb = torch.as_tensor(fids_s, device=device, dtype=torch.long)
                    xyz_fb = torch.as_tensor(pts_np[view_mask], device=device, dtype=torch.float32)
                    bary_fb = mesh.cartesian_to_barycentric(xyz_fb, mesh.get_face_vertices(fid_fb)).clamp(min=0.0)
                    bary_fb = bary_fb / bary_fb.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    fallback_fid.append(fid_fb)
                    fallback_bary.append(bary_fb)
                    fallback_xyz.append(xyz_fb)
                    fallback_y.append(torch.as_tensor(y_np[view_mask], device=device, dtype=torch.float32))
                    continue

                ridge_xy = np.column_stack([r_col, r_row]).astype(np.float64)
                ridge_str = mag[r_row, r_col].astype(np.float32)
                dist, ii = cKDTree(ridge_xy).query(np.column_stack([xs, ys]).astype(np.float64))
                rx, ry = r_col[ii], r_row[ii]

                x0, x1 = np.clip(xs - 1, 0, img_w - 1), np.clip(xs + 1, 0, img_w - 1)
                y0, y1 = np.clip(ys - 1, 0, img_h - 1), np.clip(ys + 1, 0, img_h - 1)
                ok_dx = hit_grid[ys, x1] & hit_grid[ys, x0] & (x1 > x0)
                ok_dy = hit_grid[y1, xs] & hit_grid[y0, xs] & (y1 > y0)
                dp_dx = 0.5 * (pt_grid[ys, x1] - pt_grid[ys, x0])
                dp_dy = 0.5 * (pt_grid[y1, xs] - pt_grid[y0, xs])

                fids_s = fids_np[view_mask]
                n_s = fnorms_np[fids_s]
                n_s = n_s / np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-12)
                dp_dx_t = dp_dx - (dp_dx * n_s).sum(-1, keepdims=True) * n_s
                dp_dy_t = dp_dy - (dp_dy * n_s).sum(-1, keepdims=True) * n_s
                step_scale = np.maximum(np.linalg.norm(dp_dx_t, axis=1), np.linalg.norm(dp_dy_t, axis=1))
                depth_jump = (
                    (np.abs((dp_dx * n_s).sum(-1)) > 2.0 * np.maximum(step_scale, 1e-5))
                    | (np.abs((dp_dy * n_s).sum(-1)) > 2.0 * np.maximum(step_scale, 1e-5))
                )

                jac = np.stack([dp_dx_t, dp_dy_t], axis=-1)
                u_j, s_j, vt_j = np.linalg.svd(jac, full_matrices=False)
                ok_svd = (
                    np.isfinite(s_j).all(axis=1)
                    & (s_j[:, 0] > 1e-8)
                    & (s_j[:, 1] > 1e-5 * np.maximum(s_j[:, 0], 1e-30))
                )
                ok_geom = ok_dx & ok_dy & (~depth_jump) & ok_svd
                inv_s2 = np.where(ok_geom[:, None], 1.0 / np.maximum(s_j * s_j, 1e-30), 0.0)
                grad_2d = np.column_stack([gx_m[ry, rx], gy_m[ry, rx]])
                norm_3d = np.einsum(
                    "pij,pjk,pk,plk,pl->pi", jac, vt_j.transpose(0, 2, 1), inv_s2, vt_j, grad_2d
                )
                nlen = np.linalg.norm(norm_3d, axis=1, keepdims=True)
                ok_norm = ok_geom & (dist < 2.0) & np.isfinite(norm_3d).all(1) & (nlen[:, 0] > 1e-12)
                norm_3d = np.where(ok_norm[:, None], norm_3d / np.maximum(nlen, 1e-12), 0.0)
                edge_pt = np.where(ok_norm[:, None], pt_grid[ry, rx], pts_np[view_mask])

                fid_t = torch.as_tensor(fids_s, device=device, dtype=torch.long)
                xyz_t = torch.as_tensor(pts_np[view_mask], device=device, dtype=torch.float32)
                bary_t = mesh.cartesian_to_barycentric(xyz_t, mesh.get_face_vertices(fid_t)).clamp(min=0.0)
                bary_t = bary_t / bary_t.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                all_fid.append(fid_t)
                all_bary.append(bary_t)
                all_xyz.append(xyz_t)
                all_y.append(torch.as_tensor(y_np[view_mask], device=device, dtype=torch.float32))
                all_edge.append(torch.as_tensor(edge_pt, device=device, dtype=torch.float32))
                all_norm.append(torch.as_tensor(norm_3d, device=device, dtype=torch.float32))
                all_valid.append(torch.as_tensor(ok_norm, device=device, dtype=torch.bool))
                all_strength.append(torch.as_tensor(ridge_str[ii], device=device, dtype=torch.float32))

    if not all_fid:
        if fallback_fid:
            fid_cat = torch.cat(fallback_fid)
            bary_cat = torch.cat(fallback_bary)
            xyz_cat = torch.cat(fallback_xyz)
            y_cat = torch.cat(fallback_y)
        else:
            fid_cat = torch.zeros(1, device=device, dtype=torch.long)
            bary_cat = torch.tensor([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], device=device, dtype=torch.float32)
            xyz_cat = mesh.barycentric_to_cartesian(bary_cat, mesh.get_face_vertices(fid_cat))
            y_cat = torch.zeros((1, 3), device=device, dtype=torch.float32)
        n_fb = len(fid_cat)
        edge_cat = xyz_cat.clone()
        norm_cat = torch.zeros((n_fb, 3), device=device, dtype=torch.float32)
        norm_cat[:, 0] = 1.0
        valid_cat = torch.zeros(n_fb, device=device, dtype=torch.bool)
        strength_cat = torch.zeros(n_fb, device=device, dtype=torch.float32)
    else:
        fid_cat = torch.cat(all_fid)
        bary_cat = torch.cat(all_bary)
        xyz_cat = torch.cat(all_xyz)
        y_cat = torch.cat(all_y)
        edge_cat = torch.cat(all_edge)
        norm_cat = torch.cat(all_norm)
        valid_cat = torch.cat(all_valid)
        strength_cat = torch.cat(all_strength)

    if len(fid_cat) > max_points:
        rng = np.random.default_rng(seed)
        keep = torch.as_tensor(rng.choice(len(fid_cat), max_points, replace=False), device=device, dtype=torch.long)
        fid_cat, bary_cat, xyz_cat, y_cat = fid_cat[keep], bary_cat[keep], xyz_cat[keep], y_cat[keep]
        edge_cat, norm_cat, valid_cat, strength_cat = (
            edge_cat[keep],
            norm_cat[keep],
            valid_cat[keep],
            strength_cat[keep],
        )

    return {
        "fid": fid_cat,
        "bary": bary_cat,
        "xyz": xyz_cat,
        "y": y_cat,
        "edge": edge_cat,
        "normal": norm_cat,
        "valid": valid_cat,
        "strength": strength_cat,
    }


@torch.no_grad()
def fit_initial_cuts_from_probes(trainer, probes: dict) -> dict:
    """Initialize local scales R_s and tangent cut lines via weighted TLS on surface edge probes."""
    model = trainer.model
    mesh = trainer.mesh
    eig = trainer.eigalbo_interp
    device = model.kernel_locations.device
    n_sources = model.N_sources

    model.prepare_kernels(mesh, eig, save_barycentric=False)
    try:
        all_ids, all_raw = [], []
        for start in range(0, len(probes["fid"]), 2048):
            sl = slice(start, start + 2048)
            info = model.prepare_points(
                mesh=mesh, eigalbo_interp=eig, face_ids=probes["fid"][sl], barys=probes["bary"][sl], pts=None
            )
            ids = info["indices"]
            heat, heat_norm = eig.diffuse_heat(
                info["albo_evals"], info["albo_evecs"], ids, weights=info["weights"]
            )
            diffused = (heat_norm if heat_norm is not None else heat) ** model.cfg.power_diffused_diracs
            raw = model.kernel_filter_func(
                diffused, epsilon=model.thresholds[ids], sharpness=model.sharpnesses[ids]
            )
            all_ids.append(ids)
            all_raw.append(raw)
    finally:
        model.reset(eig)

    ids = torch.cat(all_ids, dim=0)
    raw = torch.cat(all_raw, dim=0)
    centers = model.kernel_locations.detach().clone()
    d2 = (probes["xyz"][:, None] - centers[ids]).square().sum(-1)
    mass = torch.zeros(n_sources, device=device).index_add_(0, ids.flatten(), raw.flatten())
    weighted_d2 = torch.zeros_like(mass).index_add_(0, ids.flatten(), (raw * d2).flatten())
    scales = (weighted_d2 / mass.clamp(min=1e-12)).sqrt()
    if bool((mass > 0).any()):
        scales[mass == 0] = scales[mass > 0].median()
    else:
        scales.fill_(0.05)
    scales = scales.clamp(min=0.002)

    verts_np = mesh.verts.detach().cpu().numpy()
    faces_np = mesh.faces.detach().cpu().numpy()
    fid_np = model.kernel_face_ids.long().cpu().numpy()
    fnrm = np.cross(
        verts_np[faces_np[fid_np, 1]] - verts_np[faces_np[fid_np, 0]],
        verts_np[faces_np[fid_np, 2]] - verts_np[faces_np[fid_np, 0]],
    )
    fnrm /= np.maximum(np.linalg.norm(fnrm, axis=1, keepdims=True), 1e-12)
    axis = np.eye(3)[np.abs(fnrm).argmin(axis=1)]
    t1 = np.cross(fnrm, axis)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(fnrm, t1)

    directions = t1.copy()
    offsets = np.ones(n_sources, dtype=np.float64)
    enabled = np.zeros(n_sources, dtype=bool)

    valid_np = probes["valid"].cpu().numpy()
    if valid_np.any():
        edge_np = probes["edge"].cpu().numpy()
        strength_np = probes["strength"].cpu().numpy()
        ids_np = ids.cpu().numpy()
        raw_np = raw.cpu().numpy()
        rows, cols = np.where(valid_np[:, None] & (raw_np > 0.05))
        kids = ids_np[rows, cols]
        order = np.argsort(kids)
        kids, rows, cols = kids[order], rows[order], cols[order]
        bounds = np.searchsorted(kids, np.arange(n_sources + 1))
        centers_np = centers.cpu().numpy()
        scales_np = scales.cpu().numpy()

        for k in range(n_sources):
            rr = rows[bounds[k] : bounds[k + 1]]
            cc = cols[bounds[k] : bounds[k + 1]]
            if len(rr) < 6:
                continue
            rel_3d = edge_np[rr] - centers_np[k]
            pts_2d = np.column_stack([rel_3d @ t1[k], rel_3d @ t2[k]]) / scales_np[k]
            within = np.linalg.norm(pts_2d, axis=1) < 2.0
            pts_2d = pts_2d[within]
            weights = raw_np[rr, cc][within] * strength_np[rr][within]
            if len(pts_2d) < 6:
                continue
            base_w = weights.copy()
            eigvals = np.zeros(2)
            normal_2d = np.array([1.0, 0.0])
            mu_2d = np.zeros(2)
            for _ in range(3):
                w_sum = max(float(weights.sum()), 1e-12)
                mu_2d = (weights[:, None] * pts_2d).sum(axis=0) / w_sum
                centered = pts_2d - mu_2d
                cov = (centered * weights[:, None]).T @ centered / w_sum
                eigvals, eigvecs = np.linalg.eigh(cov)
                normal_2d = eigvecs[:, 0]
                weights = base_w * np.exp(-0.5 * ((centered @ normal_2d) / 0.15) ** 2)
            if eigvals[1] < 1e-5 or eigvals[0] / eigvals[1] > 0.2:
                continue
            offset_val = float(mu_2d @ normal_2d)
            if offset_val < 0.0:
                normal_2d = -normal_2d
                offset_val = -offset_val
            directions[k] = t1[k] * normal_2d[0] + t2[k] * normal_2d[1]
            offsets[k] = offset_val
            enabled[k] = True

    preliminary = int(enabled.sum())
    dir_t = torch.as_tensor(directions, device=device, dtype=torch.float32)
    off_t = torch.as_tensor(offsets, device=device, dtype=torch.float32)
    local_u = (probes["xyz"][:, None] - centers[ids]) / scales[ids, None]
    signed = (local_u * dir_t[ids]).sum(-1) - off_t[ids]
    side_masses, side_means = [], []
    for side_mask in (signed <= 0, signed > 0):
        side_w = raw * side_mask
        m_side = torch.zeros(n_sources, device=device).index_add_(0, ids.flatten(), side_w.flatten())
        c_side = torch.zeros((n_sources, 3), device=device).index_add_(
            0, ids.flatten(), (side_w[..., None] * probes["y"][:, None]).reshape(-1, 3)
        )
        side_masses.append(m_side)
        side_means.append(c_side / m_side.clamp(min=1e-12)[:, None])
    minor_ratio = torch.minimum(side_masses[0], side_masses[1]) / (side_masses[0] + side_masses[1]).clamp(min=1e-12)
    contrast = (side_means[0] - side_means[1]).norm(dim=1)
    enabled &= ((minor_ratio >= 0.02) & (contrast >= 0.15)).cpu().numpy()

    model._cut_scales.copy_(scales)
    model._cut_directions.copy_(torch.as_tensor(directions, device=device, dtype=torch.float32))
    model._cut_offsets.copy_(torch.as_tensor(offsets, device=device, dtype=torch.float32))
    model._cut_enabled.copy_(torch.as_tensor(enabled, device=device, dtype=torch.bool))
    return {
        "associated_edge_probes": int(valid_np.sum()),
        "preliminary_cuts": preliminary,
        "enabled_cuts": int(enabled.sum()),
    }
