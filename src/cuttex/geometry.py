"""Surface tangent frames, stable FP64 barycentric coordinates, and geodesic repair."""
from __future__ import annotations

import torch


def mesh_of(model):
    """Return the underlying Mesh buffer container from a runtime or HKTex model."""
    mesh = getattr(model, "mesh", None)
    if mesh is not None:
        return mesh
    mesh = getattr(model, "_HeatKernelTexture__mesh", None)
    if mesh is None:
        raise AttributeError("Model must expose mesh or _HeatKernelTexture__mesh")
    return mesh


def barycentric_cross(points: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """Compute exact FP64 cross-product barycentric coordinates on mesh triangles."""
    pts = points.double()
    tri = triangles.double()
    edge_a = tri[..., 1, :] - tri[..., 0, :]
    edge_b = tri[..., 2, :] - tri[..., 0, :]
    rel = pts - tri[..., 0, :]
    scale = torch.maximum(edge_a.norm(dim=-1), edge_b.norm(dim=-1))
    if not bool(torch.all(scale > 0)):
        raise ValueError("Degenerate zero-length triangle edge encountered")
    edge_a = edge_a / scale[..., None]
    edge_b = edge_b / scale[..., None]
    rel = rel / scale[..., None]
    normal = torch.linalg.cross(edge_a, edge_b, dim=-1)
    denom = (normal * normal).sum(-1)
    if not bool(torch.all(denom > 0) and torch.isfinite(denom).all()):
        raise ValueError("Degenerate zero-area triangle encountered")
    u = (torch.linalg.cross(rel, edge_b, dim=-1) * normal).sum(-1) / denom
    w = (torch.linalg.cross(edge_a, rel, dim=-1) * normal).sum(-1) / denom
    return torch.stack((1.0 - u - w, u, w), dim=-1)


def source_frames(mesh, face_ids: torch.Tensor, double: bool = False):
    """Construct orthonormal tangent frames (e1, e2, N) for triangle indices."""
    fid = face_ids.long()
    verts = mesh.verts.double() if double else mesh.verts
    fnorms = mesh.fnorms.double() if double else mesh.fnorms
    tri = verts[mesh.faces[fid].long()]
    eps = 1e-30 if double else 1e-12
    normal = fnorms[fid]
    normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=eps)
    edge = tri[:, 1] - tri[:, 0]
    e1 = edge - (edge * normal).sum(1, keepdim=True) * normal
    e1 = e1 / e1.norm(dim=1, keepdim=True).clamp(min=eps)
    e2 = torch.linalg.cross(normal, e1, dim=-1)
    return e1, e2, normal


def direction_from_angle(phi: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
    """Map tangent-frame angles phi in [-pi, pi] to 3D unit tangent directions."""
    return phi.cos()[:, None] * e1 + phi.sin()[:, None] * e2


def angle_from_direction(
    direction: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor, normal: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 3D directions onto (e1, e2) and return (phi, unit_tangent)."""
    tangent = direction - (direction * normal).sum(1, keepdim=True) * normal
    unit = tangent / tangent.norm(dim=1, keepdim=True).clamp(min=1e-12)
    phi = torch.atan2((unit * e2).sum(1), (unit * e1).sum(1))
    return phi, unit


@torch.no_grad()
def repair_kernel_barycentrics(model, mesh) -> int:
    """Clamp tiny numerical barycentric drift back into the host triangle while preserving cuts."""
    face_ids = model.kernel_face_ids.long()
    positions = model.kernel_locations
    triangles = mesh.verts[mesh.get_face_vertices(face_ids).long()]
    bary = barycentric_cross(positions, triangles)
    if not bool(torch.isfinite(bary).all()):
        raise RuntimeError("Non-finite kernel barycentric coordinates")
    outside = bary.min(1).values < -1e-6
    if not bool(outside.any()):
        return 0
    clamped = bary[outside].clamp(min=0.0)
    clamped = clamped / clamped.sum(1, keepdim=True)
    clamped = (clamped + 1e-6) / (1.0 + 3e-6)
    fixed = (triangles[outside].double() * clamped[..., None]).sum(1).to(positions.dtype)
    displacement = (fixed.double() - positions[outside].double()).norm(dim=1)
    if float(displacement.max()) > 1e-4:
        raise RuntimeError(f"Unexpected large kernel triangle drift: {float(displacement.max())}")
    old_pos = positions[outside].clone()
    positions[outside] = fixed
    if hasattr(model, "_cut_directions") and hasattr(model, "_cut_offsets"):
        normal = model._cut_directions[outside]
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-10)
        shift = (normal * (old_pos - fixed)).sum(1) / model._cut_scales[outside]
        model._cut_offsets[outside] += shift
    return int(outside.sum())


def install_mesh_barycentrics():
    """Patch HKTex Mesh.cartesian_to_barycentric to use exact FP64 cross-product coordinates."""
    from hktex.modules.mesh import Mesh

    if getattr(Mesh, "_cuttex_cross_bary", False):
        return
    Mesh.cartesian_to_barycentric = (
        lambda self, pts, vert_ids: barycentric_cross(pts, self.verts[vert_ids.long()]).to(pts.dtype)
    )
    Mesh._cuttex_cross_bary = True


def install_float64_tracer():
    """Run DiGeo surface geodesic tracing in FP64 while keeping model tensors in FP32."""
    import digeo
    from hktex.modules.tracer import GPUGeodesicTracer

    if getattr(GPUGeodesicTracer, "_cuttex_fp64", False):
        return

    @torch.no_grad()
    def trace(
        self,
        coords,
        face_ids,
        tangent_vector,
        *,
        bary_coords=None,
        transport_vector=None,
        out_coords=None,
        out_face_ids=None,
        out_transport_vector=None,
    ):
        if not hasattr(self, "_double_mesh"):
            self._double_mesh = digeo.Mesh(
                positions=self.mesh.verts.cpu().numpy(),
                triangles=self.mesh.faces.cpu().numpy(),
                triangle_normals=self.mesh.fnorms.cpu().numpy(),
                vertex_normals=self.mesh.vnorms.cpu().numpy(),
                device=coords.device,
                dtype=torch.float64,
            )
        ids = face_ids.long()
        triangles = self.mesh.verts[self.mesh.get_face_vertices(ids).long()]
        bc = barycentric_cross(coords, triangles)
        direction = tangent_vector.double()
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            end, info = digeo.ops.trace_geodesics(
                self._double_mesh,
                digeo.MeshPointBatch(ids.int(), bc[:, 1:]),
                direction,
                gradient="none",
                use_python=False,
                max_steps=4096,
                save_parallel_transport=True,
                save_end_direction=True,
                debug=False,
                print_warnings=True,
                avoid_holes=self.cfg.avoid_holes,
            )
        finally:
            torch.set_default_dtype(prev_dtype)
        new_ids = end.faces.to(face_ids.dtype)
        points = end.interpolate(self._double_mesh).to(coords.dtype)
        output = points if out_coords is None else out_coords.copy_(points)
        faces = new_ids if out_face_ids is None else out_face_ids.copy_(new_ids)
        if transport_vector is None:
            return output, faces
        transported = torch.einsum(
            "pi,pij->pj", transport_vector.double(), info.rotation
        ).to(transport_vector.dtype)
        vectors = transported if out_transport_vector is None else out_transport_vector.copy_(transported)
        return output, faces, vectors

    GPUGeodesicTracer.trace = trace
    GPUGeodesicTracer._cuttex_fp64 = True


def install_deterministic_albo():
    """Make upstream ALBO precomputation deterministic and robust on symmetric meshes."""
    import numpy as np
    import scipy.linalg
    import scipy.sparse
    import scipy.sparse.linalg
    import hktex.modules.eigen_albo as ea_mod

    if getattr(ea_mod, "_cuttex_deterministic_albo", False):
        return
    orig_lbo = ea_mod.get_anisotropic_lbo
    orig_align = ea_mod.align_eigen

    def lbo_cpu(
        pos,
        face,
        face_normals=None,
        rotation_angle=0.0,
        anisotropy=0.0,
        local_direction=None,
    ):
        return orig_lbo(
            pos.cpu(),
            face.cpu(),
            None if face_normals is None else face_normals.cpu(),
            rotation_angle=rotation_angle,
            anisotropy=anisotropy,
            local_direction=None if local_direction is None else local_direction.cpu(),
        )

    def eig_fixed_v0(lapl, massvec, k_eig=128, eps=1e-8):
        lapl_eigsh = (lapl + scipy.sparse.identity(lapl.shape[0]) * eps).tocsc()
        mass_mat = scipy.sparse.diags(massvec)
        v0 = np.ones(lapl.shape[0], dtype=np.float32)
        failcount = 0
        while True:
            try:
                evals, evecs = scipy.sparse.linalg.eigsh(
                    lapl_eigsh.astype(np.float32),
                    k=k_eig,
                    M=mass_mat.astype(np.float32),
                    sigma=eps,
                    v0=v0,
                )
                evals = np.clip(evals, a_min=0.0, a_max=float("inf"))
                break
            except RuntimeError as exc:
                if failcount > 3:
                    raise ValueError("Failed to compute LBO eigendecomposition") from exc
                failcount += 1
                lapl_eigsh = lapl_eigsh + scipy.sparse.identity(lapl.shape[0]) * (
                    eps * (10**failcount)
                )
        return evals, evecs

    def align_with_gesvd_fallback(*args, **kwargs):
        try:
            return orig_align(*args, **kwargs)
        except np.linalg.LinAlgError:
            svd0 = scipy.linalg.svd
            scipy.linalg.svd = lambda m, *aa, **kk: svd0(
                m, *aa, lapack_driver="gesvd", **kk
            )
            try:
                return orig_align(*args, **kwargs)
            finally:
                scipy.linalg.svd = svd0

    ea_mod.get_anisotropic_lbo = lbo_cpu
    ea_mod.compute_eig_laplacian = eig_fixed_v0
    ea_mod.align_eigen = align_with_gesvd_fallback
    ea_mod._cuttex_deterministic_albo = True
