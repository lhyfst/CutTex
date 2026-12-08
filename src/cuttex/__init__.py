"""CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights.

Public objects are loaded lazily so codec inspection does not require the full
CUDA/HKTex training stack and so FAISS can initialize before other C++ modules.
"""

from importlib import import_module

HKTEX_PINNED_REPOSITORY = "https://github.com/circle-group/hktex.git"
HKTEX_PINNED_COMMIT = "b9137129dde251160dfb70e09ef89de7133bccd5"

_EXPORTS = {
    "decode": (".codec", "decode"),
    "encode": (".codec", "encode"),
    "format_info": (".codec", "format_info"),
    "read_header": (".codec", "read_header"),
    "CutParameterAdam": (".dynamics", "CutParameterAdam"),
    "attach_cut_parameters": (".dynamics", "attach_cut_parameters"),
    "refresh_cut_scales": (".dynamics", "refresh_cut_scales"),
    "sync_angles_after_step": (".dynamics", "sync_angles_after_step"),
    "sync_angles_before_step": (".dynamics", "sync_angles_before_step"),
    "training_cut_forward": (".dynamics", "training_cut_forward"),
    "export_clean_state_dict": (".export", "export_clean_state_dict"),
    "evaluate_single_cut_effects": (".pruning", "evaluate_single_cut_effects"),
    "from_alpha_lean": (".forward", "from_alpha_lean"),
    "hktex_from_alpha": (".forward", "hktex_from_alpha"),
    "probabilities": (".forward", "probabilities"),
    "runtime_from_state": (".forward", "runtime_from_state"),
    "select_revocable_cuts": (".pruning", "select_revocable_cuts"),
    "barycentric_cross": (".geometry", "barycentric_cross"),
    "repair_kernel_barycentrics": (".geometry", "repair_kernel_barycentrics"),
    "source_frames": (".geometry", "source_frames"),
    "compare_multiview_fitting": (".trainers", "compare_multiview_fitting"),
    "compare_uv_fitting": (".trainers", "compare_uv_fitting"),
    "fit_hktex_multiview": (".trainers", "fit_hktex_multiview"),
    "fit_hktex_uv_texture": (".trainers", "fit_hktex_uv_texture"),
    "fit_multiview_images": (".trainers", "fit_multiview_images"),
    "fit_uv_texture": (".trainers", "fit_uv_texture"),
}

__all__ = [
    "CutParameterAdam",
    "HKTEX_PINNED_COMMIT",
    "HKTEX_PINNED_REPOSITORY",
    "attach_cut_parameters",
    "barycentric_cross",
    "compare_multiview_fitting",
    "compare_uv_fitting",
    "decode",
    "encode",
    "evaluate_single_cut_effects",
    "export_clean_state_dict",
    "fit_hktex_multiview",
    "fit_hktex_uv_texture",
    "fit_multiview_images",
    "fit_uv_texture",
    "format_info",
    "from_alpha_lean",
    "hktex_from_alpha",
    "probabilities",
    "read_header",
    "refresh_cut_scales",
    "repair_kernel_barycentrics",
    "runtime_from_state",
    "select_revocable_cuts",
    "source_frames",
    "sync_angles_after_step",
    "sync_angles_before_step",
    "training_cut_forward",
]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
