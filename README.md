# CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights

<a href="https://arxiv.org/abs/2612.07945"><img src="https://img.shields.io/badge/arXiv-2612.07945-b31b1b" height=22.5></a>
<a href="./LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-yellow" height=22.5></a>

![Teaser image](./assets/teaser.png)

**CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights**<br>
Heyuan Li, Xiaoning Huang, Shujian Yu, Fan Yang, Xiao Cao, Haolin Liu, Chunchao Guo, Yuda Qiu, Xiaoguang Han

Abstract: *Heat Kernel Textures (HKTex) represents mesh appearance directly on the surface using learnable anisotropic heat kernels, avoiding UV seams and parameterization distortion. However, their approximately elliptical footprints and gradually decaying responses leak color across sharp boundaries, resulting in blur and artifacts. HKTex uses signed color residuals to compensate for this leakage, but doing so can trigger chains of compensatory updates among overlapping kernels, propagating errors into surrounding regions; clamping out-of-range RGB values further blocks gradients. We introduce CutTex, which learns a cut line for each kernel to cut away unwanted color influence and capture sharp transitions in text, barcodes, and high-contrast graphics. Instead of signed color residuals, CutTex blends directly learned RGB colors in [0, 1]. To retain flexible control over this blend, we introduce learnable virtual heights: higher kernels suppress lower kernels' color contributions, providing layer-like control without changing geometry. We adapt HKTex's optimization to the augmented kernels and store cut parameters only for kernels that use them, limiting storage overhead. Experiments demonstrate improved reconstruction quality on both objects with sharp texture boundaries and general textured objects.*

## 1. Environment Setup

The environment targets **Python 3.11**, **Linux**, and an **NVIDIA GPU** with a **CUDA 12.9-compatible driver**. `mamba` (recommended) or `conda`, `git`, sufficient GPU memory/disk space, and network access to GitHub, Conda channels, and PyPI are required during setup.

Because CutTex builds on [HKTex](https://github.com/circle-group/hktex), please clone the upstream HKTex repository into `external/hktex` after creating the environment:

```bash
mamba env create -f environment.yml
mamba activate cuttex
pip install -e .

# Download the upstream HKTex repository into external/hktex (git-ignored)
git clone https://github.com/circle-group/hktex.git external/hktex
git -C external/hktex checkout b9137129dde251160dfb70e09ef89de7133bccd5

python scripts/check_install.py --with-hktex
```

If you already have the HKTex checkout elsewhere on disk, set `export HKTEX_ROOT=/path/to/hktex` or pass `--hktex-root /path/to/hktex`.

<details>
<summary>Alternative: step-by-step manual installation</summary>

```bash
mamba create -n cuttex python=3.11.13 -y
mamba activate cuttex

pip install torch==2.10.0+cu129 torchvision==0.25.0+cu129 --index-url https://download.pytorch.org/whl/cu129
pip install torch_geometric==2.7.0 digeo==0.0.4
pip install trimesh==4.11.2 Pillow==12.0.0 rtree==1.4.1 robust_laplacian==1.0.0 point-cloud-utils==0.34.0 libigl==2.6.1 potpourri3d==1.3
pip install mitsuba==3.7.1 termcolor==3.3.0 tqdm==4.67.3 matplotlib==3.10.8 jaxtyping==0.3.9 omegaconf==2.3.0
pip install "imageio[ffmpeg]==2.37.2" torchmetrics==1.8.2 scikit-learn==1.8.0

mamba install -c pytorch -c nvidia -c rapidsai -c conda-forge libnvjitlink=12.9.86 faiss-gpu-cuvs=1.13.1 -y
pip install -e .

git clone https://github.com/circle-group/hktex.git external/hktex
git -C external/hktex checkout b9137129dde251160dfb70e09ef89de7133bccd5

python scripts/check_install.py --with-hktex
```

</details>

Lightweight structure, codec, and API checks (no GPU required) can also be run via:

```bash
python -m unittest discover -s tests -v
```

## 2. Training CutTex

Run commands from the repository root using `python train.py` (or the installed `cuttex` CLI command). Trained CutTex checkpoints (`model.pt`), compact geometric binary textures (`model.ctxlean`), and quantitative summaries (`metrics.json`) are saved under `outputs/` by default.

| Configuration | Task |
| :--- | :--- |
| `configs/texture_cuttex.yaml` | Default KNN-accelerated CutTex fitting on a UV-textured triangular mesh (`1,000 → 5,000` kernels, `5,000` steps). |
| `configs/multiview_cuttex.yaml` | Default CutTex fitting from multi-view camera observations via Mitsuba 3 differentiable ray rendering (`60` epochs / `3,840` ray steps). |

### 2.1 UV Texture Fitting

Fit CutTex on the bundled textured example mesh (`examples/cylinder_test_palette/cylinder_test_palette.obj`) or on your own `.obj`/`.glb` mesh:

```bash
mamba activate cuttex

# Train CutTex on the bundled example mesh
python train.py \
  --gpu 0 \
  --config configs/texture_cuttex.yaml \
  --output-dir outputs/cuttex_uv

# Train CutTex on your own UV-textured triangular mesh
python train.py \
  --gpu 0 \
  --config configs/texture_cuttex.yaml \
  --mesh-path /path/to/your/textured_mesh.obj \
  --output-dir outputs/custom_cuttex_uv
```

Configuration fields can also be overridden directly from the command line using dot notation:

```bash
python train.py \
  --gpu 0 \
  --config configs/texture_cuttex.yaml \
  --mesh-path /path/to/your/textured_mesh.obj \
  trainer.model.n_sources=2000 \
  optim.iters=10000
```

### 2.2 Multi-View Image Fitting

Reconstruct surface textures from multi-view camera observations via Mitsuba 3 differentiable ray rendering (default profile: `60` epochs / `3,840` ray steps, `16` training views, `256 × 256` resolution, `5,000 → 10,000` kernels):

```bash
# Train CutTex with the default multi-view profile
python train.py \
  --gpu 0 \
  --task multiview \
  --config configs/multiview_cuttex.yaml \
  --output-dir outputs/cuttex_multiview

# Train CutTex from multi-view observations of your own mesh
python train.py \
  --gpu 0 \
  --task multiview \
  --config configs/multiview_cuttex.yaml \
  --mesh-path /path/to/your/textured_mesh.obj \
  --output-dir outputs/custom_cuttex_multiview
```

## 3. Compact Serialization and Python API

Trained CutTex models export both a clean PyTorch state dictionary (`model.pt`) and a compact geometric binary file (`model.ctxlean`).

```python
from pathlib import Path
import torch
import cuttex

# Train CutTex directly from Python
summary = cuttex.fit_uv_texture(
    mesh_path="examples/cylinder_test_palette/cylinder_test_palette.obj",
    output_dir="outputs/cuttex_uv",
)

# Inspect and decode the compact geometric binary texture (.ctxlean)
blob = Path("outputs/cuttex_uv/model.ctxlean").read_bytes()
header = cuttex.read_header(blob)  # {'N': ..., 'C': ..., 'power': 1, 'format': ...}

mesh_state = torch.load("outputs/cuttex_uv/model.pt", map_location="cpu")
decoded_state, power = cuttex.decode(blob, mesh_state)
```

## 4. Side-by-Side Comparison with HKTex

To run baseline [HKTex](https://github.com/circle-group/hktex) alongside CutTex under shared Laplace–Beltrami spectral precomputation and generate side-by-side **3D views, UV-atlas reconstructions, and zoomed boundary crops**, run `run_demo.py` (or `cuttex-demo`):

```bash
# 1) Side-by-side UV fitting comparison (renders comparison_fitting.png & comparison_uv_atlas.png)
python run_demo.py \
  --gpu 0 \
  --output-dir outputs/uv_comparison

# 2) Side-by-side multi-view fitting comparison (renders comparison_fitting.png)
python run_demo.py \
  --gpu 0 \
  --task multiview \
  --output-dir outputs/multiview_comparison
```

## Repository Structure

```text
CutTex/
├── assets/
│   └── teaser.png                        # Paper teaser figure
├── configs/
│   ├── texture_cuttex.yaml               # Default CutTex UV texture fitting config
│   └── multiview_cuttex.yaml             # Default CutTex multi-view ray fitting config
├── examples/
│   └── cylinder_test_palette/            # Bundled textured example mesh (.obj/.mtl/.png)
├── scripts/
│   └── check_install.py                  # Validate CutTex environment, API, and CUDA
├── src/cuttex/
│   ├── __init__.py                       # Lazy public API exports
│   ├── cli.py                            # CLI entry points (cuttex / cuttex-demo)
│   ├── codec.py                          # CTXLEAN2 geometric codec & CTXLEAN1 reader
│   ├── density_control.py                # 64-bin RGB color entropy & boundary-aware ADC
│   ├── dynamics.py                       # Angle Adam, cross-face transport & EMA scale refresh
│   ├── export.py                         # Clean checkpoint normalization & verification
│   ├── forward.py                        # Tangent-plane cuts, back-face gate & height mixing
│   ├── geometry.py                       # Tangent frames, FP64 barycentrics & geodesic repair
│   ├── initialization.py                 # UV/multi-view Sobel/NMS edge probes & TLS fitting
│   ├── pruning.py                        # Optional end-only two-probe UCB cut revocation
│   ├── trainers.py                       # UV and multi-view CutTex & comparison workflows
│   └── visualize.py                      # 3D turntable, UV-atlas, and zoom comparison figures
├── tests/
│   └── test_smoke.py                     # Lightweight structure, config, API, and asset checks
├── environment.yml                       # Reproducible Conda/Mamba environment specification
├── pyproject.toml                        # Package metadata and console entry points
├── train.py                              # Main CutTex training entry point
├── run_demo.py                           # Side-by-side CutTex vs. HKTex comparison entry point
├── THIRD_PARTY.md                        # Pinned external dependency notice
├── LICENSE                               # MIT License
└── README.md                             # Project documentation
```

## Citation

If you find CutTex useful in your research, please cite:

```bibtex
@article{li2026cuttex,
  title   = {CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights},
  author  = {Li, Heyuan and Huang, Xiaoning and Yu, Shujian and Yang, Fan and Cao, Xiao and Liu, Haolin and Guo, Chunchao and Qiu, Yuda and Han, Xiaoguang},
  journal = {arXiv preprint arXiv:2612.07945},
  year    = {2026}
}
```

## Acknowledgments

CutTex builds upon the intrinsic spectral solver, surface geodesic optimizer, and Mitsuba 3 ray rendering infrastructure of [HKTex](https://github.com/circle-group/hktex). Upstream repository, pinned commit, and license details are documented in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
