# External Dependencies

CutTex builds on the public HKTex implementation but does **not** redistribute
its source tree.

## HKTex

- Project: Heat Kernel Textures
- Repository: https://github.com/circle-group/hktex
- License: MIT
- Tested revision: `b9137129dde251160dfb70e09ef89de7133bccd5`

Clone the exact tested revision with:

```bash
git clone https://github.com/circle-group/hktex.git external/hktex
git -C external/hktex checkout b9137129dde251160dfb70e09ef89de7133bccd5
```

The checkout is placed in `external/hktex/`, which is intentionally excluded
from this repository. CutTex also accepts an existing checkout through
`--hktex-root /path/to/hktex` or the `HKTEX_ROOT` environment variable.

The pinned revision matters because CutTex integrates with HKTex's internal
trainer, renderer, geodesic optimizer, and density-controller APIs. An
arbitrary newer HKTex revision is not assumed to be compatible.
