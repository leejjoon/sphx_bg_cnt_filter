"""
Minimal driver: extract background diagnostics to an .npz, then render the
figure from that .npz. Run from the directory holding the FITS input.
"""

import os

import numpy as np

from sphx_bg_cnt_filter.diagnostics import (
    extract_background_diagnostics,
    plot_background_diagnostics,
)

HERE = "level2_2025W23_1C_D4"
IMAGE_FITS = os.path.join(
    HERE, "level2_2025W23_1C_0166_3D4_spx_l2b-v19-2025-251.fits"
)
NPZ_PATH = os.path.join(HERE, "background_diagnostics.npz")
OUT_PNG = os.path.join(HERE, "background_diagnostics.png")

data = extract_background_diagnostics(IMAGE_FITS)
np.savez_compressed(NPZ_PATH, **data)
with np.load(NPZ_PATH, allow_pickle=False) as d:
    plot_background_diagnostics(d, output_png=OUT_PNG, show=True)
print(f"wrote {NPZ_PATH} and {OUT_PNG}")

# fs.ls("nasa-irsa-spherex/qr2/level2", detail=False)
