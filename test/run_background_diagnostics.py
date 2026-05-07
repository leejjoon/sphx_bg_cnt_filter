"""
Minimal driver: extract background diagnostics to an .npz, then render the
figure from that .npz. Run from the directory holding the FITS input.
"""

import os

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

extract_background_diagnostics(IMAGE_FITS, NPZ_PATH)
plot_background_diagnostics(NPZ_PATH, output_png=OUT_PNG, show=True)
print(f"wrote {NPZ_PATH} and {OUT_PNG}")
