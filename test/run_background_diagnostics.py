"""
Minimal driver: extract background diagnostics to an .npz, then render the
figure from that .npz. Run from the directory holding the FITS input.

Edges are pre-computed from ``N_CONTOUR`` here and passed through, so the
same band layout can be reused across files.
"""

import os

import numpy as np

from sphx_bg_cnt_filter.diagnostics import (
    extract_background_diagnostics,
    plot_background_diagnostics,
)
from sphx_bg_cnt_filter.filter import build_log_bin_edges
from sphx_bg_cnt_filter.inputs import wavelength_map_from_hdul
from sphx_bg_cnt_filter.io import fits_open

HERE = "level2_2025W23_1C_D4"
IMAGE_FITS = os.path.join(
    HERE, "level2_2025W23_1C_0166_3D4_spx_l2b-v19-2025-251.fits"
)
NPZ_PATH = os.path.join(HERE, "background_diagnostics.npz")
OUT_PNG = os.path.join(HERE, "background_diagnostics.png")

N_CONTOUR = 17 * 8

with fits_open(IMAGE_FITS) as hdul:
    wl_map = wavelength_map_from_hdul(hdul)
    edges = build_log_bin_edges(wl_map, N_CONTOUR)
    data = extract_background_diagnostics(hdul, n_contour=edges)

np.savez_compressed(NPZ_PATH, **data)
with np.load(NPZ_PATH, allow_pickle=False) as d:
    plot_background_diagnostics(d, output_png=OUT_PNG, show=True)
print(f"wrote {NPZ_PATH} and {OUT_PNG}")

# fs.ls("nasa-irsa-spherex/qr2/level2", detail=False)
