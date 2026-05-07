"""
One-off helper: turn the L2 file's WCS-WAVE anchor grid into a per-pixel
wavelength map and turn FLAGS into a 1=good/0=bad mask so the standalone
contour-filter CLI can be tested on real SPHEREx data.

This script is *not* part of the package and is not needed in normal use
(the production pipeline supplies a wavelength FITS via
`MapMakerParams.get_wl_array`). It is here only because the L2 product
encodes the wavelength solution as a sparse anchor table rather than a
direct 2-D image.
"""

import os
import sys

import numpy as np
from astropy.io import fits

L2 = os.path.join(os.path.dirname(__file__),
                  "level2_2025W23_1C_0165_1D4_spx_l2b-v19-2025-251.fits")
WL_OUT = os.path.join(os.path.dirname(__file__), "wavelength_map.fits")
MASK_OUT = os.path.join(os.path.dirname(__file__), "mask.fits")


def bilinear_2d(x_anchors, y_anchors, vals, nx, ny):
    """
    Bilinear interpolation from an (Ny, Nx) anchor grid (with monotone but
    possibly non-uniform anchor coordinates) to a regular (ny, nx) grid.

    Parameters
    ----------
    x_anchors : (Nx,) ndarray  — anchor X positions (1-indexed in WCS-WAVE)
    y_anchors : (Ny,) ndarray  — anchor Y positions
    vals      : (Ny, Nx) ndarray
    nx, ny    : output grid size

    Returns
    -------
    out : (ny, nx) ndarray   — interpolated values at integer pixels
                                (1..nx along x, 1..ny along y)
    """
    # First interpolate along x at each anchor row.
    x_out = np.arange(1, nx + 1)
    inter_x = np.empty((vals.shape[0], nx), dtype=float)
    for j in range(vals.shape[0]):
        inter_x[j, :] = np.interp(x_out, x_anchors, vals[j, :])

    # Then interpolate along y at each output column.
    y_out = np.arange(1, ny + 1)
    out = np.empty((ny, nx), dtype=float)
    for i in range(nx):
        out[:, i] = np.interp(y_out, y_anchors, inter_x[:, i])
    return out


def main():
    if not os.path.exists(L2):
        print(f"missing test FITS: {L2}", file=sys.stderr)
        return 1

    with fits.open(L2, memmap=False) as hdul:
        image = np.asarray(hdul["IMAGE"].data)        # (2040, 2040)
        flags = np.asarray(hdul["FLAGS"].data)        # (2040, 2040)
        rec = hdul["WCS-WAVE"].data[0]
        x_anchors = np.asarray(rec["X"]).astype(int)  # (13,)
        y_anchors = np.asarray(rec["Y"]).astype(int)  # (20,)
        values    = np.asarray(rec["VALUES"])         # (20, 13, 2)
        wl_anchors = values[..., 0].astype(float)     # central wl, um
        bw_anchors = values[..., 1].astype(float)     # bandwidth, um

    ny, nx = image.shape
    print(f"image shape: {image.shape}, dtype: {image.dtype}")
    print(f"wl anchor grid: {wl_anchors.shape}, "
          f"range {wl_anchors.min():.4f}–{wl_anchors.max():.4f} um")

    print("building per-pixel wavelength map by bilinear interpolation...")
    wl_map = bilinear_2d(x_anchors, y_anchors, wl_anchors, nx, ny)
    print(f"  pixel-wl range: {wl_map.min():.4f}–{wl_map.max():.4f} um")

    # SSDC L2 FLAGS is a bitmask. The bit definitions are in the FLAGS
    # header (MP_*). Bit 21 = MP_SOURCE flags a pixel that contains a
    # source — that is *not* a bad pixel for the contour filter. The
    # remaining MP_* bits are genuine quality flags.
    bad_bits = [
        0,   # MP_TRANSIENT
        1,   # MP_OVERFLOW
        2,   # MP_SUR_ERROR
        4,   # MP_PHANTOM
        5,   # MP_REFERENCE
        6,   # MP_NONFUNC
        7,   # MP_DICHROIC
        9,   # MP_MISSING_DATA
        10,  # MP_HOT
        11,  # MP_COLD
        12,  # MP_FULLSAMPLE
        14,  # MP_PHANMISS
        15,  # MP_NONLINEAR
        17,  # MP_PERSIST
        19,  # MP_OUTLIER
    ]
    bad_mask = np.int32(0)
    for b in bad_bits:
        bad_mask |= np.int32(1) << b
    mask = ((flags & bad_mask) == 0).astype(np.int16)
    # Also mark NaN pixels in the image as bad.
    mask[~np.isfinite(image)] = 0
    n_good = int(mask.sum())
    print(f"mask: {n_good}/{mask.size} good pixels "
          f"({100.0 * n_good / mask.size:.1f}%)")

    fits.PrimaryHDU(data=wl_map.astype("float32")).writeto(
        WL_OUT, overwrite=True)
    fits.PrimaryHDU(data=mask).writeto(MASK_OUT, overwrite=True)
    print(f"wrote {WL_OUT}")
    print(f"wrote {MASK_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
