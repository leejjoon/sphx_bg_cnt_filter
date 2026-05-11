# %% [markdown]
# # How to use `sphx_bg_cnt_filter` — background extraction demo
#
# This example shows the typical pipeline-style call sequence: build a
# mask, derive the 1-D per-band background as a quantile across spatial
# chunks, then subtract it with the natural-cubic-spline path.
#
#     from sphx_bg_cnt_filter import (
#         compute_background_chunked, sigma_clip_mask, subtract_background,
#     )
#
#     sc_mask = sigma_clip_mask(data=image, wl_array=wl_map,
#                               n_contour=2048, sigma=3.0,
#                               mask=flags_mask)
#     mask    = ((flags_mask != 0) & (sc_mask != 0)).astype(np.int8)
#     band_bg, edges, chunk_profiles, chunk_slices = compute_background_chunked(
#         data=image, wl_array=wl_map, n_contour=17,
#         n_chunks=6, quantile=0.25, chunk_axis=1,
#         mask=mask, agg='mean',
#     )
#     filtered = subtract_background(data=image, wl_array=wl_map,
#                                    band_bg=band_bg, edges=edges,
#                                    method='spline')
#
# `contour_filter` is still available as a one-shot wrapper around
# those calls; we use the explicit form here so the per-chunk
# profiles are in hand for plotting.
#
# Everything else in this script is just visualisation. We
#
# * load the test L2 image, the per-pixel wavelength map, and the
#   FLAGS-derived mask,
# * AND-combine FLAGS with a per-LVF-band sigma-clip mask, matching the
#   upstream pipeline order,
# * derive the 1-D per-band background and subtract it from the image,
# * plot the pixel-value distribution before vs. after subtraction.
#
# Plotting strategy: we never scatter individual pixels (~4M of them).
# Instead we summarise with
# * a 2-D histogram of (wavelength, pixel value) — dense, fast, lossless
#   in shape — with the per-band background mean overlaid,
# * a 1-D histogram of pixel values (good pixels only) before vs. after
#   subtraction,
# * a line plot of the per-band background level vs. wavelength.
#
# Run as a script:
#     .venv/bin/python test/example_background_distribution.py
# Or open in Jupyter / VS Code — the `# %%` cell markers are recognised.

# %%
import os

import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt

from sphx_bg_cnt_filter import (
    compute_background_chunked,
    get_band_indices,
    mask_from_flags,
    sigma_clip_mask,
    subtract_background,
    wavelength_map_from_hdul,
)

# Run this script (or open the notebook) from the directory that
# contains the FITS inputs — i.e., `test/`.
HERE = "."
HERE = "level2_2025W23_1C_D4"
IMAGE_FITS = os.path.join(
    # HERE, "level2_2025W23_1C_0165_1D4_spx_l2b-v19-2025-251.fits"
    HERE, "level2_2025W23_1C_0166_3D4_spx_l2b-v19-2025-251.fits"
)

N_CONTOUR = 17*8

# Chunked-background parameters. We split the image along the
# cross-dispersion axis (NAXIS1, numpy axis 1) into N_CHUNKS slabs, run
# `compute_background` on each on a shared band-edge grid, and take the
# QUANTILE across chunks. Quantile=0.25 biases toward the cleaner
# slabs — a robustness step orthogonal to the per-band sigma-clip mask.
N_CHUNKS    = 6
QUANTILE    = 0.25
CHUNK_AXIS  = 1

# Sigma-clip parameters. The upstream SigmaClipParams default is 2048
# bands; here we use 4× the contour-filter resolution (17 × 4 = 68),
# which is finer than the contour bands but still gives plenty of
# pixels per band for a stable sigma estimate. astropy default
# maxiters=5.
SIGMA       = 3.0
SC_NCONTOUR = 17 * 4
SC_MAXITERS = 5

OUT_PNG = os.path.join(HERE, "example_background_distribution.png")

# %% [markdown]
# ## 1. Load inputs
#
# Build the per-pixel wavelength map and the FLAGS-derived bad-pixel
# mask directly from the L2 FITS using the package helpers
# `wavelength_map_from_anchors` (bilinear interpolation of the WCS-WAVE
# anchor grid) and `mask_from_flags` (OR of every `MP_*` bit defined in
# the FLAGS header except `MP_SOURCE`, plus NaN data pixels). The mask
# here is the FLAGS-derived bad-pixel mask only — sigma-clipping is
# layered on next, matching the upstream pipeline order
# (FLAGS → sources → DBS → sigma_clip → pixelmask → contour filter).

# %%
with fits.open(IMAGE_FITS, memmap=False) as hdul:
    image = np.asarray(hdul["IMAGE"].data, dtype=float)
    flags = np.asarray(hdul["FLAGS"].data)
    flags_header = hdul["FLAGS"].header
    wl_map = wavelength_map_from_hdul(hdul)

ny, nx = image.shape
flags_mask = mask_from_flags(           # 1 = good, 0 = bad
    flags, header=flags_header, image=image,
)

print(f"image  : shape={image.shape}, "
      f"finite={np.isfinite(image).sum():,}/{image.size:,}")
print(f"wl_map : {wl_map.min():.3f}–{wl_map.max():.3f} um")
print(f"flags  : {int((flags_mask != 0).sum()):,} good / "
      f"{flags_mask.size:,} total "
      f"({100 * (flags_mask != 0).sum() / flags_mask.size:.1f}%)")

# %% [markdown]
# ## 2. Build the sigma-clip mask and AND it with FLAGS
#
# `sigma_clip_mask` reproduces the upstream `__get_sigmaclipmask` step
# (`pixelmask.py:105`). It returns a 1=keep / 0=clipped int8 array,
# clipping per log-spaced LVF band so the rejection threshold tracks the
# wavelength-dependent sky brightness. The result is AND-combined with
# the FLAGS mask before passing to `contour_filter`.

# %%
sc_mask = sigma_clip_mask(
    data=image,
    wl_array=wl_map,
    n_contour=SC_NCONTOUR,
    sigma=SIGMA,
    maxiters=SC_MAXITERS,
    mask=flags_mask,        # exclude already-bad pixels from the band stats
)
mask = ((flags_mask != 0) & (sc_mask != 0)).astype(np.int8)

n_clipped = int(((flags_mask != 0) & (sc_mask == 0)).sum())
n_good    = int((mask != 0).sum())
print(f"sigma-clip rejected {n_clipped:,} extra pixels "
      f"(sigma={SIGMA}, n={SC_NCONTOUR})")
print(f"final  : {n_good:,} good / {mask.size:,} total "
      f"({100 * n_good / mask.size:.1f}%)")

# %% [markdown]
# ## 3. Derive the 1-D per-band background (chunked + quantile)
#
# `compute_background_chunked` splits the image along `chunk_axis`
# (default: numpy axis 1 = NAXIS1, the cross-dispersion axis for
# SPHEREx LVF) into `n_chunks` equal slabs, runs the per-band mean on
# each on a *shared* edge grid built from the full image, and returns
# the across-chunk quantile as the final 1-D background — plus the
# intermediate `chunk_profiles` so we can compare them.
#
# Why chunk-and-quantile? Each slab still spans the full wavelength
# range, but bright sources or residual artefacts tend to be
# concentrated in a few slabs rather than spread uniformly. Taking the
# lower quartile across chunks pulls the estimate toward the cleaner
# slabs without throwing data away.

# %%
band_bg, edges, chunk_profiles, chunk_slices = compute_background_chunked(
    data=image,
    wl_array=wl_map,
    n_contour=N_CONTOUR,
    n_chunks=N_CHUNKS,
    quantile=QUANTILE,
    chunk_axis=CHUNK_AXIS,
    mask=mask,
    agg="median",
)
band_centers = np.sqrt(edges[:-1] * edges[1:])  # geometric mean — log-bin centre

print(f"chunk_profiles : shape={chunk_profiles.shape}, "
      f"chunk_slices (axis={CHUNK_AXIS})={chunk_slices}")
print(f"final band_bg  (MJy/sr): min={np.nanmin(band_bg):.3f}, "
      f"max={np.nanmax(band_bg):.3f}, "
      f"median={np.nanmedian(band_bg):.3f}")

# %% [markdown]
# ## 4. Subtract the background from the image
#
# `subtract_background` with the default `method='spline'` fits a
# natural cubic spline through (log10(geometric band centre),
# band_bg) and subtracts its per-pixel evaluation at each pixel's
# wavelength — smoother across band boundaries than a piecewise
# constant subtraction. The original `image` is not modified.

# %%
filtered = subtract_background(
    data=image,
    wl_array=wl_map,
    band_bg=band_bg,
    edges=edges,
    method="spline",
)

# Sanity check: per-band residual medians over good pixels. With the
# chunk+quantile background and spline subtraction these are not
# forced to zero, but they should be small compared to the
# pre-subtraction band-mean (panel C).
mask_bool = mask.astype(bool)
post_med = np.full(N_CONTOUR, np.nan)
for i in range(N_CONTOUR):
    ndxs = get_band_indices(wl_map, edges, i)
    v = filtered[ndxs]
    v = v[mask_bool[ndxs] & np.isfinite(v)]
    if v.size:
        post_med[i] = np.median(v)
print(f"post-filter band medians: max|.|={np.nanmax(np.abs(post_med)):.3e}")

# %% [markdown]
# ## 5. Build the figure
#
# Flatten only the good pixels for the histograms — masked pixels and
# NaNs would dominate the dynamic range otherwise.

# %%
good = mask_bool & np.isfinite(image) & np.isfinite(filtered)
wl_good   = wl_map[good]
pre_good  = image[good]
post_good = filtered[good]

# Robust y-range for the 2-D histograms. Use *separate* percentile
# edges for the pre- and post-subtraction panels: after filtering, the
# distribution sits near zero with much smaller spread, so reusing the
# pre-filter range would compress all the post-filter structure into a
# narrow strip.
def _percentile_edges(values, n=200, frac_pad=0.05, q=(0.5, 99.5)):
    lo, hi = np.percentile(values, q)
    pad = frac_pad * (hi - lo)
    return np.linspace(lo - pad, hi + pad, n)

x_edges      = np.logspace(np.log10(edges[0]), np.log10(edges[-1]), 200)
y_edges_pre  = _percentile_edges(pre_good)
y_edges_post = _percentile_edges(post_good)

H_pre,  _, _ = np.histogram2d(wl_good, pre_good,  bins=[x_edges, y_edges_pre])
H_post, _, _ = np.histogram2d(wl_good, post_good, bins=[x_edges, y_edges_post])

# %%
fig = plt.figure(figsize=(12, 9), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

ax_pre  = fig.add_subplot(gs[0, 0])
ax_post = fig.add_subplot(gs[0, 1])   # independent y — see y_edges_post
ax_bg   = fig.add_subplot(gs[1, 0])
ax_hist = fig.add_subplot(gs[1, 1])

# Use pcolormesh (not imshow): the wavelength bins are log-spaced, so
# we need the cell widths to follow the actual edge positions. With
# imshow + set_xscale('log') the axis would be relabelled but the cells
# would stay laid out linearly, distorting the bin widths.

# Panel A: pre-subtraction 2-D histogram with final band background overlaid.
mesh0 = ax_pre.pcolormesh(
    x_edges, y_edges_pre, np.log10(H_pre.T + 1.0),
    cmap="magma", shading="flat",
)
ax_pre.set_xscale("log")
ax_pre.plot(
    band_centers, band_bg, "o-", color="cyan", lw=1.5, ms=4,
    label=f"final bg (q={QUANTILE} across {N_CHUNKS} chunks)",
)
for e in edges:
    ax_pre.axvline(e, color="white", lw=0.4, alpha=0.3)
ax_pre.set_title("Before: pixel value vs. wavelength")
ax_pre.set_xlabel("wavelength (um)")
ax_pre.set_ylabel("pixel value (MJy/sr)")
ax_pre.legend(loc="upper right", fontsize=9)
fig.colorbar(mesh0, ax=ax_pre, label="log10(count + 1)")

# Panel B: post-subtraction 2-D histogram. y-extent is set from the
# post-filter percentiles so the residuals around zero fill the panel
# rather than getting squashed into one row at the bottom.
mesh1 = ax_post.pcolormesh(
    x_edges, y_edges_post, np.log10(H_post.T + 1.0),
    cmap="magma", shading="flat",
)
ax_post.set_xscale("log")
ax_post.axhline(0.0, color="cyan", lw=1.0, alpha=0.8, label="zero")
ax_post.plot(band_centers, post_med, "o", color="cyan", ms=3,
             label="post-filter band median")
for e in edges:
    ax_post.axvline(e, color="white", lw=0.4, alpha=0.3)
ax_post.set_title("After: pixel value vs. wavelength")
ax_post.set_xlabel("wavelength (um)")
ax_post.legend(loc="upper right", fontsize=9)
fig.colorbar(mesh1, ax=ax_post, label="log10(count + 1)")

# Panel C: per-chunk profiles vs. final quantile background. Each thin
# line is one cross-dispersion slab's per-band mean; the bold line is
# the across-chunk quantile that ends up being subtracted. The spread
# between chunks is a direct visual of how much spatial structure
# leaks into the global mean.
chunk_cmap = plt.get_cmap("viridis")
for i, (lo, hi) in enumerate(chunk_slices):
    color = chunk_cmap(i / max(len(chunk_slices) - 1, 1))
    ax_bg.plot(
        band_centers, chunk_profiles[i], "-", color=color, lw=0.9,
        alpha=0.85, label=f"chunk {i} [{lo}:{hi}]",
    )
ax_bg.plot(
    band_centers, band_bg, "o-", color="k", lw=2.0, ms=4,
    label=f"final (q={QUANTILE})",
)
ax_bg.set_xscale("log")
ax_bg.axhline(0.0, color="0.5", lw=0.7)
for e in edges:
    ax_bg.axvline(e, color="0.85", lw=0.5, zorder=0)
ax_bg.set_title(
    f"Per-chunk vs. final background "
    f"({N_CHUNKS} chunks along axis {CHUNK_AXIS}, "
    f"{N_CONTOUR} log-spaced bands)"
)
ax_bg.set_xlabel("band centre wavelength (um)")
ax_bg.set_ylabel("per-band background (MJy/sr)")
ax_bg.legend(loc="best", fontsize=7, ncol=2)

# Panel D: 1-D distribution before vs. after, log-y, good pixels only.
val_lo, val_hi = np.percentile(
    np.concatenate([pre_good, post_good]), [0.1, 99.9]
)
hist_edges = np.linspace(val_lo, val_hi, 200)
ax_hist.hist(pre_good,  bins=hist_edges, histtype="step", lw=1.5,
             color="C0", label="before")
ax_hist.hist(post_good, bins=hist_edges, histtype="step", lw=1.5,
             color="C3", label="after")
ax_hist.axvline(0.0, color="0.5", lw=0.7)
ax_hist.set_yscale("log")
ax_hist.set_title("Pixel-value distribution (good pixels)")
ax_hist.set_xlabel("pixel value (MJy/sr)")
ax_hist.set_ylabel("count")
ax_hist.legend()

fig.suptitle(
    "SPHEREx LVF contour filter — chunked background + spline subtraction "
    f"(FLAGS + {SIGMA:g}-sigma clip, "
    f"{N_CHUNKS} chunks × q={QUANTILE}, "
    f"n_contour={N_CONTOUR})",
    fontsize=13,
)

fig.savefig(OUT_PNG, dpi=130)
print(f"wrote {OUT_PNG}")
plt.show()
