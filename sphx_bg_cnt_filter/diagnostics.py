"""
Two-step diagnostic helpers for the LVF contour-filter background.

`extract_background_diagnostics` runs the same pipeline as
`example_background_distribution.py` (FLAGS mask -> sigma-clip -> per-band
background -> subtraction) and returns a dict holding everything the figure
needs: per-band background and edges, the 2-D (wavelength, pixel-value)
histograms before and after subtraction, the 1-D pixel-value histograms, and
the title metadata. The dict is npz-compatible: persist it with
``np.savez_compressed(path, **data)`` and reload with ``np.load(path)``.

`plot_background_diagnostics` reproduces the figure from any mapping with
those keys -- the dict above, or an ``NpzFile`` from ``np.load``. The data
is self-contained -- no FITS or wavelength map required at plot time.
"""

import contextlib
import os

import numpy as np
from astropy.io.fits import HDUList

from .filter import (
    compute_background,
    get_band_indices,
    sigma_clip_mask,
    subtract_background,
)
from .inputs import (
    mask_from_flags,
    wavelength_map_from_hdul,
)
from .io import fits_open


def _percentile_edges(values, n=200, frac_pad=0.05, q=(0.5, 99.5)):
    lo, hi = np.percentile(values, q)
    pad = frac_pad * (hi - lo)
    return np.linspace(lo - pad, hi + pad, n)


def extract_background_diagnostics(
    image_fits,
    n_contour=17 * 8,
    sigma=3.0,
    sc_ncontour=17 * 4,
    sc_maxiters=5,
    agg="median",
    n_wl_bins=200,
    n_val_bins=200,
):
    """
    Run the FLAGS + sigma-clip + contour-filter pipeline on an L2 FITS file
    and return all data needed to re-render the diagnostic figure as a dict
    of NumPy arrays.

    ``image_fits`` may be either an fsspec-supported path/URI (string) or an
    already-open ``astropy.io.fits.HDUList``. When an HDUList is given, it is
    used in place and not closed.

    ``n_contour`` may be either a positive integer (number of log-spaced
    bands, computed internally) or a 1-D array of pre-computed bin edges
    of length ``n_bands + 1``. The latter is useful when the caller wants
    to fix the bands across multiple files.

    The returned dict holds: per-band background and edges, post-filter band
    medians, 2-D (wavelength, pixel-value) histograms for before and after
    subtraction, 1-D pixel-value histograms (good pixels only), and the
    metadata strings used in the figure title. It is npz-compatible -- pass
    it through ``np.savez_compressed(path, **data)`` to persist, and
    ``np.load(path)`` to reload.
    """
    if isinstance(image_fits, HDUList):
        ctx = contextlib.nullcontext(image_fits)
        source_name = image_fits.filename() or "<HDUList>"
    else:
        ctx = fits_open(image_fits)
        source_name = image_fits

    with ctx as hdul:
        image = np.asarray(hdul["IMAGE"].data, dtype=float)
        flags = np.asarray(hdul["FLAGS"].data)
        flags_header = hdul["FLAGS"].header
        wl_map = wavelength_map_from_hdul(hdul)

    flags_mask = mask_from_flags(flags, header=flags_header, image=image)

    sc_mask = sigma_clip_mask(
        data=image,
        wl_array=wl_map,
        n_contour=sc_ncontour,
        sigma=sigma,
        maxiters=sc_maxiters,
        mask=flags_mask,
    )
    mask = ((flags_mask != 0) & (sc_mask != 0)).astype(np.int8)

    band_bg, edges = compute_background(
        data=image,
        wl_array=wl_map,
        n_contour=n_contour,
        mask=mask,
        agg=agg,
    )
    n_bands = edges.size - 1
    band_centers = np.sqrt(edges[:-1] * edges[1:])

    filtered = subtract_background(
        data=image, wl_array=wl_map, band_bg=band_bg, edges=edges,
    )

    mask_bool = mask.astype(bool)
    post_med = np.full(n_bands, np.nan)
    for i in range(n_bands):
        ndxs = get_band_indices(wl_map, edges, i)
        v = filtered[ndxs]
        v = v[mask_bool[ndxs] & np.isfinite(v)]
        if v.size:
            post_med[i] = np.median(v)

    good = mask_bool & np.isfinite(image) & np.isfinite(filtered)
    wl_good = wl_map[good]
    pre_good = image[good]
    post_good = filtered[good]

    x_edges = np.logspace(np.log10(edges[0]), np.log10(edges[-1]), n_wl_bins)
    y_edges_pre = _percentile_edges(pre_good, n=n_val_bins)
    y_edges_post = _percentile_edges(post_good, n=n_val_bins)

    H_pre, _, _ = np.histogram2d(wl_good, pre_good, bins=[x_edges, y_edges_pre])
    H_post, _, _ = np.histogram2d(wl_good, post_good, bins=[x_edges, y_edges_post])

    val_lo, val_hi = np.percentile(np.concatenate([pre_good, post_good]), [0.1, 99.9])
    hist_edges = np.linspace(val_lo, val_hi, n_val_bins)
    pre_hist, _ = np.histogram(pre_good, bins=hist_edges)
    post_hist, _ = np.histogram(post_good, bins=hist_edges)

    return dict(
        band_bg=band_bg,
        edges=edges,
        band_centers=band_centers,
        post_med=post_med,
        x_edges=x_edges,
        y_edges_pre=y_edges_pre,
        y_edges_post=y_edges_post,
        H_pre=H_pre,
        H_post=H_post,
        hist_edges=hist_edges,
        pre_hist=pre_hist,
        post_hist=post_hist,
        n_contour=np.int64(n_bands),
        sigma=np.float64(sigma),
        sc_ncontour=np.int64(sc_ncontour),
        agg=np.array(agg),
        source=np.array(os.path.basename(source_name)),
    )


def plot_background_diagnostics(data, output_png=None, show=False):
    """
    Re-render the diagnostic figure from the data produced by
    `extract_background_diagnostics`. ``data`` is any mapping with the keys
    that function returns -- the dict itself, or an ``NpzFile`` obtained
    from ``np.load``. Returns the matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    d = data

    band_bg = d["band_bg"]
    edges = d["edges"]
    band_centers = d["band_centers"]
    post_med = d["post_med"]
    x_edges = d["x_edges"]
    y_edges_pre = d["y_edges_pre"]
    y_edges_post = d["y_edges_post"]
    H_pre = d["H_pre"]
    H_post = d["H_post"]
    hist_edges = d["hist_edges"]
    pre_hist = d["pre_hist"]
    post_hist = d["post_hist"]
    n_contour = int(d["n_contour"])
    sigma = float(d["sigma"])
    sc_ncontour = int(d["sc_ncontour"])

    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

    ax_pre = fig.add_subplot(gs[0, 0])
    ax_post = fig.add_subplot(gs[0, 1])
    ax_bg = fig.add_subplot(gs[1, 0])
    ax_hist = fig.add_subplot(gs[1, 1])

    mesh0 = ax_pre.pcolormesh(
        x_edges, y_edges_pre, np.log10(H_pre.T + 1.0),
        cmap="magma", shading="flat",
    )
    ax_pre.set_xscale("log")
    ax_pre.plot(band_centers, band_bg, "o-", color="cyan", lw=1.5, ms=4,
                label="band background (subtracted)")
    for e in edges:
        ax_pre.axvline(e, color="white", lw=0.4, alpha=0.3)
    ax_pre.set_title("Before: pixel value vs. wavelength")
    ax_pre.set_xlabel("wavelength (um)")
    ax_pre.set_ylabel("pixel value (MJy/sr)")
    ax_pre.legend(loc="upper right", fontsize=9)
    fig.colorbar(mesh0, ax=ax_pre, label="log10(count + 1)")

    mesh1 = ax_post.pcolormesh(
        x_edges, y_edges_post, np.log10(H_post.T + 1.0),
        cmap="magma", shading="flat",
    )
    ax_post.set_xscale("log")
    ax_post.axhline(0.0, color="cyan", lw=1.0, alpha=0.8,
                    label="post-filter band median ~= 0")
    ax_post.plot(band_centers, post_med, "o", color="cyan", ms=3)
    for e in edges:
        ax_post.axvline(e, color="white", lw=0.4, alpha=0.3)
    ax_post.set_title("After: pixel value vs. wavelength")
    ax_post.set_xlabel("wavelength (um)")
    ax_post.legend(loc="upper right", fontsize=9)
    fig.colorbar(mesh1, ax=ax_post, label="log10(count + 1)")

    ax_bg.plot(band_centers, band_bg, "o-", color="C3")
    ax_bg.set_xscale("log")
    ax_bg.axhline(0.0, color="0.5", lw=0.7)
    for e in edges:
        ax_bg.axvline(e, color="0.85", lw=0.5, zorder=0)
    ax_bg.set_title(f"Per-band background ({n_contour} log-spaced bands)")
    ax_bg.set_xlabel("band centre wavelength (um)")
    ax_bg.set_ylabel("band mean (MJy/sr)")

    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    ax_hist.step(centers, pre_hist, where="mid", lw=1.5, color="C0", label="before")
    ax_hist.step(centers, post_hist, where="mid", lw=1.5, color="C3", label="after")
    ax_hist.axvline(0.0, color="0.5", lw=0.7)
    ax_hist.set_yscale("log")
    ax_hist.set_title("Pixel-value distribution (good pixels)")
    ax_hist.set_xlabel("pixel value (MJy/sr)")
    ax_hist.set_ylabel("count")
    ax_hist.legend()

    fig.suptitle(
        "SPHEREx LVF contour filter -- background extraction & subtraction "
        f"(FLAGS + {sigma:g}-sigma clip, n={sc_ncontour} bands)",
        fontsize=13,
    )

    if output_png is not None:
        fig.savefig(output_png, dpi=130)
    if show:
        plt.show()
    return fig
