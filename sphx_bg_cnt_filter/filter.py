"""
Standalone reproduction of the SPHEREx L4-GF map-maker LVF "contour filter".

The original implementation lives in:
  - py/SPHEREx_L4GF_map_maker/exposure.py:239
        Exposure._Exposure__apply_contour_filter
  - py/SPHEREx_L4GF_map_maker/chdef.py:120
        ChDef._ChDef__get_tab_def
  - py/SPHEREx_L4GF_map_maker/mask_tools.py:36
        get_contour_chdef

Algorithm summary (see mapmaker_technical_report.md, section 3.3):
  1. Divide the wavelength range covered by the detector pixels into
     `n_contour` log-spaced bins.
  2. For each bin, find the pixels whose per-pixel LVF wavelength falls in
     [wl_lo, wl_hi).
  3. Compute the masked nan-mean of the residual image inside that bin
     (masked pixels and pre-existing NaNs are excluded from the mean).
  4. Subtract that mean from every pixel in the bin. If the mean is itself
     NaN (entire bin masked or all-NaN), the bin is set to NaN.

The only piece of SPHEREx-specific information needed at runtime is the
per-pixel wavelength map. In the production pipeline this comes from
`MapMakerParams.get_wl_array(array, lvf_type='tabular')`, which evaluates
the tabular-bandpass LVF model on the (npix_x, npix_y) detector grid and
caches the result to a FITS file. For this standalone tool the user must
supply that array (e.g. as a separate FITS file or as an HDU named
``WAVELENGTH`` in the input FITS).
"""

import warnings

import numpy as np
from scipy.interpolate import CubicSpline


def build_log_bin_edges(wl_array, n_contour, tol=1e-5):
    """
    Build log-spaced wavelength bin edges spanning the detector wavelength
    range.

    Reproduces ``ChDef._ChDef__get_tab_edges`` (chdef.py:93). A small
    fractional excess (`tol`) is applied to the min and max so all pixels
    are included in some bin.

    Parameters
    ----------
    wl_array : ndarray
        Per-pixel wavelength map (any shape, finite values only).
    n_contour : int
        Number of log-spaced bins (== ``ndiv`` in the upstream code).
    tol : float, optional
        Fractional excess applied to ``min`` and ``max`` to ensure
        inclusion at the edges. Default ``1e-5``, matching upstream.

    Returns
    -------
    edges : ndarray, shape (n_contour + 1,)
        Log-spaced wavelength edges.
    """
    if n_contour <= 0:
        raise ValueError("n_contour must be a positive integer")
    finite = np.isfinite(wl_array)
    if not finite.any():
        raise ValueError("wavelength array has no finite values")
    wl_min = (1.0 - tol) * np.min(wl_array[finite])
    wl_max = (1.0 + tol) * np.max(wl_array[finite])
    if wl_min <= 0:
        raise ValueError(
            "wavelength array must be strictly positive for log binning"
        )
    return np.logspace(
        np.log10(wl_min), np.log10(wl_max), num=n_contour + 1
    )


def get_band_indices(wl_array, edges, band):
    """
    Return the pixel indices of a single wavelength band.

    Reproduces ``ChDef._ChDef__get_tab_def`` (chdef.py:120) — selection is
    half-open ``[edges[band], edges[band + 1])``.

    Parameters
    ----------
    wl_array : ndarray
        Per-pixel wavelength map.
    edges : ndarray
        Output of :func:`build_log_bin_edges`.
    band : int
        0-indexed band.

    Returns
    -------
    ndxs : tuple of ndarray
        Indices into ``wl_array`` (output of ``np.where``).
    """
    wl_lo = edges[band]
    wl_hi = edges[band + 1]
    return np.where((wl_array >= wl_lo) & (wl_array < wl_hi))


_AGG_FUNCS = {"mean": np.nanmean, "median": np.nanmedian}


def compute_background(data, wl_array, n_contour, mask=None, agg="mean"):
    """
    Compute the 1-D per-band background of an LVF detector image.

    This is the first half of the upstream ``__apply_contour_filter``
    step (exposure.py:239): for each of ``n_contour`` log-spaced
    wavelength bands, aggregate the pixel values inside the band into a
    single number. The result is a 1-D array of length ``n_contour`` that
    can be subtracted via :func:`subtract_background`.

    Parameters
    ----------
    data : ndarray
        2-D detector image.
    wl_array : ndarray
        Per-pixel wavelength map, same shape as ``data``. Strictly
        positive (required for log binning).
    n_contour : int or 1-D array-like
        Either the number of log-spaced wavelength bands (positive
        integer; edges are then built via :func:`build_log_bin_edges`),
        or a precomputed 1-D array of bin edges of length
        ``n_bands + 1``. When edges are supplied, they are used as-is
        and no log spacing is imposed.
    mask : ndarray or None, optional
        ``1`` = good, ``0`` = bad. Bad pixels are excluded from the
        per-band aggregate (along with pre-existing NaNs in ``data``).
    agg : {'mean', 'median'}, optional
        Per-band aggregation. ``'mean'`` (default) reproduces upstream
        ``np.nanmean``; ``'median'`` substitutes ``np.nanmedian``
        (deviates from upstream — see :func:`contour_filter`).

    Returns
    -------
    band_bg : ndarray, shape (n_bands,)
        Per-band background level. Bands that are entirely masked or
        all-NaN come back as ``NaN`` and are treated as a "filter
        failure" by :func:`subtract_background` (the band is set to NaN
        in the subtracted image, matching exposure.py:259).
    edges : ndarray, shape (n_bands + 1,)
        Wavelength edges defining the bands (the input edges if an
        array was passed, else the log-spaced edges built from the
        scalar count).
    """
    if data.shape != wl_array.shape:
        raise ValueError(
            "data shape %s does not match wl_array shape %s"
            % (data.shape, wl_array.shape)
        )
    if mask is not None and mask.shape != data.shape:
        raise ValueError(
            "mask shape %s does not match data shape %s"
            % (mask.shape, data.shape)
        )
    try:
        agg_func = _AGG_FUNCS[agg]
    except KeyError:
        raise ValueError(
            "agg must be one of %s, got %r" % (sorted(_AGG_FUNCS), agg)
        )

    # Compute bin edges in float64 to match the upstream pipeline, where
    # `MapMakerParams.get_wl_array` returns a float64 array. Loading from
    # a float32 FITS would otherwise shift a handful of edge pixels into
    # adjacent bands.
    wl64 = np.asarray(wl_array, dtype=np.float64)
    work = np.asarray(data, dtype=float)

    if mask is not None:
        mask_f = np.where(np.asarray(mask) == 0, np.nan, 1.0)
        masked_data = work * mask_f
    else:
        masked_data = work

    n_contour_arr = np.asarray(n_contour)
    if n_contour_arr.ndim == 0:
        edges = build_log_bin_edges(wl64, int(n_contour_arr))
    elif n_contour_arr.ndim == 1:
        if n_contour_arr.size < 2:
            raise ValueError(
                "n_contour as edges must have at least 2 entries, got %d"
                % n_contour_arr.size
            )
        edges = np.asarray(n_contour_arr, dtype=np.float64)
    else:
        raise ValueError(
            "n_contour must be a scalar or 1-D array, got ndim=%d"
            % n_contour_arr.ndim
        )
    n_bands = edges.size - 1
    band_bg = np.full(n_bands, np.nan, dtype=float)

    for i in range(n_bands):
        ndxs = get_band_indices(wl64, edges, i)
        if len(ndxs[0]) == 0:
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            with np.errstate(all="ignore"):
                band_bg[i] = agg_func(masked_data[ndxs])

    return band_bg, edges


def compute_background_chunked(
    data,
    wl_array,
    n_contour,
    n_chunks=6,
    quantile=0.25,
    chunk_axis=1,
    mask=None,
    agg="mean",
):
    """
    Compute the 1-D per-band background as a quantile across spatial chunks.

    Splits the detector along ``chunk_axis`` (default: numpy axis 1,
    i.e. NAXIS1, the cross-dispersion direction for SPHEREx LVF) into
    ``n_chunks`` near-equal slabs, runs :func:`compute_background`
    independently on each slab on a *shared* band-edge grid built from
    the full image, then collapses the (n_chunks, n_bands) stack into a
    final 1-D profile by taking ``np.nanquantile(..., quantile, axis=0)``.

    The shared edge grid matters: per-chunk independent edges would
    give different wavelength binning per chunk and the across-chunk
    quantile would mix bands. Edges are always built from the full
    ``wl_array``.

    Parameters
    ----------
    data, wl_array, n_contour, mask, agg
        See :func:`compute_background`.
    n_chunks : int, optional
        Number of spatial chunks along ``chunk_axis``. Default ``6``.
        Pass ``1`` to recover the global :func:`compute_background`
        behaviour (the only chunk spans the full image).
    quantile : float, optional
        Quantile in ``[0, 1]`` taken across chunks to form the final
        per-band background. Default ``0.25`` — the lower quartile,
        which biases toward the cleaner (less-source-contaminated)
        slabs.
    chunk_axis : int, optional
        Numpy axis along which to split. Default ``1`` (NAXIS1, the
        cross-dispersion axis for SPHEREx LVF — each chunk still spans
        the full wavelength range).

    Returns
    -------
    band_bg : ndarray, shape (n_bands,)
        Final per-band background = ``nanquantile`` across chunks.
    edges : ndarray, shape (n_bands + 1,)
        Wavelength edges (built once from the full ``wl_array``).
    chunk_profiles : ndarray, shape (n_chunks, n_bands)
        Per-chunk 1-D backgrounds, in chunk order along ``chunk_axis``.
    chunk_slices : list of (int, int)
        ``(start, stop)`` index range for each chunk along
        ``chunk_axis`` (Python half-open).
    """
    if n_chunks < 1:
        raise ValueError("n_chunks must be >= 1, got %d" % n_chunks)
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(
            "quantile must be in [0, 1], got %r" % (quantile,)
        )
    if chunk_axis < 0 or chunk_axis >= data.ndim:
        raise ValueError(
            "chunk_axis %d out of range for ndim=%d"
            % (chunk_axis, data.ndim)
        )

    # Build shared edges once from the full image. Reusing
    # `compute_background` with n_chunks=1 logic would re-derive edges
    # per chunk, which we don't want.
    n_contour_arr = np.asarray(n_contour)
    if n_contour_arr.ndim == 0:
        edges = build_log_bin_edges(
            np.asarray(wl_array, dtype=np.float64), int(n_contour_arr)
        )
    else:
        edges = np.asarray(n_contour_arr, dtype=np.float64)

    width = data.shape[chunk_axis]
    chunk_idx_arrays = np.array_split(np.arange(width), n_chunks)
    chunk_slices = [
        (int(idx[0]), int(idx[-1]) + 1)
        for idx in chunk_idx_arrays
        if idx.size > 0
    ]
    n_chunks_eff = len(chunk_slices)
    n_bands = edges.size - 1
    chunk_profiles = np.full((n_chunks_eff, n_bands), np.nan, dtype=float)

    for i, (lo, hi) in enumerate(chunk_slices):
        sl = [slice(None)] * data.ndim
        sl[chunk_axis] = slice(lo, hi)
        sl = tuple(sl)
        m_slice = None if mask is None else mask[sl]
        profile_i, _ = compute_background(
            data[sl], wl_array[sl], edges, mask=m_slice, agg=agg,
        )
        chunk_profiles[i] = profile_i

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        band_bg = np.nanquantile(chunk_profiles, quantile, axis=0)

    return band_bg, edges, chunk_profiles, chunk_slices


def subtract_background(data, wl_array, band_bg, edges, method="spline"):
    """
    Subtract a per-band background from a 2-D image.

    Companion to :func:`compute_background`. Two subtraction modes:

    * ``method='spline'`` (default): fit a natural cubic spline
      through ``(log10(geometric band center), band_bg)`` and subtract
      its per-pixel evaluation at each pixel's wavelength. Bands with
      a NaN ``band_bg`` are dropped from the knot set; pixels with
      NaN wavelength stay NaN. Extrapolation outside the non-NaN knot
      range is linear (the natural-BC default).
    * ``method='piecewise'``: subtract the per-band constant from
      every pixel in that band, matching the upstream behaviour where
      ``image.data[ndxs] -= band_bg``. Bands with a NaN ``band_bg``
      are blanked to NaN in the output (exposure.py:259).

    Parameters
    ----------
    data : ndarray
        2-D detector image. Not modified; a new float array is returned.
    wl_array : ndarray
        Per-pixel wavelength map, same shape as ``data``.
    band_bg : ndarray, shape (n_contour,)
        Per-band background level, e.g. from :func:`compute_background`.
    edges : ndarray, shape (n_contour + 1,)
        Log-spaced wavelength edges, e.g. from :func:`compute_background`
        or :func:`build_log_bin_edges`.
    method : {'piecewise', 'spline'}, optional
        Subtraction mode. See above.

    Returns
    -------
    filtered : ndarray
        Background-subtracted image (float), same shape as ``data``.
    """
    if data.shape != wl_array.shape:
        raise ValueError(
            "data shape %s does not match wl_array shape %s"
            % (data.shape, wl_array.shape)
        )
    band_bg = np.asarray(band_bg, dtype=float)
    edges = np.asarray(edges, dtype=np.float64)
    if band_bg.ndim != 1:
        raise ValueError("band_bg must be 1-D, got shape %s" % (band_bg.shape,))
    if edges.shape != (band_bg.size + 1,):
        raise ValueError(
            "edges shape %s incompatible with band_bg of length %d "
            "(expected (%d,))"
            % (edges.shape, band_bg.size, band_bg.size + 1)
        )
    if method not in ("piecewise", "spline"):
        raise ValueError(
            "method must be 'piecewise' or 'spline', got %r" % method
        )

    wl64 = np.asarray(wl_array, dtype=np.float64)

    if method == "spline":
        good = np.isfinite(band_bg)
        if good.sum() < 2:
            raise ValueError(
                "spline subtraction needs at least 2 finite bands, got %d"
                % int(good.sum())
            )
        knot_x = np.log10(np.sqrt(edges[:-1] * edges[1:]))[good]
        spline = CubicSpline(
            knot_x, band_bg[good], bc_type="natural", extrapolate=True,
        )
        with np.errstate(invalid="ignore"):
            bg_map = spline(np.log10(wl64))
        return np.asarray(data, dtype=float) - bg_map

    out = np.array(data, dtype=float, copy=True)
    for i in range(band_bg.size):
        ndxs = get_band_indices(wl64, edges, i)
        if len(ndxs[0]) == 0:
            continue
        bg = band_bg[i]
        if np.isnan(bg):
            out[ndxs] = np.nan
        else:
            out[ndxs] -= bg

    return out


def contour_filter(
    data,
    wl_array,
    n_contour,
    mask=None,
    agg="mean",
    method="spline",
    n_chunks=6,
    quantile=0.25,
    chunk_axis=1,
):
    """
    Apply the LVF contour filter to a 2-D image.

    Reproduces ``Exposure._Exposure__apply_contour_filter``
    (exposure.py:239). Thin convenience wrapper around
    :func:`compute_background` followed by :func:`subtract_background`;
    use the two-step form directly when you want the per-band
    background as a 1-D array (e.g. for plotting or further analysis).

    Parameters
    ----------
    data : ndarray
        2-D detector image. Modified out-of-place; a new array is
        returned.
    wl_array : ndarray
        Per-pixel wavelength map, same shape as ``data``. Each entry is
        the central LVF wavelength for that pixel (units arbitrary, but
        must be strictly positive for log binning).
    n_contour : int
        Number of log-spaced wavelength bands. The upstream
        ``FiltParams.nContour`` is the same parameter; the original code
        skips this step when ``nContour == 0`` (filtparams.py:107). Here a
        non-positive value raises ``ValueError`` — call sites should
        guard accordingly.
    mask : ndarray or None, optional
        Pixel mask, same shape as ``data``. Convention matches the
        upstream ``PixelMask``: ``1`` = good, ``0`` = bad. Bad pixels are
        excluded from the per-band statistic. Pre-existing NaNs in
        ``data`` are also excluded. If ``None``, only NaNs are excluded.
    agg : {'mean', 'median'}, optional
        Per-band aggregation. ``'mean'`` (default) reproduces upstream
        ``np.nanmean(d[ndxs])`` exactly. ``'median'`` substitutes
        ``np.nanmedian`` — useful when the band still contains
        unmasked outliers, but **deviates from upstream** and the
        post-filter band *mean* will no longer be ~0 (the band
        *median* will).
    method : {'spline', 'piecewise'}, optional
        Subtraction mode. ``'spline'`` (default) fits a natural cubic
        spline through the per-band values in ``log10(λ)`` and
        subtracts its per-pixel evaluation; the post-filter band mean
        is no longer exactly zero but the residual is smooth across
        band boundaries. ``'piecewise'`` reproduces upstream — a
        single constant per band, with exactly-zero per-band means.
    n_chunks, quantile, chunk_axis
        See :func:`compute_background_chunked`. With the default
        ``n_chunks=6, quantile=0.25``, the per-band background is the
        25th percentile across 6 cross-dispersion slabs — biased toward
        the cleaner slabs and so more robust to source contamination
        than the global mean. Pass ``n_chunks=1`` to disable chunking
        and recover :func:`compute_background`.

    Returns
    -------
    filtered : ndarray
        The contour-filtered image, same shape and dtype-family as
        ``data`` (always float).

    Notes
    -----
    With ``method='spline'`` (default), NaN bands are dropped from the
    spline's knot set. With ``method='piecewise'``, bands whose
    aggregate is NaN are set to NaN in the output, matching the
    upstream "filter failure" branch (exposure.py:259).

    The aggregate is subtracted from *every* pixel in the band,
    including masked ones — masking only affects the aggregate
    computation, not which pixels receive the subtraction. This
    matches the upstream behaviour where the subtraction is applied to
    ``image.data[ndxs]`` rather than the mask-multiplied copy ``d``.
    """
    if n_chunks > 1:
        band_bg, edges, _, _ = compute_background_chunked(
            data, wl_array, n_contour,
            n_chunks=n_chunks, quantile=quantile, chunk_axis=chunk_axis,
            mask=mask, agg=agg,
        )
    else:
        band_bg, edges = compute_background(
            data, wl_array, n_contour, mask=mask, agg=agg,
        )
    return subtract_background(data, wl_array, band_bg, edges, method=method)


def sigma_clip_mask(
    data,
    wl_array=None,
    n_contour=None,
    sigma=3.0,
    maxiters=5,
    mask=None,
):
    """
    Build a 1=keep / 0=clipped pixel mask via sigma-clipping, optionally
    per log-spaced wavelength band.

    Reproduces ``PixelMask._PixelMask__get_sigmaclipmask``
    (``pixelmask.py:105`` in ``SPHEREx_L4GF_map_maker``). In the upstream
    pipeline, sigma-clipping happens at *mask construction time* — well
    before ``__apply_contour_filter`` runs — and produces a 1/0 mask
    that is multiplied into the pixel mask. ``contour_filter`` itself
    does plain ``np.nanmean`` and never clips. The result of this
    function is suitable for AND-combining with a flags mask and
    passing to :func:`contour_filter` via ``mask=``.

    Parameters
    ----------
    data : ndarray
        Image to clip.
    wl_array : ndarray or None
        Per-pixel wavelength map. Required when ``n_contour`` is set.
    n_contour : int or None, optional
        Number of log-spaced wavelength bands within which to clip
        independently. ``None`` or ``0`` -> clip the whole image at
        once. The upstream default in ``SigmaClipParams`` is ``2048``
        (much finer than ``FiltParams.nContour=17``: the goal is
        rejecting bright pixels, not estimating a band-mean
        background).
    sigma : float, optional
        Sigma threshold passed to ``astropy.stats.sigma_clip``. Default
        ``3.0``.
    maxiters : int, optional
        Iteration cap for ``astropy.stats.sigma_clip``. Default ``5``,
        matching both the astropy default and the upstream behaviour
        (which relies on the astropy default).
    mask : ndarray or None, optional
        Existing 1=good / 0=bad mask. Pixels marked bad here are
        treated as NaN for the per-band statistics. They appear as
        ``1`` in the output (matching upstream, where pre-masked pixels
        keep value ``1`` in ``sigmaclipmask`` and are then ANDed out by
        the rest of the mask chain).

    Returns
    -------
    out : ndarray, dtype=int8
        ``1`` for pixels that survived sigma-clip (or were already
        masked / NaN), ``0`` for pixels rejected by sigma-clip.

    Notes
    -----
    Adds a runtime dependency on ``astropy.stats.sigma_clip`` (already
    pulled in via ``astropy.io.fits``).
    """
    from astropy.stats import sigma_clip as _sigma_clip

    data = np.asarray(data)
    work = np.array(data, dtype=float, copy=True)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != data.shape:
            raise ValueError(
                "mask shape %s does not match data shape %s"
                % (mask.shape, data.shape)
            )
        work[mask == 0] = np.nan

    out = np.ones(data.shape, dtype=np.int8)

    def _clip_into_idxs(idxs):
        if idxs[0].size == 0:
            return
        vals = work[idxs]
        finite = np.isfinite(vals)
        if not finite.any():
            return
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            res = _sigma_clip(
                vals[finite], sigma=sigma, maxiters=maxiters,
            )
        finite_idxs = tuple(a[finite] for a in idxs)
        out[finite_idxs] = (~np.ma.getmaskarray(res)).astype(np.int8)

    if not n_contour:
        _clip_into_idxs(np.where(np.ones(data.shape, dtype=bool)))
        return out

    if wl_array is None:
        raise ValueError("wl_array is required when n_contour > 0")
    wl_array = np.asarray(wl_array)
    if wl_array.shape != data.shape:
        raise ValueError(
            "wl_array shape %s does not match data shape %s"
            % (wl_array.shape, data.shape)
        )
    edges = build_log_bin_edges(np.asarray(wl_array, dtype=np.float64), n_contour)
    for i in range(n_contour):
        _clip_into_idxs(get_band_indices(wl_array, edges, i))

    return out
