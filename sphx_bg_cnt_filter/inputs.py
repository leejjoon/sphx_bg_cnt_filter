"""
Helpers for building inputs to the LVF contour filter from SPHEREx L2
FITS data.

The production map-maker pipeline supplies these via
``MapMakerParams.get_wl_array`` and the ``PixelMask`` chain. This module
provides standalone replacements suitable for quick reductions and
testing:

  - :func:`wavelength_map_from_anchors` builds the per-pixel wavelength
    map by bilinear interpolation of the L2 ``WCS-WAVE`` anchor grid.
  - :func:`mask_from_flags` builds a 1=good/0=bad pixel mask from the
    SSDC L2 ``FLAGS`` bitmask.
"""

import numpy as np


def wavelength_map_from_anchors(x_anchors, y_anchors, wl_anchors, nx, ny):
    """
    Interpolate an SSDC L2 ``WCS-WAVE`` anchor grid onto the detector
    pixel grid.

    The L2 product encodes the wavelength solution as a sparse
    ``(Ny, Nx)`` anchor table rather than a direct 2-D image. This
    function produces the per-pixel wavelength array expected by
    :func:`contour_filter` via bilinear interpolation between anchors
    (NumPy ``np.interp`` along each axis in turn), with the anchor
    coordinates allowed to be monotone but non-uniform.

    Parameters
    ----------
    x_anchors : (Nx,) array_like
        Anchor X pixel positions (1-indexed, as stored in WCS-WAVE).
    y_anchors : (Ny,) array_like
        Anchor Y pixel positions (1-indexed).
    wl_anchors : (Ny, Nx) array_like
        Anchor wavelength values, e.g. ``record["VALUES"][..., 0]`` for
        central wavelength or ``record["VALUES"][..., 1]`` for
        bandwidth.
    nx, ny : int
        Output grid size in pixels (typically the IMAGE shape).

    Returns
    -------
    out : (ny, nx) ndarray of float
        Values at integer pixel positions ``1..nx`` along x and
        ``1..ny`` along y.
    """
    x_anchors = np.asarray(x_anchors)
    y_anchors = np.asarray(y_anchors)
    vals = np.asarray(wl_anchors, dtype=float)
    if vals.shape != (y_anchors.size, x_anchors.size):
        raise ValueError(
            "wl_anchors shape %s does not match (len(y_anchors), "
            "len(x_anchors)) = (%d, %d)"
            % (vals.shape, y_anchors.size, x_anchors.size)
        )

    x_out = np.arange(1, nx + 1)
    inter_x = np.empty((vals.shape[0], nx), dtype=float)
    for j in range(vals.shape[0]):
        inter_x[j, :] = np.interp(x_out, x_anchors, vals[j, :])

    y_out = np.arange(1, ny + 1)
    out = np.empty((ny, nx), dtype=float)
    for i in range(nx):
        out[:, i] = np.interp(y_out, y_anchors, inter_x[:, i])
    return out


def mask_from_flags(flags, header=None, bad_bits=None,
                    exclude=("MP_SOURCE",), image=None):
    """
    Build a 1=good / 0=bad pixel mask from an SSDC L2 ``FLAGS`` bitmask.

    Bit positions to treat as bad are taken from ``bad_bits`` (explicit
    list) or, if not given, from the ``MP_*`` keywords in ``header``.
    ``MP_SOURCE`` (the "pixel contains a source" flag) is excluded by
    default since it is not a data-quality flag.

    Parameters
    ----------
    flags : ndarray of integer
        FLAGS bitmask array.
    header : Mapping or None, optional
        FITS header (or any key→value mapping) whose ``MP_*`` keywords
        give bit positions. Required when ``bad_bits`` is not given.
    bad_bits : iterable of int or None, optional
        Explicit list of bit positions to mark bad. Overrides
        ``header`` when given.
    exclude : iterable of str, optional
        ``MP_*`` keywords to skip when reading bit definitions from
        ``header``. Ignored when ``bad_bits`` is given. Default
        ``("MP_SOURCE",)``.
    image : ndarray or None, optional
        If given (and floating-point), pixels with non-finite values in
        ``image`` are additionally marked bad in the output mask.

    Returns
    -------
    mask : ndarray, dtype=int8
        ``1`` for good pixels, ``0`` for bad. Same shape as ``flags``.
    """
    flags = np.asarray(flags)
    if not np.issubdtype(flags.dtype, np.integer):
        raise ValueError(
            "flags must be an integer array, got dtype %s" % flags.dtype
        )

    if bad_bits is None:
        if header is None:
            raise ValueError(
                "either bad_bits or header must be provided"
            )
        exclude_set = {str(k).upper() for k in exclude}
        bits = []
        for key, val in header.items():
            key_u = str(key).upper()
            if not key_u.startswith("MP_") or key_u in exclude_set:
                continue
            try:
                b = int(val)
            except (TypeError, ValueError):
                continue
            if 0 <= b <= 62:
                bits.append(b)
        bad_bits = bits

    bad_bits_mask = np.int64(0)
    for b in bad_bits:
        bad_bits_mask |= np.int64(1) << int(b)

    flags64 = flags.astype(np.int64, copy=False)
    mask = ((flags64 & bad_bits_mask) == 0).astype(np.int8)

    if image is not None:
        image = np.asarray(image)
        if image.shape != mask.shape:
            raise ValueError(
                "image shape %s does not match flags shape %s"
                % (image.shape, mask.shape)
            )
        if np.issubdtype(image.dtype, np.floating):
            mask[~np.isfinite(image)] = 0

    return mask
