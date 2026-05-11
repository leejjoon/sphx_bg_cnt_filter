"""
Command-line entry point for the SPHEREx LVF contour filter.

Usage
-----
    sphx-cnt-filter INPUT.fits [-w WAVELENGTH.fits] [-m MASK.fits] \\
        [-n N_CONTOUR] [-o OUTPUT.fits] [--data-ext EXT] \\
        [--wl-ext EXT] [--mask-ext EXT] [--flags-ext EXT] \\
        [--no-flags-mask] \\
        [--sigma-clip SIGMA --sigma-clip-n N --sigma-clip-iters K]

Default mask behaviour
----------------------
If the input FITS contains an HDU named ``FLAGS`` (the SSDC L2 convention
for SPHEREx), the CLI builds a 1=good / 0=bad mask from it by reading the
``MP_*`` bit-position keywords in the FLAGS header and OR-ing every bit
**except** ``MP_SOURCE`` (which flags "pixel contains a source", not bad
data). NaN data pixels are also marked bad.

If ``-m`` is given, the external mask is **AND-combined** with the
FLAGS-derived mask: a pixel is good only if marked good in both.

Pass ``--no-flags-mask`` to disable the FLAGS-derived default and use
only ``-m`` (or no mask at all).

If ``--sigma-clip`` is given, a per-band sigma-clip mask is built from
the data and AND-combined into the mask above. This reproduces the
upstream ``PixelMask.__get_sigmaclipmask`` step (``pixelmask.py:105``);
the contour-filter mean itself is still a plain ``nanmean``.
"""

import argparse
import os
import sys

import numpy as np
from astropy.io import fits

from .filter import (
    compute_background,
    compute_background_chunked,
    sigma_clip_mask,
    subtract_background,
)
from .io import fits_open

# Bit position for MP_SOURCE in SSDC FLAGS. We exclude this bit from the
# default bad-pixel mask because "pixel contains a source" is not a
# data-quality flag. The actual bit number is read from the FLAGS header
# at runtime (`MP_SOURCE` keyword); this name is the lookup key.
_SOURCE_FLAG_KEY = "MP_SOURCE"


def _load_array(path, ext):
    """Read a FITS HDU and return its data as a numpy array."""
    with fits_open(path) as hdul:
        try:
            hdu = hdul[ext]
        except (KeyError, IndexError) as exc:
            raise SystemExit(
                "could not find HDU %r in %s: %s" % (ext, path, exc)
            )
        if hdu.data is None:
            raise SystemExit("HDU %r in %s has no data" % (ext, path))
        return np.asarray(hdu.data)


def _resolve_ext(arg):
    """Allow integer-style ext args from the CLI."""
    if arg is None:
        return None
    try:
        return int(arg)
    except (TypeError, ValueError):
        return arg


def _has_hdu(path, name):
    name = name.upper()
    with fits_open(path) as hdul:
        return any((hdu.name or "").upper() == name for hdu in hdul)


def _flags_mask_from_input(path, flags_ext, image):
    """
    Build a 1=good/0=bad mask from a SPHEREx-style FLAGS HDU.

    The bad-bits set is read from the FLAGS header itself: every keyword
    starting with ``MP_`` whose value is an integer bit position is
    OR-ed in, *except* ``MP_SOURCE``. Pixels that are NaN in ``image``
    are also marked bad.

    Returns ``None`` if the FLAGS HDU is missing, has no recognisable
    ``MP_*`` keys, or has the wrong shape — in those cases the CLI
    falls back to "no default mask".
    """
    try:
        with fits_open(path) as hdul:
            try:
                hdu = hdul[flags_ext]
            except (KeyError, IndexError):
                return None, None
            flags = np.asarray(hdu.data) if hdu.data is not None else None
            header = hdu.header
    except (OSError, ValueError):
        return None, None

    if flags is None or flags.shape != image.shape:
        return None, None

    bit_defs = {}
    for key, val in header.items():
        if not key.startswith("MP_"):
            continue
        try:
            bit = int(val)
        except (TypeError, ValueError):
            continue
        if bit < 0 or bit > 62:
            continue
        bit_defs[key] = bit

    if not bit_defs:
        return None, None

    bad_bits_mask = np.int64(0)
    for key, bit in bit_defs.items():
        if key == _SOURCE_FLAG_KEY:
            continue
        bad_bits_mask |= np.int64(1) << bit

    if bad_bits_mask == 0:
        return None, bit_defs

    flags64 = flags.astype(np.int64, copy=False)
    mask = ((flags64 & bad_bits_mask) == 0).astype(np.int8)
    if np.issubdtype(image.dtype, np.floating):
        mask[~np.isfinite(image)] = 0
    return mask, bit_defs


def build_parser():
    p = argparse.ArgumentParser(
        prog="sphx-cnt-filter",
        description=(
            "Apply the SPHEREx LVF contour filter to a detector image. "
            "Reproduces the per-band mean subtraction implemented in "
            "Exposure.__apply_contour_filter."
        ),
    )
    p.add_argument(
        "input",
        help="Input FITS file containing the detector image.",
    )
    p.add_argument(
        "-w", "--wavelength",
        help=(
            "FITS file with the per-pixel wavelength map "
            "(same shape as the input image). If omitted, the input "
            "FITS is searched for an HDU named WAVELENGTH."
        ),
    )
    p.add_argument(
        "-m", "--mask",
        help=(
            "Optional pixel mask FITS file. Convention: 1 = good, "
            "0 = bad. Same shape as the input image. AND-combined with "
            "the FLAGS-derived default mask unless --no-flags-mask is "
            "given."
        ),
    )
    p.add_argument(
        "-n", "--n-contour", type=int, default=17,
        help=(
            "Number of log-spaced wavelength bands (matches "
            "FiltParams.nContour). Default: 17."
        ),
    )
    p.add_argument(
        "--agg", choices=("mean", "median"), default="mean",
        help=(
            "Per-band aggregation. 'mean' (default) reproduces "
            "upstream np.nanmean. 'median' substitutes np.nanmedian "
            "(deviates from upstream)."
        ),
    )
    p.add_argument(
        "--method", choices=("spline", "piecewise"), default="spline",
        help=(
            "Background subtraction mode. 'spline' (default) fits a "
            "natural cubic spline through (log10(geometric band "
            "center), band background) and subtracts the per-pixel "
            "spline evaluation; smoother across band boundaries. "
            "'piecewise' subtracts a single constant per band "
            "(matches upstream; per-band means are exactly zero)."
        ),
    )
    p.add_argument(
        "--n-chunks", type=int, default=6, metavar="N",
        help=(
            "Split the image into N spatial chunks along --chunk-axis "
            "and take the quantile across per-chunk per-band profiles. "
            "Default 6. Pass 1 to disable chunking (single global "
            "profile). When N > 1, the per-chunk profiles are saved "
            "next to the output as <output_stem>.bgchunks.npz."
        ),
    )
    p.add_argument(
        "--quantile", type=float, default=0.25, metavar="Q",
        help=(
            "Quantile in [0,1] taken across chunks to form the final "
            "per-band background. Default 0.25 (lower quartile), "
            "biasing toward cleaner slabs."
        ),
    )
    p.add_argument(
        "--chunk-axis", type=int, default=1, metavar="AXIS",
        help=(
            "Numpy axis along which to split (0 = NAXIS2, 1 = NAXIS1). "
            "Default 1 = NAXIS1, the cross-dispersion axis for SPHEREx "
            "LVF (each chunk spans the full wavelength range)."
        ),
    )
    p.add_argument(
        "-o", "--output",
        help=(
            "Output FITS path. Default: <input>.cntfilt.fits next to "
            "the input file."
        ),
    )
    p.add_argument(
        "--data-ext", default="0",
        help="HDU name or index for the input image (default: 0).",
    )
    p.add_argument(
        "--wl-ext", default="0",
        help=(
            "HDU name or index for the wavelength map. Default: 0 if "
            "loaded from a separate file, WAVELENGTH if loaded from the "
            "input FITS."
        ),
    )
    p.add_argument(
        "--mask-ext", default="0",
        help="HDU name or index for the mask map (default: 0).",
    )
    p.add_argument(
        "--flags-ext", default="FLAGS",
        help=(
            "HDU name (or index) of the FLAGS extension to use for the "
            "default mask. Default: FLAGS."
        ),
    )
    p.add_argument(
        "--no-flags-mask", action="store_true",
        help=(
            "Disable the default FLAGS-derived mask. Only the "
            "external -m mask (if any) will be used."
        ),
    )
    p.add_argument(
        "--sigma-clip", type=float, default=None, metavar="SIGMA",
        help=(
            "If set, also AND-in a per-band sigma-clip mask with this "
            "threshold. Reproduces the upstream PixelMask sigma-clip "
            "step (pixelmask.py:105). The contour-filter mean itself "
            "is still a plain nanmean — sigma-clipping affects only "
            "which pixels enter the mean. Default: disabled."
        ),
    )
    p.add_argument(
        "--sigma-clip-n", type=int, default=2048, metavar="N",
        help=(
            "Number of log-spaced wavelength bands for the sigma-clip "
            "step (independent of -n). 0 = clip the whole image. "
            "Default 2048, matching SigmaClipParams in upstream."
        ),
    )
    p.add_argument(
        "--sigma-clip-iters", type=int, default=5, metavar="K",
        help=(
            "Iterations for astropy.stats.sigma_clip. Default 5, "
            "matching the astropy default and upstream."
        ),
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite the output file if it exists.",
    )
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.n_contour <= 0:
        print(
            "n_contour must be positive (a value of 0 is a no-op in the "
            "upstream pipeline; nothing to do)",
            file=sys.stderr,
        )
        return 1
    if args.n_chunks < 1:
        print("--n-chunks must be >= 1", file=sys.stderr)
        return 1
    if not (0.0 <= args.quantile <= 1.0):
        print("--quantile must be in [0, 1]", file=sys.stderr)
        return 1

    data_ext = _resolve_ext(args.data_ext)
    mask_ext = _resolve_ext(args.mask_ext)
    flags_ext = _resolve_ext(args.flags_ext)

    data = _load_array(args.input, data_ext)
    if data.ndim != 2:
        print(
            "expected a 2-D image in %s[%r] but got shape %s"
            % (args.input, data_ext, data.shape),
            file=sys.stderr,
        )
        return 1

    if args.wavelength:
        wl_ext = _resolve_ext(args.wl_ext)
        wl_array = _load_array(args.wavelength, wl_ext)
    elif _has_hdu(args.input, "WAVELENGTH"):
        wl_array = _load_array(args.input, "WAVELENGTH")
    else:
        print(
            "no wavelength map provided: pass --wavelength or include a "
            "WAVELENGTH HDU in the input FITS",
            file=sys.stderr,
        )
        return 1

    if wl_array.shape != data.shape:
        print(
            "wavelength map shape %s does not match image shape %s"
            % (wl_array.shape, data.shape),
            file=sys.stderr,
        )
        return 1

    flags_mask = None
    flags_used = "no"
    if not args.no_flags_mask:
        flags_mask, bit_defs = _flags_mask_from_input(
            args.input, flags_ext, data,
        )
        if flags_mask is not None:
            n_good = int(flags_mask.sum())
            included = sorted(
                k for k in bit_defs if k != _SOURCE_FLAG_KEY
            )
            print(
                "FLAGS-derived mask from %s[%s]: %d/%d good pixels "
                "(%.1f%%); excluded MP_SOURCE; bad-bits OR'd: %s"
                % (
                    args.input, args.flags_ext, n_good, flags_mask.size,
                    100.0 * n_good / flags_mask.size,
                    ", ".join(included),
                )
            )
            flags_used = "yes"

    ext_mask = None
    if args.mask:
        ext_mask = _load_array(args.mask, mask_ext)
        if ext_mask.shape != data.shape:
            print(
                "mask shape %s does not match image shape %s"
                % (ext_mask.shape, data.shape),
                file=sys.stderr,
            )
            return 1

    if flags_mask is not None and ext_mask is not None:
        mask = (
            (np.asarray(flags_mask) != 0) & (np.asarray(ext_mask) != 0)
        ).astype(np.int8)
        n_good = int(mask.sum())
        print(
            "Combined mask (FLAGS AND -m): %d/%d good pixels (%.1f%%)"
            % (n_good, mask.size, 100.0 * n_good / mask.size)
        )
        mask_descr = "FLAGS+external"
    elif flags_mask is not None:
        mask = flags_mask
        mask_descr = "FLAGS"
    elif ext_mask is not None:
        mask = ext_mask
        n_good = int((np.asarray(mask) != 0).sum())
        print(
            "External mask only: %d/%d good pixels (%.1f%%)"
            % (n_good, mask.size, 100.0 * n_good / mask.size)
        )
        mask_descr = "external"
    else:
        mask = None
        mask_descr = "none"

    if args.sigma_clip is not None:
        sc_n = args.sigma_clip_n if args.sigma_clip_n > 0 else None
        print(
            "Building sigma-clip mask: sigma=%.2f, n_contour=%s, "
            "maxiters=%d ..."
            % (
                args.sigma_clip,
                "global" if sc_n is None else str(sc_n),
                args.sigma_clip_iters,
            )
        )
        sc_mask = sigma_clip_mask(
            data=data,
            wl_array=wl_array if sc_n else None,
            n_contour=sc_n,
            sigma=args.sigma_clip,
            maxiters=args.sigma_clip_iters,
            mask=mask,
        )
        n_clipped = int((sc_mask == 0).sum())
        print(
            "Sigma-clip rejected %d/%d pixels (%.2f%%)"
            % (n_clipped, sc_mask.size, 100.0 * n_clipped / sc_mask.size)
        )
        if mask is None:
            mask = sc_mask
            mask_descr = "sigmaclip"
        else:
            mask = (
                (np.asarray(mask) != 0) & (sc_mask != 0)
            ).astype(np.int8)
            mask_descr = mask_descr + "+sigmaclip"
        n_good = int((mask != 0).sum())
        print(
            "Final mask (%s): %d/%d good pixels (%.1f%%)"
            % (mask_descr, n_good, mask.size, 100.0 * n_good / mask.size)
        )

    print(
        "Applying contour filter with %d wavelength bins "
        "(agg=%s, method=%s, n_chunks=%d, quantile=%.3f, chunk_axis=%d)..."
        % (
            args.n_contour, args.agg, args.method,
            args.n_chunks, args.quantile, args.chunk_axis,
        )
    )
    if args.n_chunks > 1:
        band_bg, edges, chunk_profiles, chunk_slices = compute_background_chunked(
            data=data,
            wl_array=wl_array,
            n_contour=args.n_contour,
            n_chunks=args.n_chunks,
            quantile=args.quantile,
            chunk_axis=args.chunk_axis,
            mask=mask,
            agg=args.agg,
        )
    else:
        band_bg, edges = compute_background(
            data=data, wl_array=wl_array, n_contour=args.n_contour,
            mask=mask, agg=args.agg,
        )
        chunk_profiles = band_bg.reshape(1, -1).copy()
        chunk_slices = [(0, data.shape[args.chunk_axis])]
    filtered = subtract_background(
        data, wl_array, band_bg, edges, method=args.method,
    )

    if args.output:
        out_path = args.output
    else:
        root, ext = os.path.splitext(args.input)
        if ext.lower() == ".fits":
            out_path = root + ".cntfilt.fits"
        else:
            out_path = args.input + ".cntfilt.fits"

    with fits_open(args.input) as hdul:
        try:
            in_hdu = hdul[data_ext]
            header = in_hdu.header.copy()
        except (KeyError, IndexError):
            header = fits.Header()

    header["HISTORY"] = (
        "sphx_bg_cnt_filter: applied LVF contour filter "
        "(n_contour=%d, agg=%s, method=%s, n_chunks=%d, "
        "quantile=%.3f, chunk_axis=%d, mask=%s, flags_mask=%s)"
        % (
            args.n_contour, args.agg, args.method,
            args.n_chunks, args.quantile, args.chunk_axis,
            mask_descr, flags_used,
        )
    )
    header["CNTFAGG"] = (args.agg, "per-band aggregation (mean|median)")
    header["CNTFMETH"] = (args.method, "subtraction method (piecewise|spline)")
    header["CNTFNCHK"] = (args.n_chunks, "n_chunks for chunked background")
    header["CNTFQNTL"] = (args.quantile, "across-chunk quantile for background")
    header["CNTFCAX"]  = (args.chunk_axis, "numpy axis for chunking")
    if args.sigma_clip is not None:
        header["HISTORY"] = (
            "sphx_bg_cnt_filter: sigma-clip mask "
            "(sigma=%.2f, n_contour=%d, maxiters=%d)"
            % (args.sigma_clip, args.sigma_clip_n, args.sigma_clip_iters)
        )
        header["CNTFSCSG"] = (args.sigma_clip, "sigma threshold for sigma-clip mask")
        header["CNTFSCN"]  = (args.sigma_clip_n, "n_contour for sigma-clip mask")
        header["CNTFSCIT"] = (args.sigma_clip_iters, "maxiters for sigma-clip mask")
    header["CNTFILTN"] = (args.n_contour, "n_contour for LVF contour filter")
    header["CNTFMASK"] = (mask_descr, "mask source for contour filter")

    fits.PrimaryHDU(data=filtered.astype(np.float32), header=header).writeto(
        out_path, overwrite=args.overwrite,
    )
    print("Wrote %s" % out_path)

    if args.n_chunks > 1:
        npz_root, npz_ext = os.path.splitext(out_path)
        if npz_ext.lower() != ".fits":
            npz_root = out_path
        npz_path = npz_root + ".bgchunks.npz"
        np.savez(
            npz_path,
            chunk_profiles=chunk_profiles,
            edges=edges,
            final_bg=band_bg,
            chunk_slices=np.asarray(chunk_slices, dtype=np.int64),
            quantile=np.float64(args.quantile),
            chunk_axis=np.int64(args.chunk_axis),
        )
        print("Wrote %s  (chunk_profiles shape %s)"
              % (npz_path, chunk_profiles.shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
