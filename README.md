# sphx_bg_cnt_filter

Standalone reproduction of the **LVF contour filter** used in the SPHEREx
L4 Galaxy-Formation map maker. Given a detector image, a per-pixel
wavelength map, and an optional pixel mask, the tool divides the
wavelength range into log-spaced bands, computes the masked nan-mean of
each band, and subtracts that mean from every pixel in the band.

This package is a faithful re-implementation of the algorithm in
`Exposure.__apply_contour_filter` (`py/SPHEREx_L4GF_map_maker/exposure.py:239`)
together with `ChDef.__get_tab_def` (`chdef.py:120`) and
`mask_tools.get_contour_chdef` (`mask_tools.py:36`). It depends only on
**NumPy** and **AstroPy** (for FITS I/O); no SPHEREx-internal packages
are required.

## Dependencies and provenance

- Runtime: `numpy >= 1.20`, `astropy >= 5.0`. Both are general-purpose
  scientific libraries — no SPHEREx packages are imported.
- The contour-filter algorithm is implemented from scratch in
  `sphx_bg_cnt_filter/filter.py`. **No source files from
  `SPHEREx_L4GF_map_maker` were copied into this package.** The reference
  citations in the docstrings are only there to make it easy to verify
  the reproduction against upstream.
- The only piece of SPHEREx-specific information needed at runtime is the
  **per-pixel wavelength map**. In the production pipeline this is
  produced by
  `MapMakerParams.get_wl_array(array, lvf_type='tabular')`
  (`mapmakerparams.py:203`), which evaluates the tabular-bandpass LVF
  model on the detector grid and caches the result to a FITS file. This
  package treats the wavelength map as input *data* and asks the user to
  supply it (see usage below). It does not embed a wavelength model.

## Install

From the package directory:

```bash
pip install .
```

This installs the library and a console script `sphx-cnt-filter`.

## Library use

```python
import numpy as np
from astropy.io import fits
from sphx_bg_cnt_filter import contour_filter

data     = fits.getdata("exposure.fits")
wl_array = fits.getdata("wavelength_map.fits")  # same shape as data
mask     = fits.getdata("mask.fits")            # optional, 1=good, 0=bad

filtered = contour_filter(
    data=data,
    wl_array=wl_array,
    n_contour=17,        # FiltParams.nContour in the pipeline
    mask=mask,           # or None
)
```

The function returns a new array; the input is not modified in place.

## CLI

```
sphx-cnt-filter INPUT.fits [-w WAVELENGTH.fits] [-m MASK.fits] \
    [-n N_CONTOUR] [-o OUTPUT.fits] [--data-ext EXT] \
    [--flags-ext EXT] [--no-flags-mask]
```

### Default mask behaviour

When the input FITS contains a `FLAGS` HDU (the SSDC L2 convention for
SPHEREx), the CLI **automatically** builds a 1-good / 0-bad mask from it:

- The `MP_*` keys in the `FLAGS` header give the bit positions of every
  named flag.
- All `MP_*` bits are OR-ed into the bad-bits mask **except `MP_SOURCE`**
  (bit 21), because "pixel contains a source" is not a quality flag.
- Pixels that are NaN in the data are also marked bad.

When `-m` is also given, the external mask and the FLAGS-derived mask
are **combined with logical AND** — a pixel is good only if marked good
in both. The combined mask is then passed to the contour filter.

Pass `--no-flags-mask` to disable this default and use only the external
`-m` mask (or none).

The provenance is recorded in the output header as `CNTFMASK` (one of
`FLAGS`, `FLAGS+external`, `external`, `none`).

### Examples

```bash
# SSDC L2 file: FLAGS-derived mask is built automatically
sphx-cnt-filter exposure.fits -w wl_a4_tabular.fits

# Combine an external source mask with the FLAGS-derived mask (AND)
sphx-cnt-filter exposure.fits -w wl.fits -m source_mask.fits

# Disable FLAGS handling; use only the external mask
sphx-cnt-filter exposure.fits -w wl.fits -m mask.fits --no-flags-mask

# Wavelength map embedded as a WAVELENGTH HDU inside the input FITS
sphx-cnt-filter exposure.fits

# SSDC L2 file: image lives in IMAGE, not PRIMARY
sphx-cnt-filter level2.fits --data-ext IMAGE -w wl.fits
```

Run `sphx-cnt-filter --help` for the full argument list.

You can also invoke as a module:

```bash
python -m sphx_bg_cnt_filter exposure.fits -w wavelength_map.fits
```

## Algorithm

For `n` log-spaced wavelength bins:

1. Bin edges are `np.logspace(log10(wl_min*(1-tol)), log10(wl_max*(1+tol)), n+1)`
   with `tol = 1e-5`, exactly as in `chdef.py:93`. The slight excess on
   each end ensures every pixel falls into a bin.
2. For each band `i`, pixels are selected with the half-open rule
   `wl_array[i] >= edges[i]) & (wl_array < edges[i+1])`.
3. The masked nan-mean of those pixels is computed. Pixels with `mask==0`
   and pixels with pre-existing NaN in the data are excluded from the
   mean.
4. The mean is subtracted from **every** pixel in the band — including
   masked pixels. (Masking only affects the mean computation, not which
   pixels receive the subtraction. This matches the upstream behaviour
   in `exposure.py:253–259`.)
5. If a band's mean is NaN (whole band masked or all-NaN), every pixel
   in the band is set to NaN, matching the upstream "filter failure"
   branch.

## Producing the wavelength map outside the SPHEREx environment

If you have a SPHEREx environment available, the simplest way to dump a
wavelength map for a given detector array is:

```python
from SPHEREx_L4GF_map_maker import MapMakerParams
from astropy.io import fits

mmp = MapMakerParams()
wl  = mmp.get_wl_array(array, lvf_type="tabular")  # shape (npix_x, npix_y)
fits.PrimaryHDU(data=wl.astype("float32")).writeto(
    f"wl_a{array}_tabular.fits"
)
```

`MapMakerParams.get_wl_array` already caches the result to FITS under
`Config().wlarray_dir`, so an existing run will typically have these
files on disk already; copying that file directly is sufficient.

## Limitations

- The CLI writes the filtered image as a single primary HDU in float32
  with the input header preserved. If you need additional extensions
  (variance, DQ, etc.), use the library API and assemble the output FITS
  yourself.
- A non-positive `n_contour` raises an error here; the upstream pipeline
  treats `nContour == 0` as a no-op (`filtparams.py:107`). Guard at the
  call site if you need that behaviour.
