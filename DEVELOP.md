# Developer notes

Algorithm provenance, gotchas, mask semantics, and extension caveats
for `sphx_bg_cnt_filter`. For the dev/test workflow see `CLAUDE.md`;
for user-facing usage see `README.md`.

## Upstream reference (where to verify against)

When changing the algorithm, cross-check against:

- `py/SPHEREx_L4GF_map_maker/exposure.py:239` — `__apply_contour_filter`
- `py/SPHEREx_L4GF_map_maker/chdef.py:93`     — `__get_tab_edges` (log-space bin edges, `tol=1e-5`)
- `py/SPHEREx_L4GF_map_maker/chdef.py:120`    — `__get_tab_def` (half-open `[wl_lo, wl_hi)` selection)
- `py/SPHEREx_L4GF_map_maker/mask_tools.py:36` — `get_contour_chdef`

These live in the sibling repo `../SPHEREx-L4-Galaxy-Formation/`.

## Things that look like bugs but aren't

- **Subtraction touches masked pixels too.** The per-band mean is computed
  over unmasked, non-NaN pixels, but is then subtracted from *every*
  pixel in the band (including masked ones). This matches upstream
  (`exposure.py:253–259` subtracts from `image.data[ndxs]`, not from the
  mask-multiplied copy `d`). Don't "fix" it.
- **Whole-band → NaN on filter failure.** If a band's mean is NaN
  (everything masked or NaN), the entire band is set to NaN. Matches
  upstream's `image.data[ndxs] = np.nan` branch.
- **`wl_array` is upcast to float64 inside `contour_filter`.** The
  upstream pipeline gets its wavelength array from
  `MapMakerParams.get_wl_array(array, lvf_type='tabular')`, which
  returns float64. Reading a float32 wavelength FITS and skipping the
  upcast shifts a handful of edge pixels into adjacent bands at the
  `(1±1e-5)*min/max` tolerances. Keep the cast.

## Per-band aggregation: `agg='mean'` vs `'median'`

`contour_filter` exposes an `agg` parameter (`'mean'` or `'median'`).
The default `'mean'` calls `np.nanmean` and is **bit-exact with
upstream** (`exposure.py:255` is `np.nanmean(d[ndxs])`). `'median'`
substitutes `np.nanmedian` and is offered for analyses where
unmasked outliers still bias the band mean — it is **not** the
upstream behaviour, and the post-filter band *mean* will no longer
be ~0 when `agg='median'` (only the band *median* will). The CLI
exposes the same switch via `--agg`. Default the library and CLI to
`'mean'` so the "reproduces upstream" promise still holds out of the
box.

## Sigma-clipping (and where it lives)

Upstream **does** sigma-clip — but not inside `__apply_contour_filter`.
The clip step lives in `PixelMask.__get_sigmaclipmask`
(`pixelmask.py:105`). It calls `astropy.stats.sigma_clip` on the image,
optionally per LVF contour band (its own `nContour`, default `2048` —
much finer than the contour filter's `nContour=17`), and returns a 1/0
mask that gets multiplied into the pixel mask at `pixelmask.py:152`. By
the time `__apply_contour_filter` runs, outlier pixels have already
been NaN'd out via the mask; the band-mean computation itself is a
plain `np.nanmean(d[ndxs])` (`exposure.py:255`).

So the architecture is:

    FLAGS + sources + DBS + sigma_clip  →  pixelmask  →  __apply_contour_filter (nanmean)

Implications for this package:

- `contour_filter` is bit-exact with upstream — it does not and should
  not sigma-clip internally.
- `cli.py`'s default mask is FLAGS-only and therefore **does not
  reproduce the upstream sigma-clip step** unless `--sigma-clip SIGMA`
  is also passed. With sigma-clipping enabled in upstream and no
  `--sigma-clip` flag here, our `nanmean` will include outlier pixels
  that the upstream pipeline would have removed.
- Library users who want pipeline parity can call
  `sigma_clip_mask(image, wl_array, n_contour=2048, sigma=...)` and
  AND-combine the result into their flags mask before calling
  `contour_filter`. The helper matches upstream defaults: `maxiters=5`,
  `cenfunc='median'`, `stdfunc='std'` (astropy defaults), and clips per
  log-spaced LVF band when `n_contour` > 0.

Don't move sigma-clipping into `contour_filter` itself — it would break
the "filter is wavelength/mask-agnostic" separation that lets the same
function be reused outside SPHEREx, and it would double-clip when the
caller's mask was already produced by a sigma-clip stage upstream.

## The wavelength map (the only SPHEREx-specific input)

The algorithm needs a per-pixel wavelength map of the same shape as the
detector image. This package does **not** embed a wavelength model; the
caller supplies it.

- **In production**, dump it once via
  `MapMakerParams().get_wl_array(array, lvf_type='tabular')` and save as
  FITS. That call already caches to disk under `Config().wlarray_dir`.
- **From an SSDC L2 product** (e.g. `level2_*.fits`) there is **no
  ready-made 2-D wavelength HDU**. The wavelength solution is a
  `WCS-WAVE` binary table with a 20×13 anchor grid (`VALUES[..., 0]`
  is central wavelength in μm, `VALUES[..., 1]` is bandwidth/FWHM).
  Bilinear-interpolate to the full 2040×2040 grid — see
  `test/build_inputs.py` for a numpy-only implementation.

## CLI mask logic

Default behaviour reads a `FLAGS` HDU from the input FITS and builds a
1-good / 0-bad mask. Bit positions come from the header keys
themselves (`MP_*` keywords give bit numbers); the only hard-coded
piece is **excluding `MP_SOURCE`** (bit 21 in current SSDC L2), because
"contains a source" is not a quality flag. Don't OR in MP_SOURCE — it
sets ~95% of pixels in a typical exposure.

When `-m` is also given, the two masks are combined with **logical
AND**. Provenance is recorded in the output header as `CNTFMASK ∈
{FLAGS, FLAGS+external, external, none}`.

`--no-flags-mask` opts out of the default FLAGS handling.

## Things to be careful about when extending

- Adding scipy as a dependency would defeat the "minimal deps" promise
  the README makes. Use numpy.
- The `contour_filter` library function is wavelength/mask-agnostic on
  purpose. SPHEREx-specific behaviour (FLAGS bit handling) lives in
  `cli.py`. Keep it that way — `filter.py` is supposed to be reusable
  outside SPHEREx if anyone wants the same algorithm.
- Don't "improve" the half-open band selection or the `tol=1e-5` excess
  on the bin edges. Those numerics match upstream and changing them
  silently breaks reproduction.
- Don't add `MP_SOURCE` to the FLAGS-derived bad-bits. In current
  SSDC L2 products it sets ~95% of pixels — it is an over-broad
  source-presence flag, not a curated source mask, and OR-ing it in
  would discard most of the array and leave too few pixels to estimate
  the per-band background. Users who want to exclude actual sources
  from the contour-filter mean should build a proper source mask and
  pass it via `-m` (it's AND-combined with the FLAGS mask).
