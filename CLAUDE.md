# sphx_bg_cnt_filter — notes for future Claude

Standalone reproduction of the SPHEREx L4-GF map-maker LVF "contour
filter" (`Exposure.__apply_contour_filter`). NumPy + SciPy + AstroPy.

See `DEVELOP.md` for upstream references, algorithm gotchas, mask
semantics, and extension caveats.

## Dev environment

- Python ≥3.8. The project pins `numpy>=1.20`, `scipy>=1.6`,
  `astropy>=5.0`. SciPy is used for the optional `method='spline'`
  background subtraction (natural cubic spline through per-band
  values).
- `uv venv .venv && uv pip install -e .` from the repo root sets up an
  editable install with the `sphx-cnt-filter` console entry point.
- The console script lives at `.venv/bin/sphx-cnt-filter`. The package
  also runs as `python -m sphx_bg_cnt_filter`.

## Test workflow

The L2 file at `test/level2_2025W23_1C_0165_1D4_spx_l2b-v19-2025-251.fits`
is the canonical test input (detector array 4, MJy/sr).

```bash
# 1. derive a 2-D wavelength map and a reference mask from the L2 file
.venv/bin/python test/build_inputs.py
#    writes test/wavelength_map.fits and test/mask.fits

# 2. run the CLI; the FLAGS-derived mask is built automatically
.venv/bin/sphx-cnt-filter \
    test/level2_2025W23_1C_0165_1D4_spx_l2b-v19-2025-251.fits \
    --data-ext IMAGE \
    -w test/wavelength_map.fits \
    -n 17 \
    -o test/cntfilt_n17.fits --overwrite
```

The defining test of correctness: post-filter, the mean over good
pixels in each of the `n_contour` wavelength bands must be numerical
zero (~1e-9 over O(2.5e5) pixels per band).
