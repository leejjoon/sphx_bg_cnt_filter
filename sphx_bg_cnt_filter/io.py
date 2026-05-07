"""
IO helpers with fsspec support.

`fits_open` is a drop-in replacement for `astropy.io.fits.open` that accepts
any path or URI fsspec understands -- local paths, ``s3://``, ``gs://``,
``http(s)://``, etc. It opens the source as a binary stream and hands it to
`astropy.io.fits.open`, so memmap is not used (the data is read into memory).
"""

import contextlib

import fsspec
from astropy.io import fits


@contextlib.contextmanager
def fits_open(path, **kwargs):
    """
    Open a FITS file at a local path or any fsspec-supported URI.

    Yields an `astropy.io.fits.HDUList`. The underlying fsspec file handle
    and the HDUList are both closed on context exit.

    Extra keyword arguments are forwarded to ``astropy.io.fits.open``,
    except ``memmap`` which is forced to ``False`` because the input is a
    streamed file-like object.
    """
    kwargs["memmap"] = False
    with fsspec.open(path, "rb") as f:
        with fits.open(f, **kwargs) as hdul:
            yield hdul
