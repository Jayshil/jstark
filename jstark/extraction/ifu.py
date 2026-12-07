"""Integral-field (MIRI MRS) helpers: star position, light per slice, PSF width.

The MRS image slicer cuts the field into slices along ``beta``; each slice is
dispersed onto its own strip of the detector, with ``alpha`` the position
along the slice. jstark extracts every slice holding the star like a
spectral order (see :class:`~jstark.extraction.SpectralExtractor`,
``channel=``). All arrays here are in canonical orientation ``(spatial,
spectral)`` and the maps come from the Stage 2 wavelength file (``SLICE``,
``ALPHA``, ``BETA``).
"""
import numpy as np

__all__ = ['ifu_fwhm', 'ifu_star_position']


def ifu_fwhm(wavelength):
    """MRS PSF FWHM in arcsec at ``wavelength`` (micron): ``0.033 lambda + 0.106`` (Law et al. 2023)."""
    return 0.033 * np.asarray(wavelength, float) + 0.106


def ifu_star_position(median, good, slices, alpha, beta, wavelength=None, niter=4, max_dist=1.5):
    """Position ``(alpha*, beta*)`` of the star and the fraction of its light in every slice.

    The background of each slice and spectral pixel is the median of the
    slice's pixels farther than 3 FWHM from the star along the slice; the
    star's light in a slice is the background-subtracted sum within 2 FWHM.
    ``alpha*`` is the light-weighted ``alpha`` of the brightest slice and
    ``beta*`` the light-weighted ``beta`` of that slice and its two
    neighbours on the sky (both iterated). Slices whose centre is farther
    than ``max_dist`` FWHM from ``beta*`` get no light: at long wavelengths
    (channel 4, faint star on a bright thermal background) their
    background-subtracted sums are noise, which would otherwise select
    slices far from the star.

    Parameters
    ----------
    median : ndarray ``(nspat, nspec)``
        Median frame.
    good : ndarray of bool
        Usable pixels.
    slices : ndarray of int
        Slice number of every pixel (``100 * channel + slice``, 0 outside).
    alpha, beta : ndarray
        Along- and across-slice coordinates (arcsec).
    wavelength : ndarray or None
        Wavelength map (micron) for the FWHM; the channel median FWHM is used.
    niter : int
        Iterations of the position and the light fractions.
    max_dist : float or None
        Largest distance across the slices (``|beta - beta*|`` of the slice
        centre, in FWHM) of a slice that may hold light; ``None``: no limit.

    Returns
    -------
    star : tuple of float
        ``(alpha*, beta*)``.
    frac : dict
        ``{slice: fraction of the star's light}`` (sums to 1 over the slices).
    """
    ok = good & (slices > 0) & np.isfinite(median) & np.isfinite(alpha) & np.isfinite(beta)
    if wavelength is not None and np.isfinite(wavelength[ok]).any():
        fwhm = float(np.nanmedian(ifu_fwhm(wavelength[ok])))
    else:
        fwhm = 0.3
    ids = [int(s) for s in np.unique(slices[ok])]
    img = np.where(ok, median, np.nan)
    # start: alpha of the brightest pixel of each spectral pixel, in the brightest slice
    with np.errstate(invalid='ignore'):
        col_med = np.nanmedian(img, axis=0)
    resid = img - col_med[None]
    tot = {s: np.nansum(np.clip(np.where(slices == s, resid, np.nan), 0, None)) for s in ids}
    best = max(tot, key=tot.get)
    sub = np.where(slices == best, resid, -np.inf)
    sub = np.where(np.isfinite(sub), sub, -np.inf)
    ipk = np.argmax(sub, axis=0)
    cols = np.where(np.isfinite(sub.max(axis=0)))[0]
    a0 = float(np.nanmedian(alpha[ipk[cols], cols]))
    b0 = float(np.nanmedian(beta[slices == best]))
    frac = {}
    bs = {s: float(np.nanmedian(beta[slices == s])) for s in ids}
    for _ in range(niter):
        flux = {}
        da = np.abs(alpha - a0)
        for s in ids:
            if max_dist is not None and abs(bs[s] - b0) > max_dist * fwhm:
                flux[s] = 0.
                continue
            m = ok & (slices == s)
            bm = m & (da > 3 * fwhm)
            with np.errstate(invalid='ignore'):
                bkg = np.nanmedian(np.where(bm, img, np.nan), axis=0)
            core = m & (da < 2 * fwhm)
            flux[s] = float(np.nansum(np.where(core, img - bkg[None], 0.)))
        total = sum(max(f, 0.) for f in flux.values())
        if total <= 0:
            raise ValueError('No light from the star found in any slice.')
        frac = {s: max(f, 0.) / total for s, f in flux.items()}
        best = max(frac, key=frac.get)
        # alpha*: light-weighted alpha near the star in the brightest slice
        m = ok & (slices == best) & (np.abs(alpha - a0) < 1.5 * fwhm)
        with np.errstate(invalid='ignore'):
            bkg = np.nanmedian(np.where(ok & (slices == best) & (np.abs(alpha - a0) > 3 * fwhm),
                                        img, np.nan), axis=0)
        w = np.where(m, np.clip(img - bkg[None], 0, None), 0.)
        w = np.nan_to_num(w)
        if w.sum() > 0:
            a0 = float(np.sum(w * np.nan_to_num(alpha)) / w.sum())
        # beta*: light-weighted beta of the brightest slice and its sky neighbours
        order = sorted(ids, key=lambda s: bs[s])
        i = order.index(best)
        near = order[max(0, i - 1):i + 2]
        wsum = sum(frac[s] for s in near)
        b0 = sum(frac[s] * bs[s] for s in near) / wsum if wsum > 0 else bs[best]
    return (a0, b0), frac
