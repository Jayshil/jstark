"""Default extraction parameters per observing mode.

Parameters are grouped by step:

``columns``
    Column (spectral pixel) range of each order. ``columns=(x0, x1)`` or
    ``wavelength_range=(lam0, lam1)`` override the automatic choice (largest
    contiguous run of columns with a valid wavelength, enough good pixels and
    a per-integration S/N above ``snr_min``). MIRI/LRS defaults to
    ``wavelength_range=(5, 12)``; ``ex.set('columns', wavelength_range=None)``
    restores the automatic choice.
``trace``
    ``halfwidth`` of the centre-of-flux window, ``nknots`` of the spline
    describing the trace shape, ``clip``; ``reference='stage2'`` places the
    reference traces of the Stage 2 wavelength file (NIRISS/SOSS) with a
    fitted polynomial correction of degree ``ref_order``; ``reference='alpha'``
    (MIRI/MRS) places the line ``alpha = alpha*`` of the along-slice
    coordinate map in every slice the same way.
``background``
    ``method`` ('median', 'poly' or 'none'), ``inner`` / ``outer`` distance
    from the traces, ``nsigma``, ``poly_order``, ``min_pixels``. For
    MIRI/MRS ``inner`` / ``outer`` are distances on the sky from the star, in
    units of the PSF FWHM at each wavelength (``0.033 lambda + 0.106``
    arcsec, Law et al. 2023), and the background region is every pixel of
    the channel's slices beyond ``inner`` (``star_frac``: and outside every
    slice holding more than that fraction of the star's light).
``psf``
    ``halfwidth`` of the profile window, ``oversample`` (knots per pixel
    across the trace), ``knot_col`` (knots along the dispersion; 0 = 1D
    profile), ``smooth`` ('cv', a number, a pair, or 0 for none), ``clip``
    (outlier rejection, in sigma), ``init_ints`` (integrations of the
    first, in-memory fit), ``ints`` ('all' or a number of integrations
    spread over the exposure), ``second_pass``, ``pixel_correction`` (fit a
    static response factor per detector pixel, see
    :meth:`SpectralExtractor.fit_psf`), ``cv`` (cross-validation folds for
    ``smooth='cv'``: 'phase' = sub-pixel phase of the offset from the trace,
    'ints' = even/odd integrations, 'columns' = column blocks), ``breaks``
    (global integration numbers, 0-based, at which the PSF changes abruptly,
    e.g. a mirror-segment tilt: each epoch between breaks gets its own PSF,
    pixel-response map and variance map, and chunks never span a break, so
    the temporal rejection compares each pixel only with integrations of
    the same epoch. Default None; :meth:`SpectralExtractor.run` warns when
    the per-integration ``dy`` / ``ds`` show an abrupt, lasting step).
``extract``
    ``method`` ('optimal', 'box' or 'covariance'), ``aperture`` (half-width),
    ``variance`` ('mean' = time-averaged per-pixel variance, or 'data'),
    ``reject`` (sigma), ``reject_iters`` and ``reject_mode`` ('temporal':
    a pixel is rejected only if its residual deviates from its median
    residual over the chunk, so static model misfit never causes rejections;
    'model': deviation from the model itself, as in Horne 1986),
    ``fit_background``,
    ``refine_shift`` (Gauss-Newton iterations of the trace offset),
    ``joint_iters`` (alternating iterations of the joint multi-order
    extraction, ``method='joint'``), ``max_maskfrac`` (columns of an
    integration with a larger fraction of the profile on masked pixels get
    NaN: the remaining pixels hold too little of the light, e.g. under a
    masked field-star contaminant), ``min_groups`` (columns in which any
    pixel of the aperture keeps fewer usable groups before saturation are
    set to NaN in all integrations; needs the Stage 1 saturation map. The
    default 2 removes columns whose core keeps only group 0: on WASP-39 b
    PRISM their flux came from the wings and their transit depth was
    biased deep by ~7000 ppm, see ``docs/extraction_notes.md`` §5.14),
    ``saturated_box`` (columns in which any aperture pixel saturates use the
    box sum instead of the optimal estimate: optimal weights follow the
    number of groups and pick up the in-transit PSF-shape change; needs the
    Stage 1 saturation map).

The values below were chosen from one-segment tests (see
``docs/extraction_notes.md``).
"""
import copy

__all__ = ['DEFAULTS', 'MODE_DEFAULTS', 'INDEPENDENT_ORDERS', 'get_defaults']

# Modes whose "orders" never share pixels (MIRI/MRS: the slices of an IFU channel): each is
# extracted on its own, without the joint multi-order (decontamination) machinery of SOSS.
INDEPENDENT_ORDERS = {'MIRI/MRS'}

DEFAULTS = {
    'columns': dict(columns=None, wavelength_range=None, snr_min=5., min_good_frac=0.5, gap=5),
    'trace': dict(halfwidth=None, nknots=8, clip=3., reference=None, ref_order=1),
    'background': dict(method='median', inner=8., outer=None, nsigma=3., maxiters=3,
                       poly_order=1, min_pixels=4),
    'psf': dict(halfwidth=7., oversample=2., knot_col=20, smooth='cv', clip=6.,
                init_ints=200, ints='all', second_pass=False, pixel_correction=True, cv='phase',
                breaks=None),
    'extract': dict(method='optimal', aperture=5., variance='mean', reject=6., reject_iters=3,
                    reject_mode='temporal', fit_background=False, refine_shift=2, joint_iters=3,
                    max_maskfrac=0.98, min_groups=2, cov_scale=1., saturated_box=False),
}

MODE_DEFAULTS = {
    'NIRSpec': {'orders': [1]},
    'NIRSpec/PRISM': {'orders': [1]},
    'NIRISS/SOSS': {
        'orders': [1, 2],
        'trace': dict(halfwidth=12., reference='stage2', ref_order=1),
        'background': dict(method='poly', inner=20., min_pixels=10),
        'psf': dict(halfwidth=16., oversample=2., knot_col=100),
        'extract': dict(aperture=15., method='joint'),
    },
    'NIRCam': {
        'orders': [1],
        'background': dict(inner=12., min_pixels=10),
        'psf': dict(halfwidth=9., oversample=2., knot_col=20),
        # 1/f row offsets are shared by the ~500 columns of an amplifier: weights for
        # sums of columns (C = V + 500 K) lowered the white-light scatter by ~10% on
        # HD 207496 F444W / F322W2 (extraction_notes.md, 5.13)
        'extract': dict(aperture=6., method='covariance', cov_scale=500.),
    },
    'MIRI/LRS': {
        'orders': [1],
        # below ~4.5 um the prism dispersion folds back (several wavelengths on the
        # same pixels) and 5-6 um receives some shorter-wavelength light; beyond
        # ~12 um the throughput is low and the background dominates
        'columns': dict(wavelength_range=(5., 12.)),
        'background': dict(inner=10., min_pixels=10),
        'psf': dict(halfwidth=7., oversample=2., knot_col=15),
        'extract': dict(aperture=5.),
    },
    'MIRI/MRS': {
        # orders = the slices holding the star (chosen from the median frame, see
        # SpectralExtractor); one extractor per channel. The trace is the line alpha = alpha*
        # of the Stage 2 along-slice map, shifted to the data. The profile is undersampled
        # (~2 px above half maximum in channels 1-3): 2 knots per pixel are needed.
        'orders': [],
        'trace': dict(halfwidth=3., reference='alpha', ref_order=2),
        # star_frac: also leave out every slice holding more than this fraction of the star's
        # light (None: only the sky-distance cut; ch3 depth +60-120 ppm with 0.003, notes 6)
        'background': dict(inner=3.5, outer=None, min_pixels=10, star_frac=None),
        'psf': dict(halfwidth=6., oversample=2., knot_col=20),
        # half-width 2 (~1-1.5 FWHM): 11-20% quieter white light than 4 in channels 1-3 of
        # HD 189733 b V1; the PSF wings carry pointing noise (docs/MD/mrs_notes.md section 9)
        'extract': dict(aperture=2.),
    },
}


def get_defaults(mode):
    """Merged default parameters (and orders) for a jstark mode name."""
    p = copy.deepcopy(DEFAULTS)
    orders = [1]
    for key in (mode.split('/')[0], mode):
        over = MODE_DEFAULTS.get(key, {})
        orders = over.get('orders', orders)
        for step, kw in over.items():
            if step != 'orders':
                p[step].update(kw)
    return p, list(orders)
