"""Eclipse maps: a planet whose dayside and nightside brightness vary over its surface.

A planet's thermal emission is not uniform: the dayside is hotter than the nightside,
and winds move the hottest region (the hot spot) away from the substellar point. The
orbital phase curve measures how the disk-integrated brightness changes as the planet
rotates (longitudes). During the eclipse the star's limb sweeps across the planet's
disk, so ingress and egress also tell *where on the disk* the light comes from
(longitudes and latitudes): eclipse mapping.

jstark models the planet's surface as a spherical-harmonic map of degree ``lmax``
(starry; Luger et al. 2019) and fits it with the JAX samplers (``blackjax-nuts``,
``numpyro-nuts``, ``blackjax-nss``); juliet has no map model. The model is the
physical sum of star and planet, ``F = F_star(t) + F_planet(t)``, with ``F_star`` the
limb-darkened star with the transit (1 out of transit) and ``F_planet`` the map's flux,
including its occultation by the star.

**Pixel sampling** (as Hammond et al. 2024): the free parameters are the map values at
``npix`` fixed points spread evenly over the planet ("pixels"); a fixed matrix turns
them into the ``(lmax + 1)^2`` harmonic coefficients (least squares through the pixel
values). Priors with positive support keep the map positive at the pixels. Map values
are in units of the stellar flux: a map whose value is ``x`` everywhere gives a planet
flux ``x``.

Usage::

    emap = EclipseMap(lmax=2)                                # 16 pixels
    priors['pix_p1'] = ('lognormal', [6000e-6, 3000e-6])  # every pixel: mean, sd; or
    priors['pix_p1'] = ('loguniform', [1e-6, 3e-2])
    fit = BroadbandFit(lcs, priors=priors, planet_map=emap, ...)
    fit.fit(sampler='blackjax-nuts')
    fit.planet_map()          # MapPosterior: maps, hot spot, phase-curve quantities

**Eigenmaps** (:class:`EigenMap`; Rauscher et al. 2018, ThERESA): the free parameters
are the uniform-map flux ``fmap`` and the weights ``eig1 ... eigN`` of the ``N``
strongest eigenmaps: combinations of the ``l >= 1`` harmonics whose light curves are
orthogonal over the data at a reference orbit (principal components of the harmonics'
light curves), ranked by how strongly they show up. Fewer, data-ranked parameters and
no prior-only directions; ``lmax`` and ``N`` are chosen by BIC
(:meth:`BroadbandFit.select_eigenmap`). Truncating the basis restricts the maps, which
narrows hot-spot uncertainties by assumption, not by information. Eigenmap sums can be
negative; by default (``positive='reject'``) the fit samples without a constraint and
then keeps only the draws whose map is positive everywhere, i.e. the posterior with a
hard positivity prior (``ln Z`` corrected accordingly).

Usage::

    emap = EigenMap(lmax=2, ncomp=6)
    priors['fmap_p1'] = ('uniform', [0., 2e-2])     # uniform-map flux
    priors['eig_p1'] = ('normal', [0., 1e-3])       # every weight (light-curve rms)
    fit = BroadbandFit(lcs, priors=priors, planet_map=emap, ...)

Coordinates and conventions: :mod:`jstark.fitting.jaxfit.emap`.
"""
import math
import re

import numpy as np

__all__ = ['EclipseMap', 'EigenMap', 'MapCube', 'lognormal_prior', 'scale_map_priors', 'default_npix', 'fibonacci_grid',
           'expand_pixel_priors', 'expand_map_priors', 'eigen_basis', 'MapPosterior', 'map_from_fit',
           'brightness_temperature']


def default_npix(lmax):
    """Default number of pixels: ``ceil(16/9 (lmax + 1)^2)`` (16 for ``lmax = 2``, as
    Hammond et al. 2024)."""
    return int(math.ceil(16. / 9. * (lmax + 1) ** 2))


def fibonacci_grid(n):
    """``n`` nearly equal-area points on the sphere (Fibonacci lattice): ``(lat, lon)`` in
    degrees, longitudes in (-180, 180]."""
    k = np.arange(n) + 0.5
    lat = np.degrees(np.arcsin(1. - 2. * k / n))
    lon = (np.degrees(np.pi * (3. - math.sqrt(5.)) * np.arange(n)) + 180.) % 360. - 180.
    return lat, lon


_POLY = {}


def _monomials(lmax):
    return [(a, b, c) for d in range(lmax + 1) for a in range(d + 1) for b in range(d + 1 - a)
            for c in [d - a - b]]


def _poly_coefficients(lmax):
    """Monomial coefficients of starry's harmonics on the unit sphere (rest frame), so
    maps are evaluated with NumPy: every harmonic of degree <= lmax is a polynomial of
    degree <= lmax in (x, y, z). Fitted once per lmax to jaxoplanet's values (exact to
    rounding; checked)."""
    if lmax not in _POLY:
        from .jaxfit.emap import basis_matrix
        rng = np.random.default_rng(12345)
        mon = _monomials(lmax)
        n = 4 * len(mon) + 50
        lat = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
        lon = rng.uniform(-180, 180, n)
        B = basis_matrix(lmax, lat, lon)
        M = _monomial_matrix(mon, lat, lon)
        C, *_ = np.linalg.lstsq(M, B, rcond=None)
        err = np.max(np.abs(M @ C - B))
        if err > 1e-9 * max(1., np.max(np.abs(B))):
            raise RuntimeError(f'Polynomial form of the harmonics failed (error {err:.2e}).')
        _POLY[lmax] = (mon, C)
    return _POLY[lmax]


def _monomial_matrix(mon, lat, lon):
    la, lo = np.radians(np.asarray(lat, float).ravel()), np.radians(np.asarray(lon, float).ravel())
    x, y, z = np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)
    return np.stack([x ** a * y ** b * z ** c for a, b, c in mon], axis=1)


def lognormal_prior(mean, sd):
    """``('lognormal', [mean, sd])``: a log-normal prior with this mean and standard deviation
    of the value. Kept for older scripts; the tuple itself is the same prior."""
    from .priors import lognormal_log_parameters
    lognormal_log_parameters(mean, sd)          # checks
    return ('lognormal', [float(mean), float(sd)])


_SCALE_ALL = ('uniform', 'loguniform', 'jeffreys', 'normal', 'truncatednormal', 'lognormal',
              'fixed', 'modjeffreys')


def scale_map_priors(priors, factor, planet='p1'):
    """``priors`` with the map priors of ``planet`` scaled by ``factor``: ``fmap``, the
    eigenmap weights (``eig``, ``eig1`` ...) and the pixels (``pix``, ``pix0`` ...), with
    or without a dataset suffix. Map values and weights are in units of the stellar flux,
    so a bin whose eclipse is ``factor`` times the white-light one gets the white-light
    priors times ``factor`` (every hyperparameter of uniform, log-uniform, normal,
    truncated-normal, log-normal, modified-Jeffreys and fixed priors). Other priors are
    returned unchanged. Called explicitly, e.g. in the ``priors`` function of a
    :class:`~jstark.fitting.SpectroscopicFit`::

        def priors(info):
            return scale_map_priors(white_priors, depth_ratio(info['wave']))
    """
    factor = float(factor)
    if not factor > 0:
        raise ValueError(f'factor must be positive, got {factor}.')
    pat = re.compile(rf'^(fmap|eig\d*|pix\d*)_{planet}(_.*)?$')
    out = {}
    for name, p in priors.items():
        if not pat.match(name):
            out[name] = p
            continue
        kind, h = (p['distribution'], p['hyperparameters']) if isinstance(p, dict) else p
        k = str(kind).lower()
        if k not in _SCALE_ALL:
            raise ValueError(f'Prior {name}: cannot scale a {kind} prior.')
        hs = (np.atleast_1d(np.asarray(h, float)) * factor).tolist()
        hs = hs[0] if k == 'fixed' and np.ndim(h) == 0 else hs
        out[name] = {'distribution': kind, 'hyperparameters': hs} if isinstance(p, dict) else (kind, hs)
    return out


class EclipseMap:
    """Settings of a planet map.

    Parameters
    ----------
    lmax : int
        Degree of the spherical-harmonic expansion (``(lmax + 1)^2`` coefficients).
    npix : int or None
        Number of pixels (free parameters); default :func:`default_npix`. At least the
        number of coefficients.
    grid : (lat, lon) or None
        Your pixel positions in degrees (default: :func:`fibonacci_grid`).
    margin : float
        Minutes added around each eclipse to the windows where the occultation is
        computed (plus three times the prior width of ``t0`` and ``P``). Parameters
        that move an eclipse out of the windows are rejected.
    order : int
        Order of starry's numerical integral for occultations (20: better than 1e-4 ppm).
    uniform_eclipse : bool
        Control model without eclipse mapping: the map's disk-integrated phase curve
        (the same model freedom as the map) with the eclipse of a uniformly bright disk,
        ``F_rot(t) x visible fraction`` (the eclipse of a Fourier phase-curve model).
        Compared with the map (``False``), it tells whether the eclipse shape carries
        spatial information.
    positive : str
        ``'pixels'`` (default, as Hammond et al. 2024): positivity only through the
        pixel priors; the harmonic map, a least-squares fit through the pixel values,
        can dip below zero between pixels (``map_negfrac`` in the summary).
        ``'grid'``: in addition, maps negative on a 3-degree grid are penalised in the
        likelihood by ``-1/2 sum (v / 1 ppm)^2`` over the negative values ``v``: a steep but
        smooth wall (a hard rejection stopped the optimiser and NUTS when most starting
        points were negative, as with log-uniform pixels). Zero for positive maps.
        ``'reject'``: sample without a constraint, then drop the posterior draws whose map
        is negative anywhere on a 2-degree grid. This is exactly the posterior with a
        hard positivity prior; ``model_comparison`` corrects ``ln Z`` for the fraction of
        prior maps that are positive, and the fit reports the fraction of draws kept
        (run longer chains if it is small). JAX samplers (NUTS, NSS: its ``lnZ`` is
        corrected the same way).
    transform : str
        How the samplers move the (positive) pixels. ``'softplus'`` (default):
        ``x = lo + scale * softplus(z)``, linear above ``scale`` and logarithmic below.
        The data constrain only ``(lmax + 1)^2`` combinations of the pixels, which are
        linear in the pixels; with more pixels than that, the free directions are flat
        planes in linear coordinates but curved valleys in log coordinates, where NUTS
        needs ~1000 steps per draw. ``'log'``: the usual log transform (fine for
        ``npix = (lmax + 1)^2``). The priors are the same either way.
    scale : float or None
        Softplus scale (pixel units); default a quarter of the prior median (log-normal:
        ``exp(mu)``, log-uniform: ``sqrt(lo hi)``).
    """

    def __init__(self, lmax=2, npix=None, grid=None, margin=30., order=20, uniform_eclipse=False,
                 positive='pixels', transform='softplus', scale=None):
        self.lmax = int(lmax)
        if self.lmax < 0:
            raise ValueError('lmax must be >= 0.')
        if grid is not None:
            lat, lon = (np.asarray(v, float).ravel() for v in grid)
            if npix is not None and int(npix) != lat.size:
                raise ValueError(f'npix={npix} but the grid has {lat.size} points.')
        else:
            lat, lon = fibonacci_grid(default_npix(self.lmax) if npix is None else int(npix))
        self.lat, self.lon = lat, lon
        self.npix = lat.size
        if self.npix < self.ncoef:
            raise ValueError(f'npix={self.npix} is less than the {self.ncoef} coefficients of lmax={self.lmax}.')
        self.margin, self.order = float(margin), int(order)
        self.uniform_eclipse = bool(uniform_eclipse)
        if positive not in ('pixels', 'grid', 'reject'):
            raise ValueError("positive: 'pixels', 'grid' or 'reject'.")
        self.positive = positive
        if transform not in ('softplus', 'log'):
            raise ValueError("transform: 'softplus' or 'log'.")
        self.transform = transform
        self.scale = None if scale is None else float(scale)
        if self.scale is not None and not self.scale > 0:
            raise ValueError('scale must be positive.')
        self._y2p = None

    # generic interface of planet maps (EigenMap overrides): parameters and the matrix
    # that turns them into harmonic coefficients, y = matrix @ parameters
    kind = 'pixels'
    group = 'pix'          # prior 'pix_<planet>' expands to every pixel

    @property
    def first_param(self):
        """Prefix of the parameter whose prior marks the datasets with this map."""
        return 'pix0'

    @property
    def nparam(self):
        return self.npix

    def param_names(self, planet='p1', suffix=''):
        return self.pixel_names(planet, suffix)

    def group_names(self, planet='p1', suffix=''):
        """Names that a ``<group>_<planet>`` prior expands to."""
        return self.pixel_names(planet, suffix)

    @property
    def matrix(self):
        """``(ncoef, nparam)``: harmonic coefficients from the parameters."""
        return self.P2Y

    def softplus_scales(self, priors, planet='p1'):
        """``{pixel name: softplus scale}`` for the PriorSet (empty with ``transform='log'``)."""
        if self.transform != 'softplus':
            return {}
        out = {}
        pat = re.compile(rf'^pix\d+_{planet}(_.*)?$')
        for name, p in priors.items():
            if not pat.match(name):
                continue
            kind, h = (p['distribution'], p['hyperparameters']) if isinstance(p, dict) else p
            kind, h = str(kind).lower(), np.atleast_1d(np.asarray(h, float))
            if self.scale is not None:
                sc = self.scale
            elif kind == 'lognormal':
                from .priors import lognormal_log_parameters
                sc = 0.25 * np.exp(lognormal_log_parameters(h[0], h[1])[0])      # median / 4
            elif kind == 'loguniform':
                sc = 0.25 * np.sqrt(h[0] * h[1])
            else:
                continue
            if kind in ('lognormal', 'loguniform'):
                out[name] = float(sc)
        return out

    @property
    def ncoef(self):
        return (self.lmax + 1) ** 2

    def spec(self, fingerprint=False):
        """JSON-able settings (``from_spec`` rebuilds the object)."""
        return dict(lmax=self.lmax, npix=self.npix, lat=self.lat.tolist(), lon=self.lon.tolist(),
                    margin=self.margin, order=self.order, uniform_eclipse=self.uniform_eclipse,
                    positive=self.positive, transform=self.transform, scale=self.scale)

    @classmethod
    def from_spec(cls, d):
        """A map from :meth:`spec` (an :class:`EclipseMap` or :class:`EigenMap`)."""
        if isinstance(d, EclipseMap):
            return d
        if d.get('kind') == 'eigen':
            return EigenMap._from_spec(d)
        return EclipseMap(lmax=d['lmax'], grid=(d['lat'], d['lon']), margin=d.get('margin', 30.),
                   order=d.get('order', 20), uniform_eclipse=d.get('uniform_eclipse', False),
                   positive=d.get('positive', 'pixels'), transform=d.get('transform', 'log'),
                   scale=d.get('scale'))

    def __repr__(self):
        u = ', uniform_eclipse=True' if self.uniform_eclipse else ''
        u += f", positive={self.positive!r}" if self.positive != 'pixels' else ''
        u += ", transform='log'" if self.transform == 'log' else ''
        return f'EclipseMap(lmax={self.lmax}, npix={self.npix}{u})'

    def positivity_grid(self, step=3.):
        """``(npoints, ncoef)`` basis on the grid used by ``positive='grid'``."""
        lat, lon = _grid(step)
        LA, LO = np.meshgrid(lat, lon, indexing='ij')
        return self.basis(LA.ravel(), LO.ravel())

    def pixel_names(self, planet='p1', suffix=''):
        return [f'pix{k}_{planet}{suffix}' for k in range(self.npix)]

    def basis(self, lat, lon):
        """``(npoints, ncoef)`` map values of the harmonics at ``lat``, ``lon`` (degrees)."""
        mon, C = _poly_coefficients(self.lmax)
        return _monomial_matrix(mon, lat, lon) @ C

    @property
    def Y2P(self):
        """``(npix, ncoef)``: pixel values of the harmonics."""
        if self._y2p is None:
            self._y2p = self.basis(self.lat, self.lon)
            rank = np.linalg.matrix_rank(self._y2p)
            if rank < self.ncoef:
                raise ValueError(f'The pixel grid constrains only {rank} of the {self.ncoef} '
                                 'harmonics; use more or other pixels.')
        return self._y2p

    @property
    def P2Y(self):
        """``(ncoef, npix)``: harmonic coefficients from pixel values (pseudo-inverse)."""
        return np.linalg.pinv(self.Y2P)

    def coefficients(self, pixels):
        """Harmonic coefficients of the parameters (pixel values; ``(..., nparam)`` ->
        ``(..., ncoef)``)."""
        return np.asarray(pixels) @ np.asarray(self.matrix).T

    def values(self, y, lat, lon):
        """Map values at ``lat``, ``lon`` (degrees) for coefficients ``y`` (``(..., ncoef)``)."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        B = self.basis(lat.ravel(), lon.ravel())
        return (np.asarray(y) @ B.T).reshape(np.shape(y)[:-1] + lat.shape)


class EigenMap(EclipseMap):
    """Settings of a planet map fitted with eigenmaps (Rauscher et al. 2018; ThERESA).

    The free parameters are the uniform-map flux ``fmap_<planet>`` (the ``Y00``
    coefficient: the planet flux of a uniformly bright planet) and the weights
    ``eig1_<planet> ... eig<N>_<planet>`` of the ``N`` strongest eigenmaps. The eigenmaps
    are the principal components of the light curves of the ``l >= 1`` harmonics at a
    reference orbit (each light curve's mean removed, since the baseline flux is
    fitted): combinations of harmonics whose light curves are orthogonal over the
    data, ranked by their signal. Each is scaled so that its light curve has an rms of
    1, so a weight is the rms (stellar-flux units) of that component's light curve.

    The eigenmaps are fixed combinations of harmonics: the model stays the exact starry
    map with its occultation, and the orbit can still be fitted (ThERESA fixes it); away
    from the reference orbit the basis is just less optimal.

    Parameters
    ----------
    lmax : int
        Degree of the spherical-harmonic expansion (>= 1).
    ncomp : int or None
        Number of eigenmaps ``N`` (default: all, ``(lmax + 1)^2 - 1``). Choose ``lmax`` and
        ``N`` by BIC (:meth:`BroadbandFit.select_eigenmap`).
    reference : dict or None
        Orbit at which the eigenmaps are computed: ``{'t0_p1': ..., 'P_p1': ..., 'a_p1': ...,
        'b_p1': ..., 'p_p1': ...}`` (any parameter names of the fit; others from the
        prior centres). None: jstark finds it when the fit starts, as the posterior
        maximum of the same fit with the uniform-eclipse control map (all harmonics free).
    points : str
        Data points that define the components: ``'all'`` (default, as ThERESA) or
        ``'eclipse'`` (only the occultation windows: the basis of the eclipse signal).
    positive : str
        Eigenmaps have no pixels to keep the map positive. ``'reject'`` (default): sample
        without a constraint, then drop the draws whose map is negative anywhere on a
        2-degree grid: the posterior with a hard positivity prior (``ln Z`` corrected for
        the positive fraction of the prior; the fraction of draws kept is reported, run
        longer chains if it is small; JAX NUTS or NSS). ``'grid'``: the soft wall of
        :class:`EclipseMap` (steep: about half of the NUTS transitions diverge on WASP-43 b).
        ``'none'``: no constraint (``map_negfrac`` in the summary). The BIC scan of
        :meth:`BroadbandFit.select_eigenmap` uses the wall for ``'reject'`` (an optimiser
        follows it well).
    margin, order, uniform_eclipse
        As :class:`EclipseMap`.
    basis : dict or None
        A computed basis (from :meth:`spec`); normally left to the fit.
    """
    kind = 'eigen'
    group = 'eig'

    def __init__(self, lmax=2, ncomp=None, reference=None, points='all', margin=30., order=20,
                 uniform_eclipse=False, positive='reject', basis=None):
        self.lmax = int(lmax)
        if self.lmax < 1:
            raise ValueError('EigenMap needs lmax >= 1.')
        nmax = self.ncoef - 1
        self.ncomp = nmax if ncomp is None else int(ncomp)
        if not 0 <= self.ncomp <= nmax:
            raise ValueError(f'ncomp must be 0 ... {nmax} for lmax={self.lmax}.')
        self.reference = None if reference is None else {str(k): float(v) for k, v in dict(reference).items()}
        if points not in ('all', 'eclipse'):
            raise ValueError("points: 'all' or 'eclipse'.")
        self.points = points
        if positive not in ('reject', 'grid', 'none'):
            raise ValueError("positive: 'reject', 'grid' or 'none' for an EigenMap.")
        self.positive = positive
        self.margin, self.order = float(margin), int(order)
        self.uniform_eclipse = bool(uniform_eclipse)
        self.transform, self.scale = 'none', None
        self.lat = self.lon = np.zeros(0)
        self.npix = 0
        self._y2p = None
        self.eigenbasis = None
        if basis is not None:
            self.set_basis(**basis)

    @property
    def first_param(self):
        return 'fmap'

    @property
    def nparam(self):
        return 1 + self.ncomp

    def param_names(self, planet='p1', suffix=''):
        return [f'fmap_{planet}{suffix}'] + self.group_names(planet, suffix)

    def group_names(self, planet='p1', suffix=''):
        return [f'eig{k}_{planet}{suffix}' for k in range(1, self.ncomp + 1)]

    pixel_names = param_names

    def set_basis(self, vectors, rms=None, frac=None, reference=None):
        """Set the eigenmaps: ``vectors`` ``(ncoef - 1, K)`` (coefficients of the ``l >= 1``
        harmonics, strongest first, ``K >= ncomp``), their light-curve rms before
        scaling, signal fractions and the reference orbit used."""
        v = np.asarray(vectors, float)
        if v.ndim != 2 or v.shape[0] != self.ncoef - 1:
            raise ValueError(f'Eigenvectors must be ({self.ncoef - 1}, K); got {v.shape}.')
        if v.shape[1] < self.ncomp:
            raise ValueError(f'Only {v.shape[1]} eigenmaps have a signal at the reference orbit; '
                             f'ncomp={self.ncomp} is too many.')
        self.eigenbasis = dict(vectors=v, rms=None if rms is None else np.asarray(rms, float),
                          frac=None if frac is None else np.asarray(frac, float),
                          reference=None if reference is None else {str(k): float(x) for k, x in reference.items()})

    @property
    def matrix(self):
        if self.eigenbasis is None:
            raise RuntimeError('The eigenmaps of this EigenMap are not computed yet: BroadbandFit '
                               'computes them when the fit starts (or give reference= and call '
                               'BroadbandFit.fit).')
        M = np.zeros((self.ncoef, 1 + self.ncomp))
        M[0, 0] = 1.
        M[1:, 1:] = self.eigenbasis['vectors'][:, :self.ncomp]
        return M

    @property
    def P2Y(self):
        return self.matrix

    @property
    def Y2P(self):
        raise AttributeError('An EigenMap has no pixels.')

    def softplus_scales(self, priors, planet='p1'):
        return {}

    def eigenmaps(self, lat, lon):
        """``(K, ...)`` map values of the eigenmaps (unit weight) at ``lat``, ``lon``."""
        M = self.matrix[:, 1:]
        return self.values(M.T, lat, lon)

    def spec(self, fingerprint=False):
        d = dict(kind='eigen', lmax=self.lmax, ncomp=self.ncomp, reference=self.reference,
                 points=self.points, margin=self.margin, order=self.order,
                 uniform_eclipse=self.uniform_eclipse, positive=self.positive)
        if self.eigenbasis is not None and not fingerprint:
            b = self.eigenbasis
            d['basis'] = dict(vectors=b['vectors'].tolist(),
                              rms=None if b['rms'] is None else b['rms'].tolist(),
                              frac=None if b['frac'] is None else b['frac'].tolist(),
                              reference=b['reference'])
        return d

    @classmethod
    def _from_spec(cls, d):
        return cls(lmax=d['lmax'], ncomp=d.get('ncomp'), reference=d.get('reference'),
                   points=d.get('points', 'all'), margin=d.get('margin', 30.), order=d.get('order', 20),
                   uniform_eclipse=d.get('uniform_eclipse', False), positive=d.get('positive', 'grid'),
                   basis=d.get('basis'))

    def __repr__(self):
        u = ', uniform_eclipse=True' if self.uniform_eclipse else ''
        u += f", positive={self.positive!r}" if self.positive != 'reject' else ''
        u += ", points='eclipse'" if self.points == 'eclipse' else ''
        return f'EigenMap(lmax={self.lmax}, ncomp={self.ncomp}{u})'


def eigen_basis(lmax, t, t0, per, a, cosi, ecc, w_rad, p, points='all', margin=30., order=20):
    """Eigenmaps of degree ``lmax`` for a light curve at times ``t`` (days, light-travel
    delays already applied) and the orbit ``t0, per, a`` (R*), ``cosi``, ``ecc``,
    ``w_rad`` and radius ratio ``p``.

    The light curves of the ``(lmax + 1)^2 - 1`` harmonics with ``l >= 1`` (planet flux,
    occultation included, each mean removed) are decomposed by SVD; ``points='eclipse'``
    uses only the points within ``margin`` minutes of an occultation. Returns
    ``(vectors, rms, frac)``: ``vectors`` ``(ncoef - 1, K)`` harmonic coefficients of the
    ``K`` eigenmaps with a signal, strongest first, each scaled to a light curve of rms 1
    and signed so its largest coefficient is positive; ``rms`` the light-curve rms per
    unit coefficient norm; ``frac`` the fraction of the summed variance of each.
    """
    import jax
    import jax.numpy as jnp
    from .jaxfit import emap as _em
    t = np.asarray(t, float).ravel()
    n = (int(lmax) + 1) ** 2
    win = np.flatnonzero(_em.window_mask(t, t0, per, a, cosi, ecc, w_rad, p, margin / 1440.))
    tj, wj = jnp.asarray(t), jnp.asarray(win)

    def lc(y):
        return _em.planet_flux(y, tj, t0, per, a, cosi, ecc, w_rad, p, int(lmax), window=wj, order=order)[0]
    E = np.eye(n)[1:]
    A = np.concatenate([np.asarray(jax.jit(jax.vmap(lc))(jnp.asarray(E[i:i + 4]))) for i in range(0, n - 1, 4)]).T
    if points == 'eclipse':
        if not win.size:
            raise ValueError('No data points within the eclipse windows.')
        A = A[win]
    A = A - A.mean(axis=0)
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    keep = S > S[0] * 1e-8
    S, V = S[keep], Vt[keep].T
    rms = S / math.sqrt(A.shape[0])
    V = V / rms[None, :]
    big = np.argmax(np.abs(V), axis=0)
    V = V * np.sign(V[big, np.arange(V.shape[1])])[None, :]
    frac = S ** 2 / np.sum(S ** 2)
    return V, rms, frac


def expand_map_priors(priors, maps):
    """Expand group priors of the planet maps and check that every map parameter has a
    prior: ``pix_<planet>[_<datasets>]`` becomes one prior per pixel (``pix0_<planet>...``)
    for an :class:`EclipseMap`, ``eig_<planet>[...]`` one per eigenmap weight
    (``eig1_<planet>...``) for an :class:`EigenMap` (which also needs ``fmap_<planet>``).

    ``maps``: ``{planet: map}``. Returns the new prior dict (order kept).
    """
    out = {}
    groups = {m.group for m in maps.values()} | {'pix', 'eig'}
    for k, v in priors.items():
        parts = k.split('_')
        if parts[0] in groups and len(parts) >= 2:
            pl = parts[1]
            if pl not in maps:
                raise ValueError(f'Prior {k}: no planet_map for {pl} (planet_map={{{pl!r}: EclipseMap(...)}}).')
            if maps[pl].group != parts[0]:
                raise ValueError(f'Prior {k}: the map of {pl} is {maps[pl]!r}, whose group prior is '
                                 f'{maps[pl].group}_{pl}.')
            sfx = '_'.join(parts[2:])
            for name in maps[pl].group_names(pl, '_' + sfx if sfx else ''):
                out.setdefault(name, v)
        else:
            out[k] = v

    def indexed(k, pl, grp):
        h = k.split('_')
        return h[0].startswith(grp) and h[0][len(grp):].isdigit() and h[1:2] == [pl]

    for pl, m in maps.items():
        first = m.first_param
        sfxs = {'_'.join(k.split('_')[2:]) for k in out
                if k.split('_')[0] == first and k.split('_')[1:2] == [pl]}
        if not sfxs:
            if m.kind == 'eigen':
                raise ValueError(f'planet_map for {pl} ({m!r}) but no fmap_{pl} prior (uniform-map flux); '
                                 f'give fmap_{pl} and eig_{pl} (one prior for all {m.ncomp} weights) '
                                 f'or eig1_{pl} ... eig{m.ncomp}_{pl}.')
            raise ValueError(f'planet_map for {pl} but no pixel priors: give pix_{pl} (one prior for '
                             f'all {m.npix} pixels) or pix0_{pl} ... pix{m.npix - 1}_{pl}.')
        for s in sfxs:
            need = m.param_names(pl, '_' + s if s else '')
            missing = [n for n in need if n not in out]
            if missing:
                raise ValueError(f'Map priors missing: {missing}.')
            extra = [k for k in out if indexed(k, pl, m.group) and '_'.join(k.split('_')[2:]) == s
                     and k not in need]
            if extra:
                raise ValueError(f'Priors of map parameters the map does not have ({m!r}): {extra}.')
    return out


expand_pixel_priors = expand_map_priors


# ----------------------------------------------------------------------------
# Posterior maps
# ----------------------------------------------------------------------------
def _grid(step):
    lat = np.arange(-90. + step / 2., 90., step)
    lon = np.arange(-180. + step / 2., 180., step)
    return lat, lon


class MapPosterior:
    """Posterior of a planet map (from :meth:`BroadbandFit.planet_map`).

    Attributes
    ----------
    emap : EclipseMap
    y : ndarray
        ``(ndraw, ncoef)`` harmonic coefficients (stellar-flux units).
    pixels : ndarray
        ``(ndraw, npix)`` pixel values.
    inc, p : ndarray
        Orbital inclination (degrees) and radius ratio per draw.
    lat, lon : ndarray
        The grid (degrees) of :attr:`maps`.
    maps : ndarray
        ``(ndraw, nlat, nlon)`` map values (stellar-flux units).
    quantities : dict
        Per draw (degrees, stellar-flux units): ``hotspot_lon``, ``hotspot_lat`` (map
        maximum), ``hotspot_lonmean`` (maximum of the latitude-averaged map,
        ``cos(lat)`` weights), ``map_min``, ``map_negfrac`` (area fraction below 0) and
        the disk-integrated phase curve: ``fday`` (at the eclipse), ``fnight`` (at the
        transit), ``fmax``, ``fmin``, ``amp``, ``offset`` (phase of the maximum before
        the eclipse, degrees, positive east), ``offset_min`` (minimum before the
        transit), as :func:`jstark.fitting.utils.phase_curve_quantities`.
    """

    def __init__(self, emap, pixels, inc, p, step=2.):
        self.emap = emap
        self.pixels = np.atleast_2d(np.asarray(pixels, float))
        self.y = emap.coefficients(self.pixels)
        self.inc, self.p = np.asarray(inc, float), np.asarray(p, float)
        self.lat, self.lon = _grid(step)
        LA, LO = np.meshgrid(self.lat, self.lon, indexing='ij')
        self._B = emap.basis(LA.ravel(), LO.ravel())
        self.maps = (self.y @ self._B.T).reshape(len(self.y), self.lat.size, self.lon.size)
        self.quantities = self._quantities()

    # ------------------------------------------------------------------
    def _quantities(self):
        q = {}
        m = self.maps
        nd = len(m)
        flat = m.reshape(nd, -1)
        i = np.argmax(flat, axis=1)
        LA, LO = np.meshgrid(self.lat, self.lon, indexing='ij')
        la0, lo0 = LA.ravel()[i], LO.ravel()[i]
        # refine on a local grid of 0.05 deg around the grid maximum
        d = np.arange(-2., 2.0001, 0.05)
        dla, dlo = (v.ravel() for v in np.meshgrid(d, d, indexing='ij'))
        hl, hn = np.zeros(nd), np.zeros(nd)
        mon, C = _poly_coefficients(self.emap.lmax)
        for s in range(0, nd, 100):
            e = min(nd, s + 100)
            la = np.clip(la0[s:e, None] + dla[None], -90., 90.)
            lo = lo0[s:e, None] + dlo[None]
            Bl = (_monomial_matrix(mon, la, lo) @ C).reshape(e - s, d.size ** 2, -1)
            v = np.einsum('ijk,ik->ij', Bl, self.y[s:e])
            k = np.argmax(v, axis=1)
            r = np.arange(e - s)
            hl[s:e], hn[s:e] = la[r, k], (lo[r, k] + 180.) % 360. - 180.
        q['hotspot_lat'], q['hotspot_lon'] = hl, hn
        # latitude-averaged (cos lat weights) longitude profile, 0.05 deg in longitude
        lon_f = np.arange(-180., 180., 0.05)
        w = np.cos(np.radians(self.lat))
        w = w / w.sum()
        LAf, LOf = np.meshgrid(self.lat, lon_f, indexing='ij')
        Bf = self.emap.basis(LAf.ravel(), LOf.ravel()).reshape(self.lat.size, lon_f.size, -1)
        Bmean = np.einsum('i,ijk->jk', w, Bf)
        prof = self.y @ Bmean.T
        q['hotspot_lonmean'] = lon_f[np.argmax(prof, axis=1)]
        self.lon_profile = (lon_f, prof)
        area = np.cos(np.radians(LA))
        q['map_min'] = flat.min(axis=1)
        q['map_negfrac'] = np.sum((m < 0) * area[None], axis=(1, 2)) / area.sum()
        q.update(self._phase_curve())
        return q

    def phase_curve(self, phase):
        """``(ndraw, nphase)`` disk-integrated planet flux (no occultation) at orbital
        phases (0: transit, 0.5: eclipse)."""
        import jax
        import jax.numpy as jnp
        from .jaxfit import emap as _em
        ph = jnp.asarray(np.asarray(phase, float))
        f = jax.jit(jax.vmap(lambda y, i: _em.phase_curve(y, i, ph)))
        return np.asarray(f(jnp.asarray(self.y), jnp.asarray(np.radians(self.inc))))

    def _phase_curve(self, n=1441):
        ph = np.linspace(0., 1., n, endpoint=False)
        Fx = self.phase_curve(np.r_[ph, 0.5, 0.])
        F, fday, fnight = Fx[:, :n], Fx[:, n], Fx[:, n + 1]
        imax, imin = np.argmax(F, axis=1), np.argmin(F, axis=1)
        rows = np.arange(len(F))

        def refine(i):
            y0, y1, y2 = F[rows, (i - 1) % n], F[rows, i], F[rows, (i + 1) % n]
            den = y0 - 2. * y1 + y2
            dd = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.), 0.)
            return ph[i] + dd / n
        wrap = lambda x: (x + 180.) % 360. - 180.  # noqa: E731
        pmax, pmin = refine(imax), refine(imin)
        return dict(fday=fday, fnight=fnight, fmax=F[rows, imax], fmin=F[rows, imin],
                    amp=F[rows, imax] - F[rows, imin], offset=wrap((0.5 - pmax) * 360.),
                    offset_min=wrap((1. - pmin) * 360.))

    # ------------------------------------------------------------------
    def summary(self):
        """``{name: (median, +err, -err)}`` of the quantities (ppm for fluxes)."""
        out = {}
        for k, v in self.quantities.items():
            s = 1e6 if k in ('fday', 'fnight', 'fmax', 'fmin', 'amp', 'map_min') else 1.
            lo, md, hi = np.percentile(v * s, [15.865, 50., 84.135])
            out[k] = (md, hi - md, md - lo)
        return out

    def median_map(self):
        return np.median(self.maps, axis=0)

    def sd_map(self):
        return np.std(self.maps, axis=0)

    def temperature_maps(self, wave, response=None, teff_star=None, stellar_flux=None, nsamples=None):
        """Brightness-temperature maps ``(ndraw, nlat, nlon)`` in K.

        A map value ``v`` (planet-to-star flux of a uniform planet that bright) is the
        intensity ratio ``v / p^2``; the planet's band-integrated Planck intensity is
        that ratio times the star's (blackbody at ``teff_star``, or ``stellar_flux`` on
        ``wave``), inverted for the temperature. ``wave`` in micron; ``response``:
        bandpass throughput (default flat, photon-weighted).
        """
        idx = slice(None) if nsamples is None else slice(0, int(nsamples))
        ratio = self.maps[idx] / (self.p[idx, None, None] ** 2)
        return brightness_temperature(ratio, wave, response=response, teff_star=teff_star,
                                      stellar_flux=stellar_flux)


def _planck(wave_um, T):
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam = np.asarray(wave_um) * 1e-6
    x = h * c / (lam * k * np.asarray(T, float)[..., None])
    return 2. * h * c ** 2 / lam ** 5 / np.expm1(np.clip(x, 1e-12, 700.))


def brightness_temperature(intensity_ratio, wave, response=None, teff_star=None, stellar_flux=None,
                           tgrid=None):
    """Brightness temperature (K) of a planet/star band-integrated intensity ratio.

    ``wave`` (micron) and ``response`` define the band (photon-weighted: ``lambda x
    response``); the star is a blackbody at ``teff_star`` or ``stellar_flux`` (any
    unit proportional to its intensity) on ``wave``. Vectorised by interpolating the
    band-integrated Planck function on a temperature grid. NaN for ratios <= 0.
    """
    wave = np.asarray(wave, float)
    resp = np.ones_like(wave) if response is None else np.asarray(response, float)
    wgt = resp * wave
    if stellar_flux is None:
        if teff_star is None:
            raise ValueError('Give teff_star or stellar_flux.')
        star = _planck(wave, teff_star)
    else:
        star = np.asarray(stellar_flux, float)
    band = lambda f: np.trapezoid(f * wgt, wave, axis=-1) / np.trapezoid(wgt, wave)  # noqa: E731
    Istar = band(star)
    T = np.geomspace(50., 2e4, 4000) if tgrid is None else np.asarray(tgrid, float)
    IB = band(_planck(wave, T))
    r = np.asarray(intensity_ratio, float) * Istar
    out = np.interp(np.log(np.clip(r, 1e-300, None)), np.log(IB), T, left=np.nan, right=np.nan)
    return np.where(r > 0, out, np.nan)


_PCT = (15.865, 50., 84.135)


def _band(lo, hi, n=64):
    return np.linspace(float(lo), float(hi), n)


class MapCube:
    """Planet maps of the wavelength bins of a :class:`~jstark.fitting.SpectroscopicFit`
    (from :meth:`~jstark.fitting.SpectroscopicFit.map_cube`).

    Per bin it keeps summaries, not every posterior map: the median map and its 68 %
    interval, the latitude-averaged longitude profile of every draw (2-degree steps),
    and the per-draw quantities of :class:`MapPosterior` (``hotspot_lon``, ``fday``,
    ...). With a stellar temperature or spectrum it also keeps brightness temperatures
    (band of each bin, flat response). Bins with fewer draws (``positive='reject'``)
    are padded with NaN.

    Attributes
    ----------
    wave, wave_lo, wave_hi, bins : ndarray
        ``(nbin,)`` bin centres, edges (micron) and indices.
    lat, lon : ndarray
        Map grid (degrees).
    median, lo, hi : ndarray
        ``(nbin, nlat, nlon)`` median and 68 % interval of the map (stellar-flux units).
    profile_lon : ndarray
        Longitudes (degrees) of :attr:`profiles`.
    profiles : ndarray
        ``(nbin, ndraw, nlon)`` latitude-averaged map per draw (``cos(lat)`` weights).
    quantities : dict
        ``{name: (nbin, ndraw)}`` per-draw quantities.
    p : ndarray
        ``(nbin, ndraw)`` radius ratio per draw (for temperatures).
    temperature : dict or None
        ``median``, ``lo``, ``hi`` maps ``(nbin, nlat, nlon)`` and ``profiles``
        ``(nbin, ndraw, nlon)`` in K; None without a stellar temperature or spectrum.
    """

    _ARRAYS = ('wave', 'wave_lo', 'wave_hi', 'bins', 'lat', 'lon', 'median', 'lo', 'hi', 'profile_lon',
               'profiles', 'p')

    def __init__(self, **kw):
        for k in self._ARRAYS:
            setattr(self, k, np.asarray(kw[k]))
        self.quantities = {k: np.asarray(v) for k, v in kw['quantities'].items()}
        self.temperature = None if kw.get('temperature') is None else {
            k: np.asarray(v) for k, v in kw['temperature'].items()}
        self.meta = dict(kw.get('meta') or {})

    @classmethod
    def from_posteriors(cls, items, teff_star=None, stellar_flux=None, profile_step=2., meta=None):
        """Cube from ``(MapPosterior, bin)`` pairs (``bin``: dict with ``index``, ``wave``,
        ``lo``, ``hi``), e.g. a generator: each posterior is summarised and released before
        the next is read, so only one bin's draws are in memory. ``teff_star`` (K) or
        ``stellar_flux`` (``f(wave_um)``, proportional to the star's intensity) give
        brightness temperatures."""
        bins, med, lo, hi, prof, pp, quant, ndraw = [], [], [], [], [], [], {}, []
        tem = None if teff_star is None and stellar_flux is None else dict(median=[], lo=[], hi=[], profiles=[])
        grid = None
        for mp, b in items:
            lon_f = mp.lon_profile[0]
            stride = max(1, int(round(profile_step / (lon_f[1] - lon_f[0]))))
            if grid is None:
                grid = (mp.lat, mp.lon, lon_f[::stride])
            a, m_, c = np.percentile(mp.maps, _PCT, axis=0)
            lo.append(a), med.append(m_), hi.append(c)
            pr = mp.lon_profile[1][:, ::stride]
            prof.append(pr)
            pp.append(np.asarray(mp.p, float))
            ndraw.append(len(mp.y))
            for k, v in mp.quantities.items():
                quant.setdefault(k, []).append(np.asarray(v, float))
            if tem is not None:
                wave = _band(b['lo'], b['hi'])
                sf = None if stellar_flux is None else np.asarray(stellar_flux(wave), float)
                T = mp.temperature_maps(wave, teff_star=teff_star, stellar_flux=sf)
                a, m_, c = np.nanpercentile(T, _PCT, axis=0)
                tem['lo'].append(a), tem['median'].append(m_), tem['hi'].append(c)
                del T
                tem['profiles'].append(brightness_temperature(pr / mp.p[:, None] ** 2, wave, teff_star=teff_star,
                                                              stellar_flux=sf))
            bins.append(dict(b))
            del mp
        if not bins:
            raise ValueError('No bins.')
        nd = max(ndraw)

        def pad(arrs):
            out = np.full((len(arrs), nd) + np.shape(arrs[0])[1:], np.nan)
            for i, a in enumerate(arrs):
                out[i, :len(a)] = a
            return out
        return cls(wave=[b['wave'] for b in bins], wave_lo=[b['lo'] for b in bins],
                   wave_hi=[b['hi'] for b in bins], bins=[b['index'] for b in bins],
                   lat=grid[0], lon=grid[1], profile_lon=grid[2], median=med, lo=lo, hi=hi,
                   profiles=pad(prof), p=pad(pp), quantities={k: pad(v) for k, v in quant.items()},
                   temperature=None if tem is None else dict(
                       median=tem['median'], lo=tem['lo'], hi=tem['hi'], profiles=pad(tem['profiles'])),
                   meta=dict(meta or {}, teff_star=teff_star, ndraw=ndraw))

    # ------------------------------------------------------------------
    def quantity(self, name):
        """``(wave, median, err_plus, err_minus)`` of a per-draw quantity over the bins."""
        if name not in self.quantities:
            raise KeyError(f'{name!r}: one of {sorted(self.quantities)}')
        a, m, c = np.nanpercentile(self.quantities[name], _PCT, axis=1)
        return self.wave, m, c - m, m - a

    def longitude_spectrum(self, lon, what='flux'):
        """``(wave, median, err_plus, err_minus)``: the latitude-averaged map at longitude
        ``lon`` (degrees east; linear interpolation in the 2-degree profile) in every bin,
        as flux (stellar-flux units) or brightness temperature (K, ``what='temperature'``)."""
        if what == 'flux':
            prof = self.profiles
        elif what == 'temperature':
            if self.temperature is None:
                raise ValueError('No temperatures: make the cube with teff_star or stellar_flux.')
            prof = self.temperature['profiles']
        else:
            raise ValueError("what: 'flux' or 'temperature'.")
        x = (float(lon) + 180.) % 360. - 180.
        lonp = np.r_[self.profile_lon, self.profile_lon[0] + 360.]
        vals = np.concatenate([prof, prof[..., :1]], axis=-1)
        v = np.apply_along_axis(lambda r: np.interp(x, lonp, r), -1, vals)
        a, m, c = np.nanpercentile(v, _PCT, axis=1)
        return self.wave, m, c - m, m - a

    # ------------------------------------------------------------------
    def save(self, fname):
        """Write the cube to an ``.npz`` file (:meth:`load` reads it)."""
        import json
        arrays = {k: getattr(self, k) for k in self._ARRAYS}
        arrays.update({f'q__{k}': v for k, v in self.quantities.items()})
        if self.temperature is not None:
            arrays.update({f'T__{k}': v for k, v in self.temperature.items()})
        np.savez_compressed(fname, meta=np.asarray(json.dumps(self.meta, default=str)), **arrays)

    @classmethod
    def load(cls, fname):
        import json
        with np.load(fname) as f:
            kw = {k: f[k] for k in cls._ARRAYS}
            kw['quantities'] = {k[3:]: f[k] for k in f.files if k.startswith('q__')}
            T = {k[3:]: f[k] for k in f.files if k.startswith('T__')}
            kw['temperature'] = T or None
            kw['meta'] = json.loads(str(f['meta']))
        return cls(**kw)

    def __repr__(self):
        return (f'MapCube({len(self.wave)} bins, {self.wave_lo.min():.3g}-{self.wave_hi.max():.3g} um, '
                f'{self.lat.size}x{self.lon.size} grid, temperatures {"yes" if self.temperature else "no"})')


def map_from_fit(fit, planet='p1', dataset=None, nsamples=2000, step=2., seed=0):
    """:class:`MapPosterior` of a fitted map (``dataset``: whose pixel priors and orbit
    to use when they are per dataset; default the first dataset with the map)."""
    import jax
    import jax.numpy as jnp
    maps = getattr(fit, 'planet_maps', None) or {}
    if planet not in maps:
        raise ValueError(f'This fit has no planet map for {planet}.')
    m = fit.jax_model
    names = [dataset] if dataset is not None else m.names
    ds = next((n for n in names if any('map' in q and q['tag'] == planet
                                       for q in m.config[n]['planets'])), None)
    if ds is None:
        raise ValueError(f'No dataset with a map of {planet}.')
    pp = next(q for q in m.config[ds]['planets'] if q.get('tag') == planet)
    ev = fit.evaluator
    x = ev.draws(nsamples)
    n = int(planet[1:])
    geo = jax.jit(jax.vmap(lambda q: m.geometry(m.params(q), ds, n)))(jnp.asarray(x))
    pix = jax.jit(jax.vmap(lambda q: jnp.stack([m.params(q)[k] for k in pp['map']['names']])))(jnp.asarray(x))
    return MapPosterior(maps[planet], np.asarray(pix), np.asarray(geo['inc']), np.asarray(geo['p']), step=step)
