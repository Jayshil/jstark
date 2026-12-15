"""Plots of eclipse-map fits (:class:`~jstark.fitting.BroadbandFit` with ``planet_map``).

Every function takes the fit and draws on new or given axes; maps come from
:meth:`BroadbandFit.planet_map` (posterior draws on a grid). Longitudes are positive
east (the hot spot of a superrotating atmosphere is at positive longitude), latitudes
positive towards the orbit normal (a convention: photometry cannot tell north from
south).
"""
import numpy as np

import matplotlib.pyplot as plt

__all__ = ['plot_map', 'plot_map_summary', 'plot_disk', 'plot_hotspot', 'plot_lon_profile',
           'plot_eclipse_signal', 'eclipse_signal', 'plot_hotspot_spectrum', 'plot_map_grid',
           'plot_longitude_spectra']


def _edges(c):
    d = np.diff(c)
    return np.r_[c[0] - d[0] / 2, c[:-1] + d / 2, c[-1] + d[-1] / 2]


def _field(mp, what, **tb):
    if what == 'median':
        return mp.median_map() * 1e6, 'Map value (ppm of the stellar flux)'
    if what == 'sd':
        return mp.sd_map() * 1e6, 'Standard deviation (ppm)'
    if what == 'snr':
        return mp.median_map() / mp.sd_map(), 'Median / standard deviation'
    if what == 'temperature':
        T = mp.temperature_maps(**tb)
        return np.nanmedian(T, axis=0), 'Brightness temperature (K)'
    if what == 'temperature_sd':
        T = mp.temperature_maps(**tb)
        return np.nanstd(T, axis=0), 'Brightness temperature s.d. (K)'
    raise ValueError(f'what={what!r}')


def _contours(ax, x, y, F, n=6):
    """White contour lines at ``n`` levels strictly inside the data range. Empty contour
    paths (a level with no line) make the geographic projections fail when drawn, so
    they are replaced by a single point."""
    from matplotlib.path import Path
    lo, hi = np.nanmin(F), np.nanmax(F)
    if not hi > lo:
        return None
    cs = ax.contour(x, y, F, levels=np.linspace(lo, hi, n + 2)[1:-1], colors='w', linewidths=0.5, alpha=0.6)
    paths = cs.get_paths()
    if any(len(p.vertices) == 0 for p in paths):
        cs.set_paths([p if len(p.vertices) else Path(np.zeros((1, 2))) for p in paths])
    return cs


def plot_map(fit, planet='p1', what='median', projection='mollweide', ax=None, cmap='inferno',
             hotspot=True, contours=True, mp=None, colorbar=True, vmin=None, vmax=None, **tb):
    """One map of the posterior: ``what`` = ``'median'``, ``'sd'``, ``'snr'``,
    ``'temperature'`` or ``'temperature_sd'`` (``tb``: ``wave``, ``response``,
    ``teff_star`` or ``stellar_flux`` of :meth:`MapPosterior.temperature_maps`).
    ``projection``: ``'mollweide'`` or ``'rect'`` (longitude-latitude). Marks the
    substellar point (+) and the posterior hot spot (median and 68% range)."""
    mp = mp or fit.planet_map(planet)
    F, label = _field(mp, what, **tb)
    if ax is None:
        fig = plt.figure(figsize=(7, 4))
        ax = fig.add_subplot(111, projection=None if projection == 'rect' else projection)
    lo_e, la_e = _edges(mp.lon), _edges(mp.lat)
    if projection == 'rect':
        X, Y, sc = lo_e, la_e, 1.
    else:
        X, Y, sc = np.radians(lo_e), np.radians(la_e), np.pi / 180.
    pc = ax.pcolormesh(X, Y, F, cmap=cmap, shading='flat', vmin=vmin, vmax=vmax, rasterized=True)
    if contours and what in ('median', 'temperature') and np.isfinite(F).any():
        _contours(ax, mp.lon * sc, mp.lat * sc, F)
    if hotspot:
        q = mp.quantities
        lo, la = np.median(q['hotspot_lon']), np.median(q['hotspot_lat'])
        elo = np.percentile(q['hotspot_lon'], [15.865, 84.135])
        ela = np.percentile(q['hotspot_lat'], [15.865, 84.135])
        ax.errorbar([lo * sc], [la * sc], xerr=[[(lo - elo[0]) * sc], [(elo[1] - lo) * sc]],
                    yerr=[[(la - ela[0]) * sc], [(ela[1] - la) * sc]], fmt='o', color='c', ms=4,
                    mec='k', label='hot spot')
        ax.plot([0], [0], '+', color='w', ms=10, mew=1.5, label='substellar point')
    if projection == 'rect':
        ax.set_xlabel('Longitude (deg, east positive)')
        ax.set_ylabel('Latitude (deg)')
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
    else:
        ax.grid(True, color='0.6', lw=0.4, alpha=0.6)
        ax.set_xticklabels([])
    if colorbar:
        plt.colorbar(pc, ax=ax, orientation='horizontal', pad=0.06, fraction=0.06, label=label)
    return ax


def plot_map_summary(fit, planet='p1', mp=None, **tb):
    """Median map, its standard deviation and median/sd (Mollweide), and the
    brightness-temperature map when ``tb`` is given."""
    mp = mp or fit.planet_map(planet)
    whats = ['median', 'sd', 'snr'] + (['temperature'] if tb else [])
    fig = plt.figure(figsize=(5.2 * len(whats), 3.8))
    for i, w in enumerate(whats):
        ax = fig.add_subplot(1, len(whats), i + 1, projection='mollweide')
        plot_map(fit, planet, w, ax=ax, mp=mp, hotspot=w in ('median', 'temperature'),
                 cmap='viridis' if w in ('sd', 'snr') else 'inferno', **(tb if 'temp' in w else {}))
        ax.set_title({'median': 'Median map', 'sd': 'Uncertainty', 'snr': 'Median / uncertainty',
                      'temperature': 'Brightness temperature'}[w], fontsize=10)
    fig.tight_layout()
    return fig


def _disk_image(mp, y, inc_deg, phase, res=200):
    """Map seen by the observer at orbital ``phase`` (0 transit, 0.5 eclipse): an image of
    the visible hemisphere (NaN outside the disk)."""
    g = (np.arange(res) + 0.5) / res * 2 - 1
    X, Y = np.meshgrid(g, g)
    ok = X ** 2 + Y ** 2 < 1
    Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, None))
    i = np.radians(inc_deg)
    th = np.pi + 2 * np.pi * phase
    # sky = R_x(pi/2 - i) R_y(theta) rest  ->  rest = R_y(-theta) R_x(i - pi/2) sky
    a = i - np.pi / 2
    v = np.stack([X, Y, Z], -1)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(-th), 0, np.sin(-th)], [0, 1, 0], [-np.sin(-th), 0, np.cos(-th)]])
    r = v @ (Ry @ Rx).T
    lat = np.degrees(np.arcsin(np.clip(r[..., 1], -1, 1)))
    lon = np.degrees(np.arctan2(r[..., 0], r[..., 2]))
    img = mp.emap.values(y, lat, lon)
    return np.where(ok, img, np.nan)


def plot_disk(fit, planet='p1', phases=(0.25, 0.4, 0.5, 0.6, 0.75), mp=None, cmap='inferno'):
    """The median map as the observer sees it at several orbital phases (0: transit,
    0.5: eclipse); same colour scale in every panel."""
    mp = mp or fit.planet_map(planet)
    y = np.median(mp.y, axis=0)
    inc = float(np.median(mp.inc))
    imgs = [_disk_image(mp, y, inc, ph) * 1e6 for ph in phases]
    vmin = min(np.nanmin(im) for im in imgs)
    vmax = max(np.nanmax(im) for im in imgs)
    fig, axs = plt.subplots(1, len(phases), figsize=(2.4 * len(phases), 2.8))
    for ax, im, ph in zip(np.atleast_1d(axs), imgs, phases):
        pc = ax.imshow(im, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, extent=(-1, 1, -1, 1))
        ax.set_title(f'phase {ph:.2f}', fontsize=9)
        ax.axis('off')
    fig.colorbar(pc, ax=axs, shrink=0.8, label='Map value (ppm)')
    return fig


def plot_hotspot(fit, planet='p1', mp=None, ax=None, color='C0', label=None):
    """Posterior of the hot-spot position (longitude east, latitude), with the
    latitude-averaged longitude as a band."""
    mp = mp or fit.planet_map(planet)
    q = mp.quantities
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(q['hotspot_lon'], q['hotspot_lat'], '.', ms=2, alpha=0.3, color=color, label=label)
    lo = np.percentile(q['hotspot_lonmean'], [15.865, 50, 84.135])
    ax.axvspan(lo[0], lo[2], color=color, alpha=0.15)
    ax.axvline(lo[1], color=color, lw=1, ls='--')
    ax.axvline(0, color='0.5', lw=0.6)
    ax.axhline(0, color='0.5', lw=0.6)
    ax.set_xlabel('Hot-spot longitude (deg east)')
    ax.set_ylabel('Hot-spot latitude (deg)')
    return ax


def plot_lon_profile(fit, planet='p1', mp=None, ax=None, color='C0', label=None):
    """Latitude-averaged map (``cos(lat)`` weights) against longitude: median and 68%."""
    mp = mp or fit.planet_map(planet)
    lon, prof = mp.lon_profile
    lo, md, hi = np.percentile(prof * 1e6, [15.865, 50, 84.135], axis=0)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    ax.fill_between(lon, lo, hi, color=color, alpha=0.3, lw=0)
    ax.plot(lon, md, color=color, label=label)
    ax.axvline(0, color='0.5', lw=0.6)
    ax.set_xlim(-180, 180)
    ax.set_xlabel('Longitude (deg east)')
    ax.set_ylabel('Latitude-averaged map (ppm)')
    return ax


def eclipse_signal(fit, name, planet='p1', t=None, nsamples=500):
    """The eclipse-mapping signal of dataset ``name`` per posterior draw: the map's
    flux minus a uniform-brightness eclipse of the same phase curve
    (``JaxModel.map_parts``), at times ``t`` (default the data times). Returns
    ``(t, samples (nsamples, nt))`` in stellar-flux units."""
    import jax
    import jax.numpy as jnp
    m = fit.jax_model
    ev = fit.evaluator
    if t is None:
        t = np.sort(ev.data(name)[0])
    tj = jnp.asarray(np.asarray(t, float))
    f = jax.jit(jax.vmap(lambda q: (lambda d: d['planet'] - d['uniform'])(
        m.map_parts(m.params(q), name, tj, planet))))
    x = ev.draws(nsamples)
    out = [np.asarray(f(jnp.asarray(x[i:i + 50]))) for i in range(0, len(x), 50)]
    return np.asarray(t), np.concatenate(out)


def plot_eclipse_signal(fit, name, planet='p1', binsize=10. / 1440, window=1.6 / 24, nsamples=500,
                        axs=None, color='C0'):
    """Eclipse-mapping signal around every eclipse of dataset ``name``.

    Upper panels: the residuals of the data from the map model, plus the map's signal
    (``data - (model - signal)``): what a phase-curve model with a uniform-disk eclipse
    leaves; binned to ``binsize`` days, with the signal (median and 68%). Lower panels:
    the residuals of the full map model.
    """
    r = fit.residuals(name, nsamples=nsamples)
    t = r['t']
    ts, sig = eclipse_signal(fit, name, planet, t=t, nsamples=nsamples)
    smed = np.median(sig, axis=0)
    orb = fit.evaluator.orbit(planet, name)
    P, tsec = orb['P'], orb['t0'] + orb['eclipse_phase'] * orb['P']
    n = np.arange(np.floor((t.min() - tsec) / P) - 1, np.ceil((t.max() - tsec) / P) + 2)
    centres = [tsec + k * P for k in n if np.any(np.abs(t - (tsec + k * P)) < 0.5 * window)]
    if axs is None:
        fig, axs = plt.subplots(2, len(centres), figsize=(5 * len(centres), 5), sharex=True, squeeze=False,
                                gridspec_kw=dict(height_ratios=[2, 1]))
    for j, tc in enumerate(centres):
        sel = np.abs(t - tc) < window
        dt = (t[sel] - tc) * 24.
        y = (r['resid'][sel] + smed[sel]) * 1e6
        edges = np.arange(dt.min(), dt.max() + binsize * 24, binsize * 24)
        k = np.digitize(dt, edges)
        bx = np.array([dt[k == i].mean() for i in np.unique(k)])
        by = np.array([y[k == i].mean() for i in np.unique(k)])
        be = np.array([y[k == i].std() / np.sqrt(max(1, (k == i).sum() - 1)) for i in np.unique(k)])
        a = axs[0, j]
        a.errorbar(bx, by, be, fmt='o', ms=3, color='k', alpha=0.7, label='data - (map model - signal)')
        lo, hi = np.percentile(sig[:, sel] * 1e6, [15.865, 84.135], axis=0)
        a.fill_between(dt, lo, hi, color=color, alpha=0.3, lw=0)
        a.plot(dt, smed[sel] * 1e6, color=color, label='map - uniform eclipse')
        a.axhline(0, color='0.5', lw=0.6)
        a.set_title(f'Eclipse at BJD {tc:.3f}', fontsize=9)
        if j == 0:
            a.set_ylabel('Signal (ppm)')
            a.legend(fontsize=7)
        b = axs[1, j]
        ry = r['resid'][sel] * 1e6
        rb = np.array([ry[k == i].mean() for i in np.unique(k)])
        b.errorbar(bx, rb, be, fmt='o', ms=3, color='k', alpha=0.7)
        b.axhline(0, color='0.5', lw=0.6)
        b.set_xlabel('Hours from mid-eclipse')
        if j == 0:
            b.set_ylabel('Residuals (ppm)')
    return axs



# ---------------------------------------------------------------------- spectroscopic maps
_QLABEL = {'hotspot_lonmean': 'Hot spot, latitude-averaged (deg east)',
           'hotspot_lon': 'Hot-spot longitude (deg east)', 'hotspot_lat': 'Hot-spot latitude (deg)',
           'offset': 'Phase-curve offset (deg east)', 'fday': 'Dayside flux (ppm)',
           'fnight': 'Nightside flux (ppm)', 'amp': 'Phase-curve amplitude (ppm)', 'map_min': 'Map minimum (ppm)'}
_PPM = ('fday', 'fnight', 'fmax', 'fmin', 'amp', 'map_min')


def plot_hotspot_spectrum(cube, quantities=('hotspot_lonmean', 'offset'), white=None, ax=None,
                          colors=('C0', 'C1')):
    """Per-bin quantities of a :class:`~jstark.fitting.maps.MapCube` against wavelength
    (median and 68 %; default the latitude-averaged hot spot and the phase-curve offset).
    ``white``: the white-light :class:`MapPosterior` (or a fit with a map), drawn as
    bands of the same quantities."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.8))
    if white is not None and not hasattr(white, 'quantities'):
        white = white.planet_map(cube.meta.get('planet', 'p1'))
    xerr = [cube.wave - cube.wave_lo, cube.wave_hi - cube.wave]
    for k, (name, c) in enumerate(zip(quantities, colors)):
        sc = 1e6 if name in _PPM else 1.
        w, m, ep, em = cube.quantity(name)
        ax.errorbar(w + 0.03 * k, m * sc, yerr=[em * sc, ep * sc], xerr=xerr if k == 0 else None, fmt='o',
                    color=c, ms=4, capsize=0, label=_QLABEL.get(name, name))
        if white is not None:
            lo, md, hi = np.percentile(white.quantities[name] * sc, [15.865, 50, 84.135])
            ax.axhspan(lo, hi, color=c, alpha=0.12, lw=0)
            ax.axhline(md, color=c, lw=0.8, ls='--')
    if all(n not in _PPM for n in quantities):
        ax.axhline(0, color='0.5', lw=0.6)
    ax.set_xlabel('Wavelength (micron)')
    ax.set_ylabel('deg east' if all(n not in _PPM for n in quantities) else 'ppm')
    ax.legend(fontsize=8, frameon=False)
    return ax


def plot_map_grid(cube, what='flux', ncols=4, projection='mollweide', cmap='inferno', common=None,
                  hotspot=True):
    """The median map of every bin of a :class:`~jstark.fitting.maps.MapCube`
    (``what='flux'`` in ppm or ``'temperature'`` in K), one panel per bin.
    ``common``: one colour scale for all panels (default: for temperatures only;
    fluxes differ between bins by the star's and planet's spectra)."""
    if what == 'flux':
        F, unit = cube.median * 1e6, 'ppm'
    elif what == 'temperature':
        if cube.temperature is None:
            raise ValueError('No temperatures: make the cube with teff_star or stellar_flux.')
        F, unit = cube.temperature['median'], 'K'
    else:
        raise ValueError("what: 'flux' or 'temperature'.")
    common = (what == 'temperature') if common is None else bool(common)
    vmin, vmax = (np.nanmin(F), np.nanmax(F)) if common else (None, None)
    nb = len(F)
    nrow = int(np.ceil(nb / ncols))
    rect = projection == 'rect'
    fig = plt.figure(figsize=(3.6 * min(ncols, nb), (2.6 if rect else 1.9) * nrow + (0.8 if common else 0.)),
                     layout='constrained')
    lo_e, la_e = _edges(cube.lon), _edges(cube.lat)
    X, Y, sc = (lo_e, la_e, 1.) if rect else (np.radians(lo_e), np.radians(la_e), np.pi / 180.)
    pc = None
    for i in range(nb):
        ax = fig.add_subplot(nrow, min(ncols, nb), i + 1, projection=None if rect else projection)
        pc = ax.pcolormesh(X, Y, F[i], cmap=cmap, shading='flat', vmin=vmin, vmax=vmax, rasterized=True)
        if np.isfinite(F[i]).any():
            _contours(ax, cube.lon * sc, cube.lat * sc, F[i])
        if hotspot:
            hl = np.nanmedian(cube.quantities['hotspot_lon'][i])
            ha = np.nanmedian(cube.quantities['hotspot_lat'][i])
            ax.plot([hl * sc], [ha * sc], 'o', color='c', ms=4, mec='k')
        ax.plot([0], [0], '+', color='w', ms=8, mew=1.2)
        if rect:
            ax.set_xlim(-180, 180)
            ax.set_ylim(-90, 90)
        else:
            ax.grid(True, color='0.6', lw=0.4, alpha=0.6)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
        ax.set_title(f'{cube.wave_lo[i]:.3g}-{cube.wave_hi[i]:.3g} um', fontsize=9)
        if not common:
            plt.colorbar(pc, ax=ax, orientation='horizontal', pad=0.05, fraction=0.06, label=unit)
    if common and pc is not None:
        fig.colorbar(pc, ax=fig.axes, orientation='horizontal', shrink=0.5, aspect=40,
                     label=f'{"Brightness temperature" if what == "temperature" else "Map value"} ({unit})')
    return fig


def plot_longitude_spectra(cube, lons=(0., 90., 180., -90.), what='flux', ax=None, labels=None):
    """Spectra of the latitude-averaged map at fixed longitudes (default the substellar
    point, the evening (east) terminator, the antistellar point and the morning (west)
    terminator), as flux (ppm) or brightness temperature (K)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.8))
    names = {0.: 'substellar', 90.: 'east terminator', 180.: 'antistellar', -90.: 'west terminator'}
    sc = 1e6 if what == 'flux' else 1.
    for k, lon in enumerate(lons):
        w, m, ep, em = cube.longitude_spectrum(lon, what=what)
        lab = labels[k] if labels is not None else f'{lon:+.0f} deg ({names.get(float(lon), "")})'.replace(' ()', '')
        ax.errorbar(w + 0.02 * (k - len(lons) / 2), m * sc, yerr=[em * sc, ep * sc], fmt='o-', ms=3, lw=1,
                    capsize=0, label=lab)
    ax.set_xlabel('Wavelength (micron)')
    ax.set_ylabel('Latitude-averaged map (ppm)' if what == 'flux' else 'Brightness temperature (K)')
    ax.legend(fontsize=8, frameon=False, ncol=min(len(lons), 4), loc='lower center', bbox_to_anchor=(0.5, 1.0))
    return ax
