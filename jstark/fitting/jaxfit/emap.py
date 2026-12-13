"""Eclipse mapping in JAX: the planet as a spherical-harmonic map (starry).

The planet's emission is a map ``I(lat, lon)`` expanded in spherical harmonics up to
degree ``lmax`` (starry, Luger et al. 2019), computed with ``jaxoplanet.starry``: the
disk-integrated flux of the rotating planet, and its occultation by the star during
the eclipse, are analytic functions of the harmonic coefficients.

Conventions (checked in ``jstark/tests/test_emap.py``):

* The planet rotates synchronously: once per orbit, prograde, about the orbit normal
  (``north``). Longitude 0 is the substellar point at every orbital phase of a
  circular orbit; longitudes are positive towards the **east**, the direction of
  rotation, so an eastward hot spot is seen before the eclipse.
* Latitudes are positive towards the orbit normal. With ``i < 90 deg`` that is the
  pole tilted towards the observer; photometry cannot tell ``i`` from ``180 - i``,
  so the sign of a latitude is a convention, its size is measured.
* Flux unit: the coefficients are in units of the stellar flux (``F_p / F_*``): a
  uniform map with ``Y00 = x`` gives a planet flux ``x``. Map values ("pixel units")
  are ``pi`` times starry's intensity: a uniform map of value ``x`` everywhere has the
  disk-integrated flux ``x``. So a map value reads as "the planet-to-star flux if the
  whole planet were this bright".
* Geometry: the star's position relative to the planet comes from the batman orbit
  (:func:`.orbit.sky_position`), in planet radii; the star's radius is ``1 / p``. The
  map's rotation angle is ``theta = pi + 2 pi (t - t0) / P`` (``t0``: transit), its
  inclination the orbital inclination, its obliquity 0. For eccentric orbits the map
  still rotates uniformly with the orbital period (substellar point at longitude 0 at
  the transit).

Speed: the flux of the rotating map without occultation is a trigonometric polynomial
of degree ``lmax`` in ``theta``, so it is computed exactly from ``2 lmax + 1``
evaluations; the occultation (the expensive part) is computed only for the points in
fixed windows around the eclipses (:func:`window_mask`). A parameter vector whose
eclipse falls outside the windows is rejected (``valid`` False).
"""
import math

import numpy as np

import jax
import jax.numpy as jnp

from . import orbit

__all__ = ['ylm_indices', 'ylm_names', 'basis_matrix', 'rest_vectors', 'rotational_flux',
           'planet_flux', 'window_mask', 'phase_curve', 'map_values']


def ylm_indices(lmax):
    """``[(l, m), ...]`` in starry's order (``n = l^2 + l + m``)."""
    return [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]


def ylm_names(lmax):
    """Names of the coefficients: ``Y00``, ``Y1m1``, ``Y10``, ``Y11``, ... (``m`` for minus)."""
    return [f'Y{l}{"m" if m < 0 else ""}{abs(m)}' for l, m in ylm_indices(lmax)]


def _starry():
    from jaxoplanet.starry.surface import Surface
    from jaxoplanet.starry.ylm import Ylm
    from jaxoplanet.starry.light_curves import surface_light_curve
    return Surface, Ylm, surface_light_curve


def _surface(y, inc=0.5 * np.pi):
    Surface, Ylm, _ = _starry()
    return Surface(y=Ylm.from_dense(y, normalize=False), inc=inc, obl=0., normalize=False)


def rest_vectors(lat, lon):
    """Unit vectors of planet coordinates (degrees) in starry's rest frame: pole ``+y``,
    longitude 0 (substellar) ``+z``, east ``+x``."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)


def basis_matrix(lmax, lat, lon):
    """``(npoints, ncoef)``: map value (pixel units, ``pi`` x intensity) of every
    spherical harmonic at the planet coordinates ``lat``, ``lon`` (degrees)."""
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    x, y, z = (jnp.asarray(v.ravel()) for v in rest_vectors(lat, lon))
    n = (lmax + 1) ** 2
    out = np.zeros((x.size, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = 1.
        out[:, k] = np.pi * np.asarray(_surface(jnp.asarray(e))._intensity(x, y, z, theta=0.))
    return out


def map_values(y, B):
    """Map values ``y @ B.T`` (``y``: ``(..., ncoef)``; ``B``: :func:`basis_matrix`)."""
    return np.asarray(y) @ np.asarray(B).T


def rotational_flux(y, inc, theta, lmax):
    """Disk-integrated flux of the unocculted map at rotation angles ``theta``.

    Exact: the flux is a trigonometric polynomial of degree ``lmax`` in ``theta``,
    obtained from ``2 lmax + 1`` equally spaced evaluations.
    """
    _, _, slc = _starry()
    K = 2 * lmax + 1
    thk = 2. * np.pi * np.arange(K) / K
    surf = _surface(y, inc)
    fk = jax.vmap(lambda th: slc(surf, theta=th))(jnp.asarray(thk))
    out = jnp.mean(fk) * jnp.ones_like(theta)
    for m in range(1, lmax + 1):
        a = 2. / K * jnp.sum(fk * np.cos(m * thk))
        b = 2. / K * jnp.sum(fk * np.sin(m * thk))
        out = out + a * jnp.cos(m * theta) + b * jnp.sin(m * theta)
    return out


def _star_from_planet(t, t0, per, a, cosi, ecc, w_rad, p):
    X, Y, Z = orbit.sky_position(t, t0, per, a, cosi, ecc, w_rad)
    return -X / p, -Y / p, -Z / p


def rotation_angle(t, t0, per):
    """starry rotation angle of the synchronously rotating map (``pi`` at the transit)."""
    return jnp.pi + 2. * jnp.pi * (t - t0) / per


def planet_flux(y, t, t0, per, a, cosi, ecc, w_rad, p, lmax, window=None, order=20):
    """Planet flux (units of the stellar flux) at times ``t`` and whether the eclipse
    stays inside the windows.

    Parameters
    ----------
    y : array
        ``(ncoef,)`` harmonic coefficients (flux units).
    t : array
        Times (any shape; flattened inside). Light-travel delays must already be
        applied (pass the delayed times).
    window : array of int or None
        Indices (into ``t.ravel()``) of the points where the star may occult the
        planet; None: every point.

    Returns
    -------
    flux : array (shape of ``t``)
    valid : bool
        False if the star overlaps the planet at a point outside the windows.
    """
    _, _, slc = _starry()
    shape = t.shape
    tf = t.ravel()
    inc = jnp.arccos(jnp.clip(cosi, -1., 1.))
    theta = rotation_angle(tf, t0, per)
    f = rotational_flux(y, inc, theta, lmax)
    xs, ys, zs = _star_from_planet(tf, t0, per, a, cosi, ecc, w_rad, p)
    r = 1. / p
    surf = _surface(y, inc)
    # Inside total occultation the flux is 0, but starry's second derivatives there are NaN
    # (the first are fine): give those points a dummy position clear of the star and set 0,
    # so Hessians (the Laplace whitening of NUTS) stay finite.
    full = (xs ** 2 + ys ** 2 <= (r - 1.) ** 2) & (zs > 0.)
    xs_ = jnp.where(full, r + 3., xs)
    ys_ = jnp.where(full, 0., ys)

    def occ(x_, y_, z_, th, full_):
        v = slc(surf, r=r, x=x_, y=y_, z=z_, theta=th, order=order)
        return jnp.where(full_, 0., v)
    if window is None:
        f = jax.vmap(occ)(xs_, ys_, zs, theta, full)
        valid = jnp.asarray(True)
    else:
        w = jnp.asarray(window)
        if w.size:
            f = f.at[w].set(jax.vmap(occ)(xs_[w], ys_[w], zs[w], theta[w], full[w]))
        overlap = (xs ** 2 + ys ** 2 < (1. + r) ** 2) & (zs > 0.)
        inside = jnp.zeros(tf.shape, bool)
        if w.size:
            inside = inside.at[w].set(True)
        valid = ~jnp.any(overlap & ~inside)
    return f.reshape(shape), valid


def window_mask(t, t0, per, a, cosi, ecc, w_rad, p, margin):
    """Points (of ``t``, any shape, flattened) within ``margin`` days of an occultation of
    the planet by the star for the given orbit (NumPy booleans)."""
    tf = np.asarray(t, float).ravel()
    X, Y, Z = (np.asarray(v) for v in orbit.sky_position(jnp.asarray(tf), t0, per, a, cosi, ecc, w_rad))
    d = np.hypot(X, Y)
    # the sky speed near conjunction, in stellar radii per day, sets the margin in radii
    speed = 2. * np.pi * float(a) / float(per) * (1. + float(ecc)) / math.sqrt(1. - float(ecc) ** 2)
    return (d < 1. + float(p) + speed * float(margin)) & (Z < 0.)


def phase_curve(y, inc, phase):
    """Disk-integrated planet flux (no occultation) at orbital phases ``phase`` (0 at the
    transit, 0.5 at the eclipse) for coefficients ``y`` (``(ncoef,)``)."""
    lmax = int(round(math.sqrt(y.shape[-1]))) - 1
    return rotational_flux(y, inc, jnp.pi + 2. * jnp.pi * jnp.asarray(phase), lmax)
