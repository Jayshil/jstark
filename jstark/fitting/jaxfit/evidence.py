"""Model comparison for JAX fits: BIC and the evidence by importance sampling.

* :func:`max_loglike`: the maximum log-likelihood, from the best posterior draw refined
  with L-BFGS (gradients from JAX), for the BIC ``k ln n - 2 ln L_max``.
* :func:`importance_lnz`: ``ln Z`` by importance sampling with a proposal fitted to the
  posterior draws (NUTS + IS). In the unconstrained space ``z`` of the samplers the
  posterior density is ``exp(log_density(z)) / Z`` with the prior normalised, so ``Z =
  E_q[exp(log_density(z)) / q(z)]``. The proposal is a mixture of a multivariate
  Student-t at the posterior mean and covariance (``scale`` x wider) and a defensive,
  wider Student-t (weight ``defensive``). Diagnostics: effective sample size, largest
  normalised weight and the Pareto ``k`` of the largest weights (PSIS; ``k > 0.7``: the
  estimate is unreliable). Importance sampling cannot find modes the posterior draws
  missed (fitting_notes 5.18).

Fits that drop draws after sampling (planet maps with ``positive='reject'``) pass
``accept``, a function of the constrained draws ``(n, ndim) -> (n,)`` booleans: the
maximum likelihood is taken over accepted points (``penalty`` steers the refinement), and
the importance weights of rejected proposals are zero, so ``lnZ`` is ``ln`` of the
evidence integral restricted to accepted parameters (the caller divides by the prior's
accepted fraction).
"""
import math

import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ['max_loglike', 'importance_lnz', 'bic']


def _z_draws(model, results):
    # all draws of the chains: the proposal follows the sampled (unconstrained) posterior
    x = results.samples.reshape(-1, results.samples.shape[-1])
    ps = model.prior_set
    return np.array([ps.unconstrain(xi) for xi in x])


def max_loglike(model, results, maxiter=2000, penalty=None, accept=None):
    """``(ln L_max, x_max)``: the largest log-likelihood of the posterior draws, refined by
    L-BFGS on the log-likelihood (in the unconstrained space). ``penalty(x)`` (JAX) is added
    to the log-likelihood during the refinement; a refined point that ``accept`` rejects is
    not used."""
    from scipy.optimize import minimize
    x, ll = results.flat()
    i = int(np.nanargmax(ll))
    z0 = model.prior_set.unconstrain(x[i])

    def objective(z):
        q = model.prior_set.constrain(z)[0]
        v = model._log_likelihood(q, model.data)
        return -(v + penalty(q)) if penalty is not None else -v
    f = jax.jit(jax.value_and_grad(objective))

    def fun(z):
        v, g = f(jnp.asarray(z))
        v, g = float(v), np.asarray(g, float)
        if not np.isfinite(v):
            return 1e300, np.zeros_like(g)
        return v, g
    r = minimize(fun, z0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter))
    best, xb = float(ll[i]), x[i]
    xr = np.asarray(model.prior_set.constrain(jnp.asarray(r.x))[0])
    lr = float(model._log_likelihood(jnp.asarray(xr), model.data))
    if np.isfinite(lr) and lr > best and (accept is None or bool(accept(xr[None])[0])):
        best, xb = lr, xr
    return best, xb


def bic(model, results, lnl_max=None):
    """``k ln n - 2 ln L_max`` (``k`` free parameters, ``n`` data points) and the parts."""
    if lnl_max is None:
        lnl_max, _ = max_loglike(model, results)
    k = model.prior_set.ndim
    n = sum(int(d['t'].size) for d in model.data.values())
    n += sum(int(d['t'].size) for d in getattr(model, 'rv_data', {}).values())
    return dict(bic=k * math.log(n) - 2. * lnl_max, lnl_max=lnl_max, k=k, n=n)


def _mvt_logpdf(z, mu, L, df):
    d = z.shape[-1]
    sol = jax.scipy.linalg.solve_triangular(L, (z - mu).T, lower=True).T
    m = jnp.sum(sol ** 2, axis=-1)
    logdet = jnp.sum(jnp.log(jnp.diag(L)))
    return (jax.scipy.special.gammaln(0.5 * (df + d)) - jax.scipy.special.gammaln(0.5 * df)
            - 0.5 * d * jnp.log(df * jnp.pi) - logdet - 0.5 * (df + d) * jnp.log1p(m / df))


def _pareto_k(lw):
    """Pareto k of the largest weights (Vehtari et al. 2015/2024: tail of M = min(n/5,
    3 sqrt(n)) weights, generalised Pareto fit of the exceedances)."""
    from scipy.stats import genpareto
    n = lw.size
    M = int(min(n / 5., 3. * math.sqrt(n)))
    w = np.exp(lw - lw.max())
    srt = np.sort(w)
    tail, u = srt[-M:], srt[-M - 1]
    try:
        k, _, _ = genpareto.fit(tail - u, floc=0.)
    except Exception:
        return float('nan')
    return float(k)


def importance_lnz(model, results, nsamples=40000, df=5., scale=1.5, defensive=0.1, def_scale=3.,
                   seed=0, batch=512, accept=None):
    """``ln Z`` of a JAX fit by importance sampling from its posterior draws.

    Returns a dict: ``lnZ``, ``lnZerr`` (from the weight variance), ``ess``,
    ``max_weight`` (largest normalised weight), ``pareto_k``, ``nsamples``; with
    ``accept``, also ``accepted`` (fraction of the weight on accepted proposals).
    """
    zs = _z_draws(model, results)
    mu = zs.mean(axis=0)
    C = np.cov(zs, rowvar=False) + 1e-12 * np.eye(zs.shape[1])
    L = np.linalg.cholesky(C)
    rng = np.random.default_rng(seed)
    d = zs.shape[1]
    nd = rng.binomial(nsamples, defensive)

    def mvt(n, s, nu):
        g = rng.chisquare(nu, n) / nu
        return mu + (rng.normal(size=(n, d)) @ (s * L).T) / np.sqrt(g)[:, None]
    z = np.concatenate([mvt(nsamples - nd, scale, df), mvt(nd, def_scale * scale, 3.)])
    zj = jnp.asarray(z)
    lq = jnp.logaddexp(math.log(1. - defensive) + _mvt_logpdf(zj, jnp.asarray(mu), jnp.asarray(scale * L), df),
                       math.log(defensive) + _mvt_logpdf(zj, jnp.asarray(mu), jnp.asarray(def_scale * scale * L), 3.))
    f = jax.jit(jax.vmap(lambda q: model._log_density(q, model.data)))
    lp = []
    for i in range(0, nsamples, batch):
        zc = z[i:i + batch]
        k = len(zc)
        if k < batch:
            zc = np.concatenate([zc, np.repeat(zc[-1:], batch - k, axis=0)])
        lp.append(np.asarray(f(jnp.asarray(zc)))[:k])
    lp = np.concatenate(lp)
    lw = np.where(np.isfinite(lp), lp - np.asarray(lq), -np.inf)
    frac = None
    if accept is not None:
        cons = jax.jit(jax.vmap(lambda q: model.prior_set.constrain(q)[0]))
        xs = np.concatenate([np.asarray(cons(jnp.asarray(z[i:i + batch]))) for i in range(0, nsamples, batch)])
        ok = np.asarray(accept(xs), bool)
        w_all = np.exp(lw - np.max(lw))
        frac = float(np.sum(w_all[ok]) / np.sum(w_all))
        lw = np.where(ok, lw, -np.inf)
    lnz = float(logsumexp(lw) - math.log(nsamples))
    w = np.exp(lw - lw.max())
    ess = float(w.sum() ** 2 / np.sum(w ** 2))
    wn = w / w.sum()
    # relative standard error of the mean weight -> error of ln Z
    rel = float(np.std(w) / (np.mean(w) * math.sqrt(nsamples)))
    out = dict(lnZ=lnz, lnZerr=rel, ess=ess, max_weight=float(wn.max()),
               pareto_k=_pareto_k(lw[np.isfinite(lw)]), nsamples=int(nsamples))
    if frac is not None:
        out['accepted'] = frac
    return out
