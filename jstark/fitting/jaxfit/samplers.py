"""Samplers of the JAX fits: NUTS from blackjax or numpyro.

Every sampler works on the unconstrained parameters ``z`` of a
:class:`~jstark.fitting.jaxfit.PriorSet` (``JaxModel.log_density``), so the
chains never hit a prior boundary.

Starting points (``init='map'``, default): the maximum of the posterior
from L-BFGS runs started at the prior centre and at ``nstart - 1`` prior
draws; each chain then starts at a draw from the Laplace approximation
around it. The samplers work in coordinates whitened by that approximation
(``u = L^-1 (z - z_map)``, ``L L^T`` the Laplace covariance), where all
scales are about 1. ``init='prior'`` starts the chains at prior draws
instead (whitened with the Hessian at the best of them).

Checkpoints (:mod:`.checkpoint`): with a folder, a run saves its state there
every ``checkpoint_every`` seconds (and on Ctrl-C) and the next run with the
same options continues from it. NUTS draws are then taken in
:data:`NUTS_CHUNKS` chunks (same draws as one piece).
"""
import contextlib
import time
import warnings

import numpy as np

import jax
import jax.numpy as jnp

from ..fit import JAX_SAMPLERS as SAMPLERS, jax_sampler_name as sampler_name

__all__ = ['SAMPLERS', 'OPTIONS', 'NSS_OPTIONS', 'options_of', 'sampler_name', 'check_run',
           'find_start', 'run_sampler', 'NUTS_CHUNKS']

# with checkpoints, the NUTS draws are taken in this many pieces (a checkpoint can follow each)
NUTS_CHUNKS = 10

# options of the JAX samplers and their defaults
# (target_accept 0.9 and a dense mass matrix: transit models curve sharply at the contact
# points, and b, a/R*, Rp/R* and the limb darkening are correlated; on a 600-point transit with a
# ramp, 0.8 and a diagonal mass gave 39 divergences and ESS ~120 for b and a, these ESS ~1200)
OPTIONS = dict(nchains=4, nwarmup=1000, nsamples=1000, seed=0, target_accept=0.9,
               max_tree_depth=10, dense_mass=True, chain_method='vectorized', init='map',
               nstart=8, progress=True, checkpoint_every=600.)


# options of the nested slice sampler (blackjax-nss); None: chosen from nlive and the dimension
NSS_OPTIONS = dict(nlive=500, num_delete=None, num_inner_steps=None, dlogz=0.01, max_steps=200000,
                   nsamples=None, seed=0, progress=True, checkpoint_every=600.)


def options_of(name):
    """Options and defaults of a JAX sampler."""
    return NSS_OPTIONS if name == 'blackjax-nss' else OPTIONS


def _check_options(options, name='blackjax-nuts'):
    defaults = options_of(name)
    out = dict(defaults)
    unknown = set(options) - set(defaults)
    if unknown:
        raise TypeError(f'Unknown option(s) of {name}: {sorted(unknown)} (available: {sorted(defaults)}).')
    out.update(options)
    if out['checkpoint_every'] is not None:
        out['checkpoint_every'] = float(out['checkpoint_every'])
        if not out['checkpoint_every'] > 0:
            raise ValueError('checkpoint_every must be positive (seconds), or None for no checkpoints.')
    if name == 'blackjax-nss':
        for k in ('nlive', 'num_delete', 'num_inner_steps', 'max_steps', 'nsamples'):
            if out[k] is not None:
                out[k] = int(out[k])
                if out[k] < 1:
                    raise ValueError(f'{k} must be positive.')
        if out['num_delete'] is not None and out['num_delete'] >= out['nlive']:
            raise ValueError('num_delete must be smaller than nlive.')
        if not float(out['dlogz']) > 0:
            raise ValueError('dlogz must be positive.')
        return out
    for k in ('nchains', 'nwarmup', 'nsamples', 'max_tree_depth', 'nstart'):
        out[k] = int(out[k])
        if out[k] < (0 if k == 'nwarmup' else 1):
            raise ValueError(f'{k} must be positive.')
    if not 0 < float(out['target_accept']) < 1:
        raise ValueError('target_accept must be between 0 and 1.')
    if out['chain_method'] not in ('vectorized', 'sequential'):
        raise ValueError("chain_method must be 'vectorized' (all chains at once) or 'sequential'.")
    return out


def check_run(sampler, options):
    """Standard sampler name and complete options; raises for unknown ones."""
    name = sampler_name(sampler)
    if name is None:
        raise ValueError(f'Unknown JAX sampler {sampler!r} (available: {list(SAMPLERS)}).')
    return name, _check_options(options, name)


# ----------------------------------------------------------------------
# Starting points
# ----------------------------------------------------------------------
def find_start(logdens, prior_set, rng, nstart=8, maxiter=3000, vg=None, hess=None, extra=None):
    """Maximum of ``logdens`` (unconstrained ``z``) from several L-BFGS starts.

    Returns ``(z, cov, info)``: the best point, the covariance of the
    Laplace approximation (None if the Hessian is not positive definite)
    and a dict with the log density of every start before and after.
    ``vg``, ``hess``: compiled value-and-gradient and Hessian of
    ``-logdens`` (batched fits share them; default: compiled here).
    ``extra``: more starting points (unconstrained ``z``), tried first.
    """
    from scipy.optimize import minimize

    if vg is None:
        vg = jax.jit(jax.value_and_grad(lambda z: -logdens(z)))

    def fun(z):
        v, g = vg(jnp.asarray(z))
        v, g = float(v), np.asarray(g, float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e300, np.zeros_like(z)
        return v, g

    starts = [np.asarray(z, float) for z in (extra or [])]
    nstart = nstart + len(starts)
    starts.append(prior_set.unconstrain(prior_set.centre()))
    draws = prior_set.sample(rng, 20 * nstart)
    for x in draws:
        if len(starts) >= nstart:
            break
        starts.append(prior_set.unconstrain(x))
    good, before = [], []
    for z in starts:
        v = fun(z)[0]
        if v < 1e300:
            good.append(z)
            before.append(-v)
    if not good:
        raise RuntimeError('The log-likelihood is -inf at the prior centre and at all prior '
                           'draws tried: check the priors (e.g. b > 1 + p everywhere, or a '
                           'non-linear function that returns NaN).')
    best, after = None, []
    for z in good:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = minimize(fun, z, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter))
        after.append(-float(r.fun))
        if best is None or r.fun < best.fun:
            best = r
    z = np.asarray(best.x, float)
    cov, pd = laplace_covariance(logdens, z, hess=hess)
    return z, cov, dict(logdensity_start=np.asarray(before), logdensity_end=np.asarray(after),
                        logdensity_max=-float(best.fun), hessian_positive_definite=pd)


def laplace_covariance(logdens, z, max_sd=10., hess=None):
    """Covariance of the Laplace approximation of ``logdens`` at ``z`` (unconstrained).

    The eigenvalues of the Hessian of ``-logdens`` are replaced by their
    absolute values and floored at ``1 / max_sd**2``, so the result is
    always positive definite (flat or curved-the-wrong-way directions get a
    width of at most ``max_sd``). Returns ``(cov, positive_definite)``.
    ``hess``: compiled Hessian of ``-logdens`` (default: compiled here).
    """
    if hess is None:
        hess = jax.jit(jax.hessian(lambda q: -logdens(q)))
    H = np.asarray(hess(jnp.asarray(z)), float)
    if not np.all(np.isfinite(H)):
        warnings.warn('The Hessian of the log density at the maximum is not finite: NUTS runs '
                      'without the Laplace whitening (unit scales), which can need very long '
                      'trajectories. Check the model for NaN second derivatives.')
        return np.eye(len(z)), False
    H = 0.5 * (H + H.T)
    w, V = np.linalg.eigh(H)
    pd = bool(w.min() > 0)
    w = np.maximum(np.abs(w), 1. / max_sd ** 2)
    cov = (V / w) @ V.T
    return 0.5 * (cov + cov.T), pd


def _initial_positions(logdens, prior_set, opts, rng, lp=None, vg=None, hess=None):
    """(nchains, ndim) starting points, the Laplace covariance (or None), its centre and a record.
    ``lp``, ``vg``, ``hess``: compiled log density, value-and-gradient and Hessian (batched fits)."""
    n = opts['nchains']
    lp = jax.jit(logdens) if lp is None else lp
    init = opts['init']
    info = {}
    if isinstance(init, str) and init == 'map':
        zmap, cov, info = find_start(logdens, prior_set, rng, nstart=opts['nstart'], vg=vg, hess=hess)
        out = []
        L = np.linalg.cholesky(cov)
        for _ in range(n):
            for _try in range(100):
                dz = L @ rng.standard_normal(zmap.size)
                if np.isfinite(float(lp(jnp.asarray(zmap + dz)))):
                    break
            else:
                dz = 1e-4 * rng.standard_normal(zmap.size)
            out.append(zmap + dz)
        info['map'] = prior_set.constrain(jnp.asarray(zmap))[0]
        return np.asarray(out), cov, zmap, info
    if isinstance(init, str) and init == 'prior':
        out = []
        for x in prior_set.sample(rng, 200 * n):
            z = prior_set.unconstrain(x)
            if np.isfinite(float(lp(jnp.asarray(z)))):
                out.append(z)
            if len(out) == n:
                return np.asarray(out), None, None, info
        raise RuntimeError('Fewer than nchains prior draws with a finite log-likelihood.')
    # values: a dict {name: value} or an array (ndim,) / (nchains, ndim) of parameter values
    if isinstance(init, dict):
        missing = [k for k in prior_set.free if k not in init]
        if missing:
            raise ValueError(f'init: no value for {missing}.')
        x = np.array([init[k] for k in prior_set.free], float)
    else:
        x = np.asarray(init, float)
    single = x.ndim == 1
    x = np.broadcast_to(x, (n, prior_set.ndim)) if single else x
    if x.shape != (n, prior_set.ndim):
        raise ValueError(f'init: shape {x.shape}, expected ({n}, {prior_set.ndim}) or ({prior_set.ndim},).')
    z = np.array([prior_set.unconstrain(xi) for xi in x])
    if single and n > 1:                       # chains that start apart make R-hat meaningful
        z = z + 1e-3 * rng.standard_normal(z.shape)
    return z, None, None, info


# ----------------------------------------------------------------------
# Samplers
# ----------------------------------------------------------------------
def _stage(label, opts, steps, name='blackjax-nuts'):
    """blackjax's progress bar if its extra (jaxtap) is installed, else one line per stage."""
    if not opts['progress']:
        return contextlib.nullcontext()
    try:
        if name != 'blackjax-nuts':
            raise ImportError
        import jaxtap  # noqa: F401
    except ImportError:
        print(f'{name}: {label} ({opts["nchains"]} chains x {steps} steps)', flush=True)
        return contextlib.nullcontext()
    import blackjax
    return blackjax.progress_bar(label=label)


def _chunks(ndraw, ck):
    """Draw ranges ``(start, stop)``: one piece without checkpoints, else NUTS_CHUNKS pieces."""
    n = ndraw if ck is None else max(1, -(-ndraw // NUTS_CHUNKS))
    return [(a, min(a + n, ndraw)) for a in range(0, ndraw, n)]


def _sample_chunks(run_chunk, state, ndraw, opts, ck, save, resume, label):
    """Draws in chunks: ``run_chunk(state, a, b)`` -> ``(state, out)`` for draws ``a:b``, outputs
    concatenated along the draw axis (axis 1). ``resume``: saved ``(state, done, outs, ts)``.
    A checkpoint follows every chunk once due, and a Ctrl-C (the last finished chunk)."""
    done, outs, ts = 0, [], 0.
    if resume is not None:
        state, done, outs, ts = resume['state'], resume['done'], list(resume['outs']), resume['ts']
    pieces = [(a, b) for a, b in _chunks(ndraw, ck) if a >= done]
    t = time.time()
    progress = (state, done, outs)
    try:
        for a, b in pieces:
            with _stage(f'sampling {b}/{ndraw}' if ck is not None else 'sampling', opts,
                        b - a, label):
                st, o = run_chunk(progress[0], a, b)
                o = jax.block_until_ready(o)
            progress = (st, b, progress[2] + [tuple(np.asarray(v) for v in o)])
            if ck is not None and b < ndraw and ck.due():
                save(state=progress[0], done=b, outs=progress[2], ts=ts + time.time() - t)
    except KeyboardInterrupt:
        if ck is not None and progress[1] > done:
            save(state=progress[0], done=progress[1], outs=progress[2], ts=ts + time.time() - t)
            print(f'{label}: interrupted; {progress[1]} of {ndraw} draws saved in {ck.path}',
                  flush=True)
        raise
    out = tuple(np.concatenate([o[k] for o in progress[2]], axis=1) for k in range(len(progress[2][0])))
    return progress[0], out, ts + time.time() - t


def _blackjax_nuts(logdens, z0, imm, opts, key, ck=None, resume=None, save=None):
    import blackjax
    depth, dense = opts['max_tree_depth'], bool(opts['dense_mass'])
    nwarm, ndraw = opts['nwarmup'], opts['nsamples']
    imm0 = None if imm is None else jnp.asarray(imm)
    nch = len(z0)

    def warm(key, z):
        wa = blackjax.window_adaptation(blackjax.nuts, logdens, is_mass_matrix_diagonal=not dense,
                                        initial_inverse_mass_matrix=imm0,
                                        target_acceptance_rate=float(opts['target_accept']),
                                        max_num_doublings=depth)
        (state, params), _ = wa.run(key, z, num_steps=nwarm)
        return state, params['step_size'], params['inverse_mass_matrix']

    def sample(state, step, inv_mass, keys):
        kernel = blackjax.nuts(logdens, step_size=step, inverse_mass_matrix=inv_mass,
                               max_num_doublings=depth)

        def one(s, k):
            s, i = kernel.step(k, s)
            return s, (s.position, s.logdensity, i.is_divergent, i.num_integration_steps,
                       i.acceptance_rate)

        return jax.lax.scan(one, state, keys)

    kw, ks = jax.random.split(key)
    kws, kss = jax.random.split(kw, nch), jax.random.split(ks, nch)
    keys = jax.vmap(lambda k: jax.random.split(k, ndraw))(kss)        # (nchains, ndraws, key)
    vec = opts['chain_method'] == 'vectorized'
    resume = resume or {}
    if 'warm' in resume:
        (state, step, inv), tw = resume['warm'], resume['tw']
    else:
        t = time.time()
        if vec:
            with _stage('warmup', opts, nwarm):
                state, step, inv = jax.block_until_ready(jax.jit(jax.vmap(warm))(kws, jnp.asarray(z0)))
        else:
            jw = jax.jit(warm)
            with _stage('warmup', opts, nwarm):
                res = jax.block_until_ready([jw(kws[i], jnp.asarray(z0[i])) for i in range(nch)])
            state, step, inv = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *res)
        tw = time.time() - t
        if ck is not None:
            save(warm=(state, step, inv), tw=tw)
    if vec:
        sv = jax.jit(jax.vmap(sample))

        def run_chunk(st, a, b):
            return sv(st, step, inv, keys[:, a:b])
    else:
        sj = jax.jit(sample)

        def run_chunk(st, a, b):
            res = [sj(jax.tree_util.tree_map(lambda v: v[i], st), step[i],
                      jax.tree_util.tree_map(lambda v: v[i], inv), keys[i, a:b]) for i in range(nch)]
            return jax.tree_util.tree_map(lambda *v: jnp.stack(v), *res)

    def save_sampling(**kw):
        save(warm=(state, step, inv), tw=tw, sampling=kw)

    _, out, ts = _sample_chunks(run_chunk, state, ndraw, opts, ck, save_sampling,
                                resume.get('sampling'), 'blackjax-nuts')
    z, logd, div, nsteps, acc = out
    return dict(z=z, logdensity=logd, diverging=div, num_steps=nsteps, accept=acc,
                step_size=np.asarray(step), time_warmup=tw, time_sampling=ts)


def _numpyro_nuts(logdens, z0, imm, opts, key, ck=None, resume=None, save=None):
    from numpyro.infer import MCMC, NUTS
    kernel = NUTS(potential_fn=lambda z: -logdens(z), target_accept_prob=float(opts['target_accept']),
                  max_tree_depth=opts['max_tree_depth'], dense_mass=bool(opts['dense_mass']),
                  inverse_mass_matrix=None if imm is None else jnp.asarray(imm))
    nch, ndraw = len(z0), opts['nsamples']
    init = jnp.asarray(z0) if nch > 1 else jnp.asarray(z0[0])
    fields = ('diverging', 'num_steps', 'accept_prob', 'potential_energy')

    def results(z, e):
        return (np.asarray(z), np.asarray(e['diverging']), np.asarray(e['num_steps']),
                np.asarray(e['accept_prob']), -np.asarray(e['potential_energy']))

    def make(nsamples, progress):
        return MCMC(kernel, num_warmup=opts['nwarmup'], num_samples=nsamples, num_chains=nch,
                    chain_method=opts['chain_method'], progress_bar=progress)

    quiet = warnings.catch_warnings()
    with quiet:
        warnings.filterwarnings('ignore', message='.*There are not enough devices.*')
        if ck is None:                         # one call: warmup and draws
            mcmc = make(ndraw, bool(opts['progress']))
            t = time.time()
            mcmc.run(key, init_params=init, extra_fields=fields)
            z = mcmc.get_samples(group_by_chain=True)     # waits for the run (JAX is asynchronous)
            z, div, nst, acc, logd = results(z, mcmc.get_extra_fields(group_by_chain=True))
            tt = time.time() - t
            step = np.atleast_1d(np.asarray(mcmc.last_state.adapt_state.step_size))
            return dict(z=z, logdensity=logd, diverging=div, num_steps=nst, accept=acc,
                        step_size=step, time_warmup=np.nan, time_sampling=tt)
        resume = resume or {}
        mcmc = make(1, bool(opts['progress']))
        if 'warm' in resume:
            state, tw = resume['warm'], resume['tw']
        else:
            t = time.time()
            mcmc.warmup(key, init_params=init)
            state = jax.block_until_ready(mcmc.post_warmup_state)
            tw = time.time() - t
            save(warm=state, tw=tw)
        mcmc.progress_bar = False

        def run_chunk(st, a, b):
            mcmc.num_samples = b - a
            mcmc.post_warmup_state = st
            mcmc.run(st.rng_key, init_params=st.z, extra_fields=fields)
            z = mcmc.get_samples(group_by_chain=True)
            return mcmc.last_state, results(z, mcmc.get_extra_fields(group_by_chain=True))

        def save_sampling(**kw):
            save(warm=state, tw=tw, sampling=kw)

        last, out, ts = _sample_chunks(run_chunk, state, ndraw, opts, ck, save_sampling,
                                       resume.get('sampling'), 'numpyro-nuts')
    z, div, nst, acc, logd = out
    step = np.atleast_1d(np.asarray(last.adapt_state.step_size))
    return dict(z=z, logdensity=logd, diverging=div, num_steps=nst, accept=acc, step_size=step,
                time_warmup=tw, time_sampling=ts)


def run_sampler(model, sampler, checkpoint=None, **options):
    """Sample the posterior of a :class:`~jstark.fitting.jaxfit.JaxModel`.

    Parameters
    ----------
    model : JaxModel
    sampler : str
        ``'blackjax-nuts'``, ``'numpyro-nuts'`` (NUTS) or ``'blackjax-nss'``
        (nested slice sampling: posterior and evidence ``lnZ``).
    **options
        ``nchains`` (4), ``nwarmup`` (1000), ``nsamples`` (1000 per chain),
        ``seed`` (0), ``target_accept`` (0.9), ``max_tree_depth`` (10),
        ``dense_mass`` (True), ``chain_method`` (``'vectorized'``: all
        chains in one vmapped computation; ``'sequential'``), ``init``
        (``'map'``, ``'prior'``, a dict ``{name: value}`` or an array of
        parameter values), ``nstart`` (8 optimiser starts), ``progress``.
        ``blackjax-nss``: ``nlive`` (500), ``num_delete`` (nlive / 10
        replaced per step), ``num_inner_steps`` (5 x dimension slice steps
        per new point), ``dlogz`` (0.01), ``max_steps``, ``nsamples``
        (posterior draws; default the effective sample size), ``seed``,
        ``progress``. All: ``checkpoint_every`` (600 s; None: no checkpoints).
    checkpoint : str or None
        Folder of the checkpoint (:mod:`.checkpoint`): an unfinished run
        saved there with the same options is continued, and this run saves
        its state every ``checkpoint_every`` seconds and on Ctrl-C. The file
        stays after the run (``BroadbandFit`` removes it once the results
        are saved; ``Checkpoint.remove`` otherwise). None (default): none.

    Returns
    -------
    :class:`~jstark.fitting.jaxfit.JaxResults`
    """
    from .results import JaxResults
    from .checkpoint import Checkpoint
    name, opts = check_run(sampler, options)
    ck = None
    if checkpoint is not None and opts['checkpoint_every'] is not None:
        ck = Checkpoint(checkpoint, name, opts)
    saved = ck.load() if ck is not None else None
    if saved is not None and opts['progress']:
        print(f'{name}: continuing the run saved in {ck.path}', flush=True)
    if name == 'blackjax-nss':
        return _blackjax_nss(model, opts, ck, saved)
    rng = np.random.default_rng(opts['seed'])
    data = model.data

    def logdens(z):
        return model._log_density(z, data)

    t = time.time()
    lp = jax.jit(logdens)
    try:
        float(lp(jnp.asarray(model.prior_set.unconstrain(model.prior_set.centre()))))
    except jax.errors.TracerArrayConversionError as exc:
        raise TypeError('A non-linear function converts JAX arrays to NumPy: write it with '
                        'jax.numpy (import jax.numpy as jnp; jnp.exp, jnp.sin, ...) for the JAX '
                        f'samplers ({exc}).') from exc
    if saved is not None:
        z0, cov, centre, start, tstart = (saved['start'][k] for k in ('z0', 'cov', 'centre', 'info', 'time'))
    else:
        if opts['progress'] and isinstance(opts['init'], str) and opts['init'] == 'map':
            print(f'{name}: posterior maximum from {opts["nstart"]} starts', flush=True)
        z0, cov, centre, start = _initial_positions(logdens, model.prior_set, opts, rng)
        tstart = time.time() - t
        if cov is None:      # init='prior' or given values: scales from the best starting point
            best = z0[int(np.argmax([float(lp(jnp.asarray(q))) for q in z0]))]
            cov, start['hessian_positive_definite'] = laplace_covariance(logdens, best)
            centre = best
    first = dict(z0=z0, cov=cov, centre=centre, info=start, time=tstart)
    resumes = 0 if saved is None else saved['resumes'] + 1

    def save(**run):
        ck.save(dict(start=first, run=run, resumes=resumes))

    if ck is not None and saved is None:
        save()
    # Sample u = L^-1 (z - centre), whitened by the Laplace approximation (L L^T = cov): every
    # scale is ~1 and the correlations at the maximum are removed. The warmup's mass-matrix
    # regularisation assumes unit scales (it adds ~1e-3 to the variances), so without this
    # parameters with small posterior widths get far too large a mass matrix and tiny steps.
    # An affine map: the posterior is unchanged (constant Jacobian).
    L, c = np.linalg.cholesky(cov), centre
    Lj, cj = jnp.asarray(L), jnp.asarray(c)

    def target(u):
        return logdens(cj + Lj @ u)

    u0 = np.linalg.solve(L, (z0 - c).T).T
    key = jax.random.PRNGKey(opts['seed'])
    run = _blackjax_nuts if name == 'blackjax-nuts' else _numpyro_nuts
    out = run(target, u0, None, opts, key, ck=ck, resume=None if saved is None else saved['run'],
              save=save)
    out['z'] = c + out['z'] @ L.T
    out['time_start'] = tstart
    start = dict(start)
    if ck is not None:
        start['checkpoint'] = dict(resumes=resumes, writes=ck.writes)
    return JaxResults.from_chains(model, name, out, settings=opts, start=start)


# ----------------------------------------------------------------------
# Nested slice sampling (evidence)
# ----------------------------------------------------------------------
def _blackjax_nss(model, opts, ck=None, saved=None):
    """blackjax nested slice sampling (Yallup, Kroupa & Handley 2026) on the unconstrained ``z``.

    The prior there is the prior density of ``z`` (prior at ``x(z)`` times
    the Jacobian), normalised, so ``lnZ`` is the evidence of the juliet
    priors, comparable with dynesty's. Live points start at prior draws;
    the run stops when the live points could add less than ``dlogz`` to
    ``lnZ`` (dynesty's criterion). Posterior draws are resampled from the
    weighted dead points (``nsamples``, default the effective sample size).
    ``ck``, ``saved``: :class:`~.checkpoint.Checkpoint` and its saved state (live
    points, integrator, dead points, key) to continue from.
    """
    import blackjax
    from blackjax.ns import utils as nsu
    from jax.scipy.special import logsumexp
    from .results import JaxResults

    ps, data = model.prior_set, model.data
    nlive, ndim = opts['nlive'], ps.ndim
    ndel = opts['num_delete'] or max(1, nlive // 10)
    ninner = opts['num_inner_steps'] or max(5, 5 * ndim)

    def logprior(z):
        return ps.log_density(z)[0]

    def loglike(z):
        return model._log_likelihood(ps.constrain(z)[0], data)

    algo = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=loglike, num_inner_steps=ninner,
                        num_delete=ndel)
    t = time.time()
    if saved is None:
        rng = np.random.default_rng(opts['seed'])
        z0 = np.array([ps.unconstrain(x) for x in ps.sample(rng, nlive)])
        ll0 = np.asarray(jax.jit(jax.vmap(loglike))(jnp.asarray(z0)))
        if not np.any(np.isfinite(ll0)):
            raise RuntimeError('The log-likelihood is -inf at all prior draws: check the priors.')
        key = jax.random.PRNGKey(opts['seed'])
        key, k0 = jax.random.split(key)
        state = algo.init(jnp.asarray(z0), rng_key=k0)
        dead, nstep, elapsed, resumes = [], 0, 0., 0
    else:
        state, dead, key, nstep, elapsed = (saved[k] for k in ('state', 'dead', 'key', 'nstep', 'elapsed'))
        dead, resumes = list(dead), saved['resumes'] + 1
    step = jax.jit(algo.step)
    if opts['progress']:
        print(f'blackjax-nss: {nlive} live points, {ndel} replaced per step, {ninner} slice steps '
              f'each, until dlogz < {opts["dlogz"]}', flush=True)
    dlogz = np.inf
    if nstep:
        I = state.integrator
        dlogz = float(jnp.logaddexp(I.logZ, I.logZ_live) - I.logZ)
    report = time.time()
    progress = (state, len(dead), key, nstep)

    def save(p):                        # p: (state, number of dead steps, key, steps)
        ck.save(dict(state=p[0], dead=dead[:p[1]], key=p[2], nstep=p[3], resumes=resumes,
                     elapsed=elapsed + time.time() - t))

    try:
        while dlogz >= opts['dlogz'] and nstep < opts['max_steps']:
            key, k = jax.random.split(key)
            state, info = step(k, state)
            dead.append(info)
            nstep += 1
            progress = (state, len(dead), key, nstep)
            I = state.integrator
            dlogz = float(jnp.logaddexp(I.logZ, I.logZ_live) - I.logZ)
            if ck is not None and dlogz >= opts['dlogz'] and ck.due():
                save(progress)
            if opts['progress'] and time.time() - report > 30.:
                print(f'  step {nstep}: lnZ {float(I.logZ):.2f}, dlogz {dlogz:.3g}', flush=True)
                report = time.time()
    except KeyboardInterrupt:
        if ck is not None and progress[3]:
            save(progress)
            print(f'blackjax-nss: interrupted; {progress[3]} steps saved in {ck.path}', flush=True)
        raise
    converged = dlogz < opts['dlogz']
    fin = nsu.finalise(state, dead)
    k1, k2, k3 = jax.random.split(key, 3)
    lnz = np.asarray(logsumexp(nsu.log_weights(k1, fin, shape=200), axis=0))
    ess = float(nsu.ess(k2, fin))
    n = opts['nsamples'] or max(1, int(ess))
    draws = nsu.sample(k3, fin, shape=n)
    z = np.asarray(draws.position)[None]
    tt = elapsed + time.time() - t
    out = dict(z=z, logdensity=np.asarray(draws.loglikelihood)[None], diverging=np.zeros((1, n), bool),
               num_steps=np.zeros((1, n), int), accept=np.ones((1, n)), step_size=np.zeros(1),
               time_sampling=tt)
    ndead = int(np.asarray(fin.particles.loglikelihood).size)
    settings = dict(opts, num_delete=ndel, num_inner_steps=ninner)
    start = dict(steps=nstep, ndead=ndead, ess=ess, dlogz=dlogz, converged=bool(converged))
    if ck is not None:
        start['checkpoint'] = dict(resumes=resumes, writes=ck.writes)
    res = JaxResults.from_chains(model, 'blackjax-nss', out, settings=settings, start=start)
    res.lnZ, res.lnZerr = float(np.mean(lnz)), float(np.std(lnz))
    return res
