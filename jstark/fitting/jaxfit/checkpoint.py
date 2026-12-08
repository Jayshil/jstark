"""Checkpoints of unfinished JAX sampler runs (save and resume).

A run with a folder writes ``jstark_jax_checkpoint.pkl`` there every
``checkpoint_every`` seconds (and when interrupted with Ctrl-C):

* ``blackjax-nss``: the live points, the evidence integrator, the dead
  points so far and the random key (any step);
* ``blackjax-nuts``, ``numpyro-nuts``: the starting points and whitening
  once found, the adapted state after the warmup, then the draws so far
  and the chain states after every chunk of draws (the warmup itself is
  one compiled call and is not split).

The next run of the same fit with the same sampler options continues from
it and gives the same draws as an uninterrupted run (on the same device).
``progress`` and ``checkpoint_every`` may change between the runs (and
``max_steps`` of blackjax-nss); other changes raise an error. The file is
removed when the run finishes. It holds the sampler states as pickled
pytrees, so it is tied to the jax, blackjax and numpyro versions.
"""
import json
import os
import pickle
import time

import numpy as np

import jax

__all__ = ['CHECKPOINT_FILE', 'Checkpoint', 'versions']

CHECKPOINT_FILE = 'jstark_jax_checkpoint.pkl'
# options that may differ between the interrupted run and its continuation
_FREE = {'progress', 'checkpoint_every'}
_FREE_NSS = _FREE | {'max_steps'}


def versions():
    """Versions of the libraries whose state objects a checkpoint holds."""
    out = {'jax': jax.__version__}
    for m in ('blackjax', 'numpyro'):
        try:
            out[m] = __import__(m).__version__
        except ImportError:
            out[m] = None
    return out


def _canonical(v):
    """JSON text of an option value (arrays and dicts compared by value)."""
    def conv(x):
        if isinstance(x, np.ndarray) or hasattr(x, '__array__'):
            return np.asarray(x).tolist()
        if isinstance(x, np.generic):
            return x.item()
        return repr(x)
    return json.dumps(v, sort_keys=True, default=conv)


class Checkpoint:
    """The checkpoint file of one run in ``folder``.

    Parameters
    ----------
    folder : str
    sampler : str
    options : dict
        Complete sampler options (``checkpoint_every`` in seconds, None:
        never written; Ctrl-C still writes one).
    """

    def __init__(self, folder, sampler, options):
        self.path = os.path.join(folder, CHECKPOINT_FILE)
        self.sampler, self.options = sampler, dict(options)
        every = self.options.get('checkpoint_every')
        self.every = None if every is None else float(every)
        self.last = time.time()
        self.writes = 0

    # ------------------------------------------------------------------
    def _key(self):
        free = _FREE_NSS if self.sampler == 'blackjax-nss' else _FREE
        return {k: _canonical(v) for k, v in self.options.items() if k not in free}

    def exists(self):
        return os.path.isfile(self.path)

    def check(self):
        """Raise if the file belongs to another sampler, other options or library versions."""
        rec = self._read()
        if rec['sampler'] != self.sampler:
            raise RuntimeError(f'{self.path} holds an unfinished {rec["sampler"]} run, not '
                               f'{self.sampler}: fit with sampler={rec["sampler"]!r} to continue '
                               'it, or overwrite=True to discard it.')
        mine = self._key()
        diff = sorted(k for k in set(mine) | set(rec['options'])
                      if mine.get(k) != rec['options'].get(k))
        if diff:
            raise RuntimeError(f'{self.path} holds an unfinished {self.sampler} run with other '
                               f'options ({", ".join(diff)}): give the same options to continue '
                               'it, or overwrite=True to discard it.')
        if rec['versions'] != versions():
            raise RuntimeError(f'{self.path} was written with {rec["versions"]}, now '
                               f'{versions()}: the sampler states cannot be restored; '
                               'overwrite=True to start again.')
        return rec

    def load(self):
        """The saved payload (``check`` first), or None without a file."""
        if not self.exists():
            return None
        return self.check()['payload']

    def _read(self):
        with open(self.path, 'rb') as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    def due(self):
        """True when ``checkpoint_every`` seconds have passed since the last write."""
        return self.every is not None and time.time() - self.last >= self.every

    def save(self, payload):
        """Write ``payload`` (arrays moved to the host) atomically: a crash while writing
        leaves the previous checkpoint intact."""
        rec = dict(sampler=self.sampler, options=self._key(), versions=versions(),
                   time=time.time(), payload=jax.device_get(payload))
        tmp = self.path + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)
        self.last = time.time()
        self.writes += 1

    def remove(self):
        for p in (self.path, self.path + '.tmp'):
            if os.path.isfile(p):
                os.remove(p)
