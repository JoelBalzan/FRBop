"""Time at which the fitted intrinsic (unscattered) emission has ended.

The intrinsic profile is a sum of Gaussians. ``post_emission_time`` returns the first time after the centre of the
last component at which the summed profile falls to ``frac`` of its peak, solved numerically on the model.
Two sources of the model:

  * the multi-component joint subband fit (``frbop scatt-joint``; its .json gives mu, sigma, the subband-averaged
    amplitudes ``amps_mean`` and the components ``extent_comps`` of the burst of interest);
  * the single scattered Gaussian that ``frbop scatt`` fits to the band-averaged profile (mu, sigma).

For a single Gaussian the result is mu + sqrt(2 ln(1/frac)) sigma.
"""
from __future__ import annotations

import json
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq


def post_emission_time(mu: Sequence[float], sigma: Sequence[float], amps: Optional[Sequence[float]] = None,
                       frac: float = 0.01, comps: Optional[Sequence[int]] = None) -> float:
    """First time after the last component's centre where sum_c a_c exp(-(t-mu_c)^2 / 2 sigma_c^2) = frac * peak."""
    mu, sigma = np.atleast_1d(np.asarray(mu, float)), np.atleast_1d(np.asarray(sigma, float))
    a = np.ones_like(mu) if amps is None else np.atleast_1d(np.asarray(amps, float))
    idx = np.arange(len(mu)) if comps is None else np.asarray(list(comps), int)
    mu, sigma, a = mu[idx], sigma[idx], a[idx]
    if not 0 < frac < 1:
        raise ValueError("frac must be between 0 and 1")

    def g(t):
        t = np.atleast_1d(t)
        return np.sum(a[:, None] * np.exp(-0.5 * ((t[None, :] - mu[:, None]) / sigma[:, None]) ** 2), 0)

    x = np.linspace(mu.min() - 6 * sigma.max(), mu.max() + 12 * sigma.max(), 200001)
    gx = g(x)
    level = frac * gx.max()
    below = np.where((x > mu.max()) & (gx < level))[0]
    if below.size == 0:
        raise ValueError("profile does not fall to frac of its peak within 12 sigma of the last component")
    i = below[0]
    return float(brentq(lambda tt: g(tt)[0] - level, x[i - 1], x[i]))


def from_joint_json(path: str, frac: float = 0.01, comps: Optional[Sequence[int]] = None):
    """t_post from a ``frbop scatt-joint`` .json. Returns (t_post, description). Components default to the json's
    ``extent_comps`` (or all but the first); amplitudes to ``amps_mean`` (equal amplitudes, with a note, if absent)."""
    with open(path) as fh:
        d = json.load(fh)
    mu, sig = d["mu"], d["sigma"]
    if comps is None:
        comps = d.get("extent_comps") or (list(range(1, len(mu))) or [0])
    amps = d.get("amps_mean")
    note = "" if amps is not None else "; no amps_mean in the json, equal amplitudes assumed (rerun scatt-joint)"
    t = post_emission_time(mu, sig, amps, frac, comps)
    return t, f"multi-component joint fit ({path}, components {list(comps)}{note})"


def from_single_gaussian(mu: float, sigma: float, frac: float = 0.01) -> float:
    """mu + sqrt(2 ln(1/frac)) sigma."""
    return float(mu + np.sqrt(2 * np.log(1 / frac)) * sigma)
