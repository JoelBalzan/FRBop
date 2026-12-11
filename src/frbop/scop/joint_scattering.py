"""Joint multi-component scattering fit across frequency subbands.

The Stokes I profile in each of N equal-width subbands is modelled as a sum of
Gaussian components convolved with a scattering kernel. All components in a
subband share one tau, and tau follows a power law across subbands,

    tau_k = tau_ref * (nu_k / nu_ref)^alpha.

The intrinsic component positions and widths are shared by all subbands; the
amplitudes and a baseline offset are free in each subband.

Kernels (``--screen``), with the same forms and 5 tau truncation as FIRES:

  * ``thin``    (default) h ∝ exp(-t/tau), evaluated analytically
                (``scattered_gaussian``);
  * ``thick``   h ∝ sqrt(pi tau / 4t^3) exp(-pi^2 tau / 16t);
  * ``uniform`` h ∝ sqrt(pi^5 tau^3 / 8t^5) exp(-pi^2 tau / 4t).

The thick and uniform kernels are convolved numerically on the (uniform) time
grid, padded on the left by ``PAD_MS``. Their tau is the kernel parameter, not
the mean or median delay; per unit tau the median delays (after truncation) are 0.69 (thin),
1.20 (thick) and 1.68 (uniform). ``--compare-screens`` fits all three with the
same free parameters and reports chi2, p and Delta chi2 relative to thin.

The fit uses ``scipy.optimize.least_squares``. Uncertainties come from the
Jacobian at the best fit, cov = (J^T J)^-1 * max(chi2_r, 1).

Optional outputs:
  * per-subband tau with the intrinsic shape held at the joint solution, for
    plotting against the joint power law;
  * a nested-model comparison (Delta chi2, likelihood-ratio p, Delta BIC)
    against the same fit with the last component removed.

Example (FRB 20250607A, Fig. 4)::

    frbop scatt-joint FRB_250607_ds.npy --freq FRB_250607_htr_freq.npy \\
        --time FRB_250607_htr_time.npy --flag flagged_channels.npy \\
        --comp -3.0 0.3 -4.5 -1.8 1.5 --comp -0.8 0.2 -1.6 1.5 1.5 \\
        --comp 0.5 0.3 -1.6 4.0 2.5 --multistart -0.4 0.0 0.5 1.0 1.5 2.5 \\
        --compare --output scattering_fit_subbands
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import stats
from scipy.optimize import least_squares, nnls

from frbop.utils.cli_args import add_axes, add_flag_mask, add_output, add_tscrunch
from frbop.scop.models import scattered_gaussian
from frbop.utils.stokes_io import load_dspec_with_axes

SIGMA_MIN = 0.01   # ms, lower bound on intrinsic component widths
SCREENS = ("thin", "thick", "uniform")
MEDIAN_DELAY = {"thin": 0.6864, "thick": 1.1954, "uniform": 1.6830}   # median delay / tau (5 tau truncation)
PAD_MS = 3.0       # left padding of the numerical-convolution grid [ms]
TRUNC = 5.0        # kernel truncated at TRUNC * tau (FIRES pad_factor)


def screen_kernel(tk, tau, screen):
    """Unnormalised pulse-broadening function at delays ``tk`` > 0."""
    tk = np.asarray(tk, float)
    if screen == "thin":
        h = np.exp(-tk / tau)
    elif screen == "thick":
        h = np.sqrt(np.pi * tau / (4 * tk ** 3)) * np.exp(-(np.pi ** 2 * tau) / (16 * tk))
    elif screen == "uniform":
        h = np.sqrt(np.pi ** 5 * tau ** 3 / (8 * tk ** 5)) * np.exp(-(np.pi ** 2 * tau) / (4 * tk))
    else:
        raise ValueError(f"unknown screen '{screen}' (choose from {SCREENS})")
    return h * (tk <= TRUNC * tau)


def _sg_numeric(t, amp, mu, sig, tau, screen):
    dt = float(np.median(np.diff(t)))
    tg = np.arange(t[0] - PAD_MS, t[-1] + dt / 2, dt)
    g = amp * np.exp(-0.5 * ((tg - mu) / sig) ** 2)
    h = screen_kernel(np.arange(1, len(tg) + 1) * dt, tau, screen)
    h = h / h.sum()
    n = 2 * len(tg)
    m = np.fft.irfft(np.fft.rfft(g, n) * np.fft.rfft(h, n), n)[:len(tg)]
    return np.interp(t, tg, m)


def _sg(t, amp, mu, sig, tau, screen="thin"):
    sig, tau = max(sig, 1e-4), max(tau, 1e-4)
    if screen == "thin":
        return scattered_gaussian(t, amp, mu, sig, tau, 0.0)
    return _sg_numeric(t, amp, mu, sig, tau, screen)


# ---------------------------------------------------------------------- data
def build_subband_profiles(ds, freq, time, n_sub=4, tscrunch=1, fit_window=(-5.5, 8.0),
                           offpulse=(-6.0, 9.0), flag=None):
    """Average Stokes I into ``n_sub`` equal-width subbands.

    Parameters
    ----------
    ds : (nchan, ntime) Stokes I dynamic spectrum.
    freq : (nchan,) channel centres [MHz]; any ordering.
    time : (ntime,) time axis [ms].
    fit_window : (t0, t1) range [ms] returned for fitting.
    offpulse : (a, b); samples with t < a or t > b define the baseline and noise.
    flag : optional boolean (nchan,) mask of channels to exclude.

    Returns
    -------
    t_fit, prof (n_sub, nt), err (n_sub,), nu_c (n_sub,), edges (n_sub+1,)
    """
    ds = np.asarray(ds, float).copy()
    freq = np.asarray(freq, float)
    time = np.asarray(time, float)
    if flag is not None:
        ds[np.asarray(flag, bool), :] = np.nan
    dch = np.median(np.abs(np.diff(np.sort(freq))))
    edges = np.linspace(freq.min() - dch / 2, freq.max() + dch / 2, n_sub + 1)
    off = (time < offpulse[0]) | (time > offpulse[1])
    nt = (len(time) // tscrunch) * tscrunch
    tt = time[:nt].reshape(-1, tscrunch).mean(1)
    win = (tt >= fit_window[0]) & (tt <= fit_window[1])
    prof, err, nu_c = [], [], []
    for j in range(n_sub):
        sel = (freq >= edges[j]) & (freq < edges[j + 1]) if j < n_sub - 1 else (freq >= edges[j])
        p = np.nanmean(ds[sel], 0)
        p = p - np.nanmean(p[off])
        s = np.nanstd(p[off]) / np.sqrt(tscrunch)
        prof.append(p[:nt].reshape(-1, tscrunch).mean(1)[win])
        err.append(s)
        good = sel & np.isfinite(ds).any(1)
        nu_c.append(freq[good].mean())
    return tt[win], np.array(prof), np.array(err), np.array(nu_c), edges


# ---------------------------------------------------------------------- model
@dataclass
class Component:
    """Initial guess and bounds for one intrinsic Gaussian component [ms]."""
    mu0: float
    sig0: float
    mu_lo: float
    mu_hi: float
    sig_hi: float


@dataclass
class JointFit:
    n_comp: int
    nu_ref: float
    nu_c: np.ndarray
    x: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    mu: np.ndarray = field(default_factory=lambda: np.empty(0))
    sig: np.ndarray = field(default_factory=lambda: np.empty(0))
    tau_ref: float = np.nan
    alpha: float = np.nan
    amps: np.ndarray = field(default_factory=lambda: np.empty(0))     # (n_sub, n_comp)
    offsets: np.ndarray = field(default_factory=lambda: np.empty(0))  # (n_sub,)
    screen: str = "thin"

    @property
    def chi2_r(self):
        return self.chi2 / self.dof

    @property
    def e_tau(self):
        return float(np.sqrt(self.cov[2 * self.n_comp, 2 * self.n_comp]))

    @property
    def e_alpha(self):
        i = 2 * self.n_comp + 1
        return float(np.sqrt(self.cov[i, i]))

    def tau(self, nu):
        return self.tau_ref * (np.asarray(nu) / self.nu_ref) ** self.alpha


def _unpack(p, n_comp, n_sub):
    mu = p[0:2 * n_comp:2]
    sig = p[1:2 * n_comp:2]
    tau_ref, alpha = p[2 * n_comp], p[2 * n_comp + 1]
    per = p[2 * n_comp + 2:].reshape(n_sub, n_comp + 1)
    return mu, sig, tau_ref, alpha, per[:, :n_comp], per[:, n_comp]


def joint_model(p, t, nu_c, nu_ref, n_comp, components=False, screen="thin"):
    """Model profiles (n_sub, nt); with ``components=True`` also (n_sub, n_comp, nt)."""
    n_sub = len(nu_c)
    mu, sig, tau_ref, alpha, amps, offs = _unpack(p, n_comp, n_sub)
    out = np.empty((n_sub, len(t)))
    parts = np.empty((n_sub, n_comp, len(t)))
    for k in range(n_sub):
        tau = tau_ref * (nu_c[k] / nu_ref) ** alpha
        for c in range(n_comp):
            parts[k, c] = _sg(t, amps[k, c], mu[c], sig[c], tau, screen)
        out[k] = offs[k] + parts[k].sum(0)
    return (out, parts) if components else out


def _linear_amps(t, y, mu, sig, tau, screen="thin"):
    """Non-negative amplitudes and a free offset for fixed shape (initial guess)."""
    A = np.column_stack([_sg(t, 1.0, m, s, tau, screen) for m, s in zip(mu, sig)] + [np.ones_like(t), -np.ones_like(t)])
    a, _ = nnls(A, y)
    return list(a[:len(mu)]), a[-2] - a[-1]


def fit_joint(t, prof, err, nu_c, comps: Sequence[Component], nu_ref, tau0=1.25, alpha0=-4.0,
              tau_bounds=(0.05, 10.0), alpha_bounds=(-8.0, -1.0), multistart=None, max_nfev=40000,
              screen="thin", shape_starts=None):
    """Joint fit. ``multistart`` is a list of start positions for the last component's mu;
    ``shape_starts`` an optional list of (tau0, alpha0) starts. Every combination is
    tried and the lowest chi2 kept. ``screen`` selects the kernel (thin, thick, uniform)."""
    n_comp, n_sub = len(comps), len(nu_c)
    starts = list(multistart) if multistart else [comps[-1].mu0]
    shapes = list(shape_starts) if shape_starts else [(tau0, alpha0)]
    best = None
    for mu_last, (tau0, alpha0) in ((m, ta) for m in starts for ta in shapes):
        mu0 = [c.mu0 for c in comps[:-1]] + [mu_last]
        sig0 = [c.sig0 for c in comps]
        x0, lo, hi = [], [], []
        for c, m, s in zip(comps, mu0, sig0):
            x0 += [np.clip(m, c.mu_lo, c.mu_hi), s]
            lo += [c.mu_lo, SIGMA_MIN]
            hi += [c.mu_hi, c.sig_hi]
        x0 += [tau0, alpha0]
        lo += [tau_bounds[0], alpha_bounds[0]]
        hi += [tau_bounds[1], alpha_bounds[1]]
        for k in range(n_sub):
            a, o = _linear_amps(t, prof[k], mu0, sig0, tau0 * (nu_c[k] / nu_ref) ** alpha0, screen)
            x0 += [max(v, 1e-6) for v in a] + [o]
            lo += [0.0] * n_comp + [-np.inf]
            hi += [np.inf] * (n_comp + 1)

        def res(p):
            return ((joint_model(p, t, nu_c, nu_ref, n_comp, screen=screen) - prof) / err[:, None]).ravel()

        r = least_squares(res, x0, bounds=(lo, hi), max_nfev=max_nfev)
        if best is None or r.cost < best.cost:
            best = r
    chi2 = 2 * best.cost
    dof = prof.size - len(best.x)
    cov = np.linalg.pinv(best.jac.T @ best.jac) * max(chi2 / dof, 1.0)
    mu, sig, tau_ref, alpha, amps, offs = _unpack(best.x, n_comp, n_sub)
    return JointFit(n_comp, nu_ref, nu_c, best.x, cov, chi2, dof, mu.copy(), sig.copy(),
                    float(tau_ref), float(alpha), amps.copy(), offs.copy(), screen)


def per_subband_tau(fit: JointFit, t, prof, err):
    """tau in each subband with positions and widths fixed to the joint fit."""
    tk, etk = [], []
    for k in range(len(fit.nu_c)):
        def res(p):
            m = p[-1] + sum(_sg(t, p[c], fit.mu[c], fit.sig[c], p[-2], fit.screen) for c in range(fit.n_comp))
            return (m - prof[k]) / err[k]
        x0 = list(fit.amps[k]) + [fit.tau(fit.nu_c[k]), fit.offsets[k]]
        lo = [0.0] * fit.n_comp + [0.05, -np.inf]
        hi = [np.inf] * fit.n_comp + [10.0, np.inf]
        r = least_squares(res, x0, bounds=(lo, hi))
        c = np.linalg.pinv(r.jac.T @ r.jac) * max(2 * r.cost / (len(t) - len(x0)), 1.0)
        tk.append(r.x[-2])
        etk.append(np.sqrt(c[-2, -2]))
    return np.array(tk), np.array(etk)


def intrinsic_extent(fit: JointFit, comps_idx: Optional[Sequence[int]] = None):
    """FWHM and 10%-level extent [ms] of the summed intrinsic (unscattered) profile of
    the chosen components, using subband-averaged amplitudes."""
    idx = list(range(fit.n_comp)) if comps_idx is None else list(comps_idx)
    x = np.linspace(fit.mu[idx].min() - 5 * fit.sig[idx].max(), fit.mu[idx].max() + 5 * fit.sig[idx].max(), 20001)
    a = fit.amps[:, idx].mean(0)
    g = sum(a[i] * np.exp(-0.5 * ((x - fit.mu[c]) / fit.sig[c]) ** 2) for i, c in enumerate(idx))
    g = g / g.max()
    h, ten = x[g >= 0.5], x[g >= 0.1]
    return h.max() - h.min(), ten.max() - ten.min()


def compare_screens(t, prof, err, nu_c, comps, nu_ref, tau0=1.25, alpha0=-4.0, multistart=None,
                    screens=SCREENS, tau_factors=(0.5, 1.0, 1.5), alpha_starts=None):
    """Fit each kernel with the same free parameters. Starts are a grid of tau0 (scaled so
    each kernel starts at the same median delay, times ``tau_factors``) and ``alpha_starts``
    (default alpha0 and -2.5), since the thick and uniform fits have local minima.
    Returns {screen: JointFit}."""
    alphas = tuple(alpha_starts) if alpha_starts else (alpha0, -2.5)
    fits = {}
    for sc in screens:
        t0 = tau0 * MEDIAN_DELAY["thin"] / MEDIAN_DELAY[sc]
        shapes = [(t0 * f, a) for f in tau_factors for a in alphas]
        fits[sc] = fit_joint(t, prof, err, nu_c, comps, nu_ref, t0, alpha0, multistart=multistart,
                             screen=sc, shape_starts=shapes)
    return fits


def compare_nested(simple: JointFit, full: JointFit, n_points):
    dchi = simple.chi2 - full.chi2
    dk = len(full.x) - len(simple.x)
    return dict(delta_chi2=float(dchi), delta_k=int(dk), p_lr=float(stats.chi2.sf(dchi, dk)),
                delta_bic=float(dchi - dk * np.log(n_points)))


# ---------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Joint multi-component scattering fit across subbands "
                                             "(shared intrinsic shape, tau = tau_ref (nu/nu_ref)^alpha)")
    ap.add_argument("ds", help="Stokes I dynamic spectrum (nchan x ntime), Stokes cube (4 x nchan x ntime) .npy, or *_stokes.npz archive")
    add_axes(ap)
    add_flag_mask(ap)
    ap.add_argument("--n-sub", type=int, default=4, help="Number of equal-width subbands (default 4)")
    add_tscrunch(ap, default=2)
    ap.add_argument("--fit-window", type=float, nargs=2, default=(-5.5, 8.0), metavar=("T0", "T1"),
                    help="Fit window [ms] (default -5.5 8.0)")
    ap.add_argument("--offpulse-window", "--offpulse", type=float, nargs=2, default=(-6.0, 9.0), metavar=("A", "B"),
                    dest="offpulse", help="Off-pulse is t < A or t > B [ms] (default -6 9)")
    ap.add_argument("--comp", type=float, nargs=5, action="append", required=True,
                    metavar=("MU0", "SIG0", "MU_LO", "MU_HI", "SIG_HI"),
                    help="Intrinsic Gaussian component: initial mu, sigma and bounds [ms]. Repeat per component.")
    ap.add_argument("--multistart", type=float, nargs="+", default=None,
                    help="Start positions [ms] for the last component's mu; best fit kept")
    ap.add_argument("--ref-freq", type=float, default=None, help="nu_ref [MHz] (default: band centre)")
    ap.add_argument("--tau0", type=float, default=1.25, help="Initial tau at nu_ref [ms]")
    ap.add_argument("--alpha0", type=float, default=-4.0, help="Initial scattering index")
    ap.add_argument("--screen", choices=SCREENS, default="thin",
                    help="Scattering kernel: thin (exponential, default), thick or uniform (FIRES forms)")
    ap.add_argument("--compare-screens", action="store_true",
                    help="Also fit thin, thick and uniform kernels and report chi2, p and Delta chi2")
    ap.add_argument("--compare", action="store_true",
                    help="Also fit without the last component and report Delta chi2, LR p and Delta BIC")
    ap.add_argument("--extent-comps", type=int, nargs="+", default=None,
                    help="Component indices (0-based) whose summed intrinsic FWHM is reported (default: all but the first)")
    add_output(ap, default="joint_scattering", help="Output stem for the figure, .txt and .json (default: joint_scattering)",
               ext="pdf", pub_col=1)
    args = ap.parse_args(argv)

    ds, freq, time, flag = load_dspec_with_axes(args.ds, args.freq, args.time)
    if ds.ndim == 3 and ds.shape[0] == 4:
        ds = ds[0]
    freq, time = freq.astype(float), time.astype(float)
    if ds.shape[0] != len(freq):
        ds = ds.T
    if args.flag:
        flag = np.load(args.flag).astype(bool)

    t, prof, err, nu_c, edges = build_subband_profiles(
        ds, freq, time, args.n_sub, args.tscrunch, tuple(args.fit_window), tuple(args.offpulse), flag)
    nu_ref = args.ref_freq if args.ref_freq is not None else 0.5 * (edges[0] + edges[-1])
    comps = [Component(*c) for c in args.comp]

    log = []

    def say(s=""):
        print(s)
        log.append(s)

    fit = fit_joint(t, prof, err, nu_c, comps, nu_ref, args.tau0, args.alpha0, multistart=args.multistart,
                    screen=args.screen)
    tk, etk = per_subband_tau(fit, t, prof, err)
    ext_idx = args.extent_comps if args.extent_comps is not None else list(range(1, fit.n_comp)) or [0]
    fwhm, ten = intrinsic_extent(fit, ext_idx)

    say(f"Joint fit ({fit.screen} screen): {fit.n_comp} components, {len(nu_c)} subbands, nu_ref = {nu_ref:.1f} MHz")
    say(f"  tau(nu_ref) = {fit.tau_ref:.3f} ± {fit.e_tau:.3f} ms, alpha = {fit.alpha:.2f} ± {fit.e_alpha:.2f}")
    say(f"  chi2 = {fit.chi2:.1f} for {fit.dof} dof (chi2_r = {fit.chi2_r:.3f}, p = {stats.chi2.sf(fit.chi2, fit.dof):.2g})")
    for c in range(fit.n_comp):
        i = 2 * c
        say(f"  comp {c}: mu = {fit.mu[c]:+.3f} ± {np.sqrt(fit.cov[i, i]):.3f} ms, "
            f"sigma = {fit.sig[c]:.3f} ± {np.sqrt(fit.cov[i + 1, i + 1]):.3f} ms "
            f"(FWHM {2.3548 * fit.sig[c]:.3f} ms)")
    say(f"  summed intrinsic FWHM of comps {ext_idx} = {fwhm:.3f} ms; 10%-level extent = {ten:.3f} ms")
    for k in range(len(nu_c)):
        say(f"  {nu_c[k]:.1f} MHz: tau (shape fixed) = {tk[k]:.3f} ± {etk[k]:.3f} ms; "
            f"joint power law {fit.tau(nu_c[k]):.3f} ms")

    out = dict(screen=fit.screen, n_comp=fit.n_comp, nu_ref=nu_ref, nu_c=nu_c.tolist(), tau_ref=fit.tau_ref, e_tau=fit.e_tau,
               alpha=fit.alpha, e_alpha=fit.e_alpha, chi2=fit.chi2, dof=fit.dof,
               mu=fit.mu.tolist(), sigma=fit.sig.tolist(), tau_sub=tk.tolist(), e_tau_sub=etk.tolist(),
               intrinsic_fwhm=fwhm, intrinsic_extent10=ten,
               amps_mean=fit.amps.mean(0).tolist(), extent_comps=[int(i) for i in ext_idx])
    try:
        from frbop.scop.post_emission import post_emission_time
        out["post_emission_t"] = post_emission_time(fit.mu, fit.sig, out["amps_mean"], 0.01, ext_idx)
        say(f"  intrinsic profile of comps {ext_idx} falls below 1% of its peak at t = {out['post_emission_t']:+.3f} ms")
    except ValueError:
        pass

    if args.compare and fit.n_comp > 1:
        simple = fit_joint(t, prof, err, nu_c, comps[:-1], nu_ref, args.tau0, args.alpha0, screen=args.screen)
        cmp_ = compare_nested(simple, fit, prof.size)
        say(f"Without last component: tau = {simple.tau_ref:.3f} ± {simple.e_tau:.3f} ms, "
            f"alpha = {simple.alpha:.2f} ± {simple.e_alpha:.2f}, chi2_r = {simple.chi2_r:.3f}")
        say(f"  Delta chi2 = {cmp_['delta_chi2']:.1f} for {cmp_['delta_k']} extra params "
            f"(LR p = {cmp_['p_lr']:.2g}); Delta BIC = {cmp_['delta_bic']:+.1f}")
        out["compare"] = cmp_

    if args.compare_screens:
        fits = compare_screens(t, prof, err, nu_c, comps, nu_ref, args.tau0, args.alpha0, args.multistart)
        say("Screen comparison (same free parameters):")
        base = fits["thin"].chi2
        out["screens"] = {}
        for sc, f in fits.items():
            p = float(stats.chi2.sf(f.chi2, f.dof))
            say(f"  {sc:8s} tau = {f.tau_ref:.3f} ± {f.e_tau:.3f} ms (median delay "
                f"{f.tau_ref * MEDIAN_DELAY[sc]:.3f} ms), alpha = {f.alpha:.2f} ± {f.e_alpha:.2f}, "
                f"chi2 = {f.chi2:.1f}/{f.dof} (p = {p:.2g}), Delta chi2 vs thin = {f.chi2 - base:+.1f}")
            out["screens"][sc] = dict(tau_ref=f.tau_ref, e_tau=f.e_tau, alpha=f.alpha, e_alpha=f.e_alpha,
                                      chi2=f.chi2, dof=f.dof, p=p, delta_chi2=f.chi2 - base,
                                      mu=f.mu.tolist(), sigma=f.sig.tolist())

    with open(f"{args.output}_summary.txt", "w") as fh:
        fh.write("\n".join(log) + "\n")
    with open(f"{args.output}.json", "w") as fh:
        json.dump(out, fh, indent=2)

    if not args.no_plot:
        from frbop.scop.plotting import plot_joint_scattering
        plot_joint_scattering(fit, t, prof, tk, etk, f"{args.output}.{args.ext}", pub_col=args.pub_col)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
