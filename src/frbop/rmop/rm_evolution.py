"""Time-resolved RM and PA evolution tests.

The on-pulse window is split into ``n_bins`` equal time bins. In each bin the RM,
the band-averaged PA and the PA derotated by that bin's own RM are measured with
RM synthesis (``fit_rm_time_series``; RM-Tools theoretical errors). From these:

  * dRM/dt: weighted straight-line slope of the bin RMs for t > ``fit_start``,
    with chi2 and dof of the straight line;
  * tail slopes over ``tail`` = (t0, t1): weighted slopes of the RM, the
    band-averaged PA and the derotated PA;
  * tail constancy: chi2 of a constant fitted to the PA and the derotated PA over
    the tail, with the equivalent two-sided Gaussian significance; the PA chi2 is
    also given with the derotated-PA errors, so the two compare directly;
  * half-band test (optional, ``split_freq``): RM fitted separately below and
    above ``split_freq`` in each bin; weighted mean difference, chi2 against zero
    and significance. Faraday rotation gives the same RM in both halves.

PAs are unwrapped modulo 180 deg before fitting slopes.

Example (FRB 20250607A, Section 3.2 and Appendix D)::

    frbop rm-evol FRB_250607_ds.npy --freq FRB_250607_htr_freq.npy \\
        --time FRB_250607_htr_time.npy --flag flagged_channels.npy \\
        --window-idx 340 874 --n-bins 12 --fit-start -1.43 --tail -0.2 3.6 \\
        --split-freq 919.5 --output FRB_250607_rm_evolution
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from frbop.utils.stokes_io import load_dspec_with_axes

from .fitter import RMFitter, fit_rm_time_series

C = 299792458.0


def wslope(x, y, e):
    """Weighted straight-line fit. Returns (slope, slope_err, chi2, dof); NaNs if < 3 points."""
    x, y, e = map(np.asarray, (x, y, e))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan, 0
    w = 1 / e[ok] ** 2
    A = np.vstack([np.ones(ok.sum()), x[ok]]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    beta = cov @ (A.T @ (w * y[ok]))
    chi2 = float(np.sum(w * (y[ok] - A @ beta) ** 2))
    return float(beta[1]), float(np.sqrt(cov[1, 1])), chi2, int(ok.sum() - 2)


def chi2_const(y, e):
    """chi2 of the weighted mean."""
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
    w = 1 / e[ok] ** 2
    m = np.sum(w * y[ok]) / np.sum(w)
    return float(np.sum((y[ok] - m) ** 2 * w)), int(ok.sum() - 1)


def sigma_from_chi2(chi2, dof):
    """Two-sided Gaussian-equivalent significance of a chi2 for dof."""
    if not dof > 0 or not np.isfinite(chi2):
        return np.nan
    p = stats.chi2.sf(chi2, dof)
    return float(stats.norm.isf(p / 2)) if p > 0 else np.inf


def _unwrap_deg(pa):
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(pa, float)) * 2) / 2)


def rm_evolution(freq_hz, ds, time, window_idx: Tuple[int, int], n_bins=12, offpulse_std=None,
                 fit_start: Optional[float] = None, tail: Optional[Tuple[float, float]] = None,
                 split_freq_hz: Optional[float] = None, rm_range=(-1000, 1000), n_rm=2000,
                 jackknife_k=0) -> Dict:
    """Run the tests on a Stokes cube.

    Parameters
    ----------
    freq_hz : (nchan,) ascending channel frequencies [Hz].
    ds : (4, nchan, ntime) Stokes cube; flagged channels NaN.
    time : (ntime,) time axis [ms].
    window_idx : first and last time sample (inclusive) of the on-pulse window.
    offpulse_std : (4, nchan) per-channel off-pulse noise.
    fit_start : only bins with t > fit_start enter dRM/dt (default: all).
    tail : (t0, t1) window [ms] for the tail slopes and constancy tests.
    split_freq_hz : enable the half-band test, splitting at this frequency.
    """
    freq_hz = np.asarray(freq_hz, float)
    lo, hi = map(int, window_idx)
    sl = slice(lo, hi + 1)
    region = {"time": time[sl], "I": ds[0][:, sl].T, "Q": ds[1][:, sl].T, "U": ds[2][:, sl].T,
              "V": ds[3][:, sl].T}
    r = fit_rm_time_series(freq_hz, region, n_time_bins=n_bins, offpulse_std=offpulse_std,
                           rm_range=rm_range, n_rm=n_rm, jackknife_k=jackknife_k)
    tb = np.asarray(r["time"], float)
    rm, erm = np.asarray(r["rm"], float), np.asarray(r["rm_err"], float)
    pa, epa = _unwrap_deg(r["pa_deg"]), np.asarray(r["pa_err_deg"], float)
    pc, epc = _unwrap_deg(r["pa_corr_deg"]), np.asarray(r["pa_corr_err_deg"], float)

    out = dict(n_bins=int(n_bins), window_idx=[lo, hi], window_ms=[float(time[lo]), float(time[hi])],
               fit_start=fit_start, tail=list(tail) if tail else None,
               bin_t_ms=tb.tolist(), bin_rm=rm.tolist(), bin_rm_err=erm.tolist(),
               bin_pa=pa.tolist(), bin_pa_err=epa.tolist(),
               bin_pa_corr=pc.tolist(), bin_pa_corr_err=epc.tolist())

    sel = tb > fit_start if fit_start is not None else np.ones_like(tb, bool)
    s, es, chi, dof = wslope(tb[sel], rm[sel], erm[sel])
    out.update(drm_dt=s, drm_dt_err=es, drm_dt_chi2=chi, drm_dt_dof=dof)

    if tail is not None:
        tw = (tb > tail[0]) & (tb < tail[1]) & np.isfinite(pa) & np.isfinite(pc)
        for key, y, e in (("drm_dt_tail", rm, erm), ("dpa_tail", pa, epa), ("dpa_derot", pc, epc)):
            s, es, chi, dof = wslope(tb[tw], y[tw], e[tw])
            out.update({key: s, key + "_err": es})
        for key, y, e in (("pa_const", pa, epa), ("pa_derot_const", pc, epc)):
            chi, dof = chi2_const(y[tw], e[tw])
            out.update({key + "_chi2": chi, key + "_dof": dof, key + "_sigma": sigma_from_chi2(chi, dof)})
        # original PA with the derotated-PA errors: same errors for both, so the two chi2 compare directly
        chi, dof = chi2_const(pa[tw], epc[tw])
        out.update(pa_const_chi2_derot_errs=chi, pa_const_p_derot_errs=float(stats.chi2.sf(chi, dof)))

    if split_freq_hz is not None:
        out.update(halfband_test(freq_hz, ds, time, (lo, hi), n_bins, offpulse_std, split_freq_hz,
                                 t_min=fit_start, rm_range=rm_range, n_rm=n_rm))
    return out


def halfband_test(freq_hz, ds, time, window_idx, n_bins, offpulse_std, split_freq_hz, t_min=None,
                  rm_range=(-1000, 1000), n_rm=2000) -> Dict:
    """RM below and above ``split_freq_hz`` in each time bin (same bins as ``rm_evolution``)."""
    lo, hi = window_idx
    n = hi - lo + 1
    bs = int(np.ceil(n / n_bins))
    low = freq_hz < split_freq_hz
    osd = np.asarray(offpulse_std, float)

    def rm_half(I, Q, U, sel, nt):
        fit = RMFitter(freq_hz[sel], I[sel], Q[sel], U[sel])
        ni = np.nanmedian(osd[0][sel]) / np.sqrt(nt)
        nq = np.nanmedian(osd[1][sel]) / np.sqrt(nt)
        nu = np.nanmedian(osd[2][sel]) / np.sqrt(nt)
        r = fit._fit_rm_with_rmtools(rm_range, n_rm, noise_i=ni, noise_q=nq, noise_u=nu)
        return r.get("rm_clean_peak", r["rm_peak"]), r["dphi_peak_pi_fit"]

    tmid, rlo, elo, rhi, ehi = [], [], [], [], []
    for k in range(n_bins):
        a = lo + k * bs
        b = min(lo + (k + 1) * bs, hi + 1)
        if b <= a or (t_min is not None and time[(a + b) // 2] <= t_min):
            continue
        I, Q, U = (np.nanmean(ds[s][:, a:b], 1) for s in range(3))
        (x1, e1), (x2, e2) = rm_half(I, Q, U, low, b - a), rm_half(I, Q, U, ~low, b - a)
        tmid.append(float(time[(a + b) // 2])); rlo.append(x1); elo.append(e1); rhi.append(x2); ehi.append(e2)
    rlo, elo, rhi, ehi = map(np.asarray, (rlo, elo, rhi, ehi))
    dif, edif = rlo - rhi, np.hypot(elo, ehi)
    ok = np.isfinite(dif) & (edif > 0)
    w = 1 / edif[ok] ** 2
    chi2 = float(np.sum(dif[ok] ** 2 * w))
    dof = int(ok.sum())
    return dict(halfband_split_mhz=split_freq_hz / 1e6, halfband_t_ms=tmid,
                halfband_rm_lo=rlo.tolist(), halfband_rm_lo_err=elo.tolist(),
                halfband_rm_hi=rhi.tolist(), halfband_rm_hi_err=ehi.tolist(),
                halfband_mean_diff=float(np.sum(w * dif[ok]) / np.sum(w)),
                halfband_mean_diff_err=float(1 / np.sqrt(np.sum(w))),
                halfband_chi2=chi2, halfband_dof=dof, halfband_sigma=sigma_from_chi2(chi2, dof))


def load_cube(ds_path, freq_path, time_path, flag_path=None):
    """Load a (4, nchan, ntime) cube; return ascending freq [Hz], cube with flagged channels NaN, time [ms]."""
    ds, f, t, flag = load_dspec_with_axes(ds_path, freq_path, time_path)
    ds, f, t = ds.astype(float), f.astype(float), t.astype(float)
    f = f * 1e6 if np.nanmax(f) < 1e5 else f
    o = np.argsort(f)
    ds, f = ds[:, o, :], f[o]
    if flag_path:
        flag = np.load(flag_path).astype(bool)
    if flag is not None:
        ds[:, flag[o], :] = np.nan
    return f, ds, t


def summary_lines(r: Dict):
    g = lambda k: r.get(k, np.nan)
    L = [f"Window {r['window_ms'][0]:.3f} to {r['window_ms'][1]:.3f} ms, {r['n_bins']} bins",
         f"dRM/dt (t > {r['fit_start']}) = {g('drm_dt'):+.3f} ± {g('drm_dt_err'):.3f} rad m^-2 ms^-1 "
         f"(chi2 = {g('drm_dt_chi2'):.1f} for {r['drm_dt_dof']} dof)"]
    if r.get("tail"):
        L += [f"Tail {r['tail'][0]} to {r['tail'][1]} ms:",
              f"  dRM/dt = {g('drm_dt_tail'):+.3f} ± {g('drm_dt_tail_err'):.3f} rad m^-2 ms^-1",
              f"  PA slope = {g('dpa_tail'):+.2f} ± {g('dpa_tail_err'):.2f} deg/ms; constant PA: "
              f"chi2 = {g('pa_const_chi2'):.1f}/{r['pa_const_dof']} ({g('pa_const_sigma'):.1f} sigma); with derotated-PA "
              f"errors chi2 = {g('pa_const_chi2_derot_errs'):.1f} (p = {g('pa_const_p_derot_errs'):.2g})",
              f"  derotated PA slope = {g('dpa_derot'):+.2f} ± {g('dpa_derot_err'):.2f} deg/ms; constant: "
              f"chi2 = {g('pa_derot_const_chi2'):.1f}/{r['pa_derot_const_dof']} ({g('pa_derot_const_sigma'):.1f} sigma)"]
    if "halfband_mean_diff" in r:
        L += [f"Half-band RM (split {r['halfband_split_mhz']:.1f} MHz): mean low - high = "
              f"{g('halfband_mean_diff'):+.2f} ± {g('halfband_mean_diff_err'):.2f} rad m^-2; "
              f"chi2 = {g('halfband_chi2'):.1f}/{r['halfband_dof']} ({g('halfband_sigma'):.1f} sigma)"]
    return L


def plot_rm_evolution(r: Dict, output, pub_col=1):
    import matplotlib.pyplot as plt
    from frbop.utils.plotting import IBM_PALETTE, pub_width, savefig, set_pub_col, set_pub_style
    set_pub_col(pub_col)
    set_pub_style()
    w = pub_width()
    fig, ax = plt.subplots(3, 1, figsize=(w, w * 1.2), sharex=True, gridspec_kw=dict(hspace=0))
    t = np.asarray(r["bin_t_ms"])
    for a, y, e, lab in ((ax[0], "bin_pa", "bin_pa_err", r"PA [deg.]"),
                         (ax[1], "bin_pa_corr", "bin_pa_corr_err", r"PA$_{\rm derot}$ [deg.]"),
                         (ax[2], "bin_rm", "bin_rm_err", r"RM [rad m$^{-2}$]")):
        a.errorbar(t, r[y], r[e], fmt="o-", color="k", ms=3, lw=0.8, elinewidth=0.7, capsize=0)
        a.set_ylabel(lab)
        a.grid(True, alpha=0.3)
        if r.get("tail"):
            a.axvspan(*r["tail"], color="0.5", alpha=0.08, lw=0)
    if np.isfinite(r.get("drm_dt", np.nan)):
        sel = t > r["fit_start"] if r["fit_start"] is not None else np.ones_like(t, bool)
        rm, erm = np.asarray(r["bin_rm"])[sel], np.asarray(r["bin_rm_err"])[sel]
        ww = 1 / erm ** 2
        c = np.sum(ww * (rm - r["drm_dt"] * t[sel])) / np.sum(ww)
        ax[2].plot(t[sel], c + r["drm_dt"] * t[sel], color=IBM_PALETTE[2], lw=1.2,
                   label=rf"$d{{\rm RM}}/dt={r['drm_dt']:+.2f}\pm{r['drm_dt_err']:.2f}$")
        ax[2].legend(loc="best", fontsize=7)
    if "halfband_t_ms" in r:
        th = np.asarray(r["halfband_t_ms"])
        ax[2].errorbar(th - 0.05, r["halfband_rm_lo"], r["halfband_rm_lo_err"], fmt="v", color=IBM_PALETTE[0],
                       ms=2.5, elinewidth=0.5, capsize=0, alpha=0.8,
                       label=f"< {r['halfband_split_mhz']:.0f} MHz")
        ax[2].errorbar(th + 0.05, r["halfband_rm_hi"], r["halfband_rm_hi_err"], fmt="^", color=IBM_PALETTE[3],
                       ms=2.5, elinewidth=0.5, capsize=0, alpha=0.8,
                       label=f"> {r['halfband_split_mhz']:.0f} MHz")
        ax[2].legend(loc="best", fontsize=7)
    ax[2].set_xlabel("Time [ms]")
    savefig(output, fig=fig)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="Time-resolved RM / PA evolution tests (binned RM synthesis)")
    ap.add_argument("ds", help="Stokes cube (4 x nchan x ntime) .npy, or *_stokes.npz archive")
    ap.add_argument("--freq", default=None, help="Frequency axis .npy [MHz or Hz] (not needed for a .npz archive)")
    ap.add_argument("--time", default=None, help="Time axis .npy [ms] (not needed for a .npz archive)")
    ap.add_argument("--flag", default=None, help="Boolean flagged-channel mask .npy (same order as --freq)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--window-idx", type=int, nargs=2, metavar=("I0", "I1"),
                   help="First and last on-pulse time sample (inclusive)")
    g.add_argument("--window", type=float, nargs=2, metavar=("T0", "T1"), help="On-pulse window [ms]")
    ap.add_argument("--n-bins", type=int, default=12, help="Number of time bins (default 12)")
    ap.add_argument("--fit-start", type=float, default=None, help="Bins with t > this enter dRM/dt [ms]")
    ap.add_argument("--tail", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                    help="Tail window for slopes and constancy tests [ms]")
    ap.add_argument("--split-freq", type=float, default=None, help="Half-band test split frequency [MHz]")
    ap.add_argument("--offpulse-before", type=float, default=-6.0,
                    help="Off-pulse noise from t < this [ms] (default -6)")
    ap.add_argument("--rm-range", type=float, nargs=2, default=(-1000, 1000))
    ap.add_argument("--n-rm", type=int, default=2000)
    ap.add_argument("--jackknife-k", type=int, default=0, help="Jackknife subsets per bin (0 = theoretical errors)")
    ap.add_argument("--output", default="rm_evolution", help="Output stem (.json, _summary.txt, figure)")
    ap.add_argument("--ext", default="pdf")
    ap.add_argument("--pub-col", type=float, default=1)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    f, ds, t = load_cube(args.ds, args.freq, args.time, args.flag)
    if args.window_idx:
        win = tuple(args.window_idx)
    else:
        win = (int(np.searchsorted(t, args.window[0])), int(np.searchsorted(t, args.window[1], "right") - 1))
    osd = np.nanstd(ds[:, :, t < args.offpulse_before], axis=2)
    r = rm_evolution(f, ds, t, win, args.n_bins, osd, args.fit_start, tuple(args.tail) if args.tail else None,
                     args.split_freq * 1e6 if args.split_freq else None, tuple(args.rm_range), args.n_rm,
                     args.jackknife_k)
    lines = summary_lines(r)
    print("\n".join(lines))
    with open(f"{args.output}_summary.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(f"{args.output}.json", "w") as fh:
        json.dump(r, fh, indent=1)
    if not args.no_plot:
        plot_rm_evolution(r, f"{args.output}.{args.ext}", pub_col=args.pub_col)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
