"""Figures comparing forward-modelled bursts with the data (``frbop sim-plot``).

The simulations themselves (FIRES) and their noise realisations are made outside FRBop; these commands plot
their products next to the observed values, measured with the same FRBop code.

``compare``: small multiples of the 12-bin pipeline (``frbop rm-evol``) per scenario. Columns are groups of
scenarios, rows are the band-averaged PA, the PA after derotating each bin by its own RM, and the RM. Black
points: the observed ``frbop rm-evol`` .json; coloured line and band: median and 16-84th percentiles over all
noise realisations of a scenario (``perbin.json`` files, each ``{"trials": [<rm-evol style dict>, ...]}``; a
plain rm-evol .json counts as one realisation). Every curve is offset to zero weighted mean over the tail
window first.

``intrinsic``: for each scenario, the intrinsic (pre-scattering) profile and frequency-independent PA of a
two-Gaussian model (left) and the scattered noiseless simulation (right: band-averaged I, and PAs in equal
subbands over a time gate, decimated), with the observed band-averaged I and straight-line fits to the
observed subband PAs over the tail window (from the ``*_pa_joint_fit.npz`` that ``frbop scatt --pa-joint-fit``
writes).

Both read a TOML layout; environment variables in its paths are expanded, and relative paths are relative to
the TOML file. See the FRB 20250607A examples in
``examples/frb20250607a/`` of the FRBop repository.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

from frbop.utils.plotting import IBM_PALETTE, pub_width, savefig, set_pub_col, set_pub_style


def _colour(c):
    return IBM_PALETTE[c] if isinstance(c, int) else c


def _path(base, p):
    """Layout path: environment variables ($FRB_OBS, ...) and ~ expanded, then relative to the layout file."""
    p = os.path.expanduser(os.path.expandvars(p))
    if "$" in p:
        raise SystemExit(f"sim-plot: unset environment variable in layout path {p!r}")
    return p if os.path.isabs(p) else os.path.join(base, p)


def _unwrap_pa(y):
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(y, float)) * 2) / 2)


def _save(fig, out, png_dpi):
    savefig(out, dpi=600, fig=fig)
    print(f"Saved {out}")
    if png_dpi and not out.endswith(".png"):
        savefig(os.path.splitext(out)[0] + ".png", dpi=png_dpi, fig=fig)
    plt.close(fig)


# -------------------------------------------------------------------------------------------- compare
def _load_trials(path):
    d = json.load(open(path))
    return d["trials"] if "trials" in d else [d]


def tail_offset_curves(d, tail):
    """Band-averaged PA, derotated PA and RM per bin, each minus its weighted mean over the tail window
    (PA weights from the derotated-PA errors, as for the observed curve). Returns (t, [3 curves], [3 errors])."""
    tb = np.asarray(d["bin_t_ms"], float)
    pa, pc, rm = _unwrap_pa(d["bin_pa"]), _unwrap_pa(d["bin_pa_corr"]), np.asarray(d["bin_rm"], float)
    epc, erm = np.asarray(d["bin_pa_corr_err"], float), np.asarray(d["bin_rm_err"], float)
    tw = (tb > tail[0]) & (tb < tail[1])

    def ref(y, e):
        return np.sum(y[tw] / e[tw] ** 2) / np.sum(1 / e[tw] ** 2)

    return tb, [pa - ref(pa, epc), pc - ref(pc, epc), rm - ref(rm, erm)], [np.asarray(d["bin_pa_err"], float), epc, erm]


def plot_compare(cfg, base, out, png_dpi=200):
    tail, c2 = tuple(cfg.get("tail", (-0.2, 3.6))), float(cfg.get("c2_start", -1.43))
    cols = cfg["column"]
    set_pub_col(cfg.get("pub_col", 1))
    set_pub_style()
    w = pub_width()
    fig, axs = plt.subplots(3, len(cols), figsize=(w, w * cfg.get("height_ratio", 0.7)), sharex=True, sharey="row",
                            gridspec_kw=dict(hspace=0, wspace=0), squeeze=False)
    to, yo, eo = tail_offset_curves(_load_trials(_path(base, cfg["observed"]))[0], tail)
    mo = to > c2
    for j, col in enumerate(cols):
        axs[0, j].set_title(col.get("title", ""), fontsize=7.5)
        for i in range(3):
            axs[i, j].axvspan(*tail, color="0.5", alpha=0.08, lw=0)
            axs[i, j].grid(True, alpha=0.3)
            axs[i, j].errorbar(to[mo], yo[i][mo], eo[i][mo], fmt="o", color="k", ms=2.8, lw=0.8, capsize=0, zorder=5,
                               label="Observed" if (i == 0 and j == 0) else None)
        for run in col.get("run", []):
            files = sorted(glob.glob(_path(base, run["glob"])))
            if not files:
                raise SystemExit(f"sim-plot compare: no files match {run['glob']}")
            Y = [[], [], []]
            for p in files:
                for d in _load_trials(p):
                    tb, ys, _ = tail_offset_curves(d, tail)
                    for i in range(3):
                        Y[i].append(ys[i])
            print(f"  {run['label']}: {len(Y[0])} realisations from {len(files)} file(s)")
            m, colr = tb > c2, _colour(run.get("colour", 0))
            for i in range(3):
                a = np.array(Y[i])
                lo, hi = np.nanpercentile(a, [16, 84], 0)
                axs[i, j].fill_between(tb[m], lo[m], hi[m], color=colr, alpha=0.25, lw=0)
                axs[i, j].plot(tb[m], np.nanmedian(a, 0)[m], color=colr, lw=1.3, label=run["label"] if i == 0 else None)
        axs[0, j].legend(loc="lower left", fontsize=6.5, frameon=False, handlelength=1.5)
    axs[0, 0].set_ylabel(r"$\Delta$PA [deg.]")
    axs[1, 0].set_ylabel(r"$\Delta$PA$_{\rm derot}$ [deg.]")
    axs[2, 0].set_ylabel(r"$\Delta$RM [rad m$^{-2}$]")
    for ax in axs[2]:
        ax.set_xlabel("Time [ms]")
    for i, yl in enumerate(cfg.get("ylim", [(-45, 45), (-50, 50), (-9, 9)])):
        axs[i, 0].set_ylim(*yl)
    _save(fig, out, png_dpi)


# ------------------------------------------------------------------------------------------ intrinsic
def intrinsic_model(kind, t, mu, sigma, amp, dpa=-60.0, phase0=0.0, offset_deg=-30.0):
    """Normalised intrinsic I (sum of Gaussians) and frequency-independent PA [deg]:
    'ramp' (dpa deg/ms about phase0), 'offset' (the last component rotated by offset_deg; Stokes-weighted PA of
    the overlapping components, shifted to zero mean of the two levels) or 'const'."""
    mu, amp = np.asarray(mu, float), np.asarray(amp, float)
    sig = np.broadcast_to(np.asarray(sigma, float), mu.shape)
    g = amp[:, None] * np.exp(-0.5 * ((t[None] - mu[:, None]) / sig[:, None]) ** 2)
    I = g.sum(0)
    if kind == "ramp":
        pa = dpa * (t - phase0)
    elif kind == "offset":
        z = g[:-1].sum(0) + g[-1] * np.exp(2j * np.radians(offset_deg))
        pa = np.degrees(np.angle(z)) / 2 - offset_deg / 2
    elif kind == "const":
        pa = np.zeros_like(t)
    else:
        raise ValueError(f"unknown intrinsic PA kind {kind!r}")
    return I / I.max(), pa


def subband_pa(ds, f, t, gate, dec, nsub):
    """Band-averaged I and PAs [deg] of ``nsub`` equal subbands over the time gate, decimated by ``dec``,
    after removing the mean of the first 10% of the bins. Returns (t_dec, pa[nsub, nt], freq[nsub], I(t)),
    subbands in descending frequency."""
    if f[0] < f[-1]:
        f, ds = f[::-1], ds[:, ::-1]
    off = ds.shape[2] // 10
    i_, q, u = (ds[k] - ds[k, :, :off].mean(1)[:, None] for k in range(3))
    g = slice(*gate)
    nt = (gate[1] - gate[0]) // dec * dec
    tc = t[g][:nt].reshape(-1, dec).mean(1)
    pas, fr = [], []
    for c in np.array_split(np.arange(len(f)), nsub):
        qq = q[c][:, g].mean(0)[:nt].reshape(-1, dec).mean(1)
        uu = u[c][:, g].mean(0)[:nt].reshape(-1, dec).mean(1)
        pas.append(np.degrees(np.unwrap(np.arctan2(uu, qq)) / 2))
        fr.append(f[c].mean())
    o = np.argsort(fr)[::-1]
    return tc, np.array(pas)[o], np.array(fr)[o], np.nanmean(i_, 0)


def _load_observed_subband(path):
    if path.endswith(".pkl"):
        r = pickle.load(open(path, "rb"))
    else:
        r = dict(np.load(path))
    return np.asarray(r["t"]), np.asarray(r["pa_deg"]), np.asarray(r["pa_err_deg"])


def plot_intrinsic(cfg, base, out, png_dpi=150):
    obs = cfg["observed"]
    t_obs, f_obs = np.load(_path(base, obs["time"])), np.load(_path(base, obs["freq"]))
    md = cfg["model"]
    gate, dec, nsub = tuple(cfg.get("gate", (491, 880))), int(cfg.get("decimate", 8)), int(cfg.get("n_sub", 4))
    tail, t_post = tuple(cfg.get("tail", (-0.31, 1.98))), cfg.get("t_post", None)
    xl = tuple(cfg.get("xlim", (-1.7, 3.6)))
    rows = cfg["row"]
    cols = [IBM_PALETTE[i % len(IBM_PALETTE)] for i in range(nsub)]
    set_pub_col(cfg.get("pub_col", 1))
    set_pub_style()

    # observed band-averaged I (flagged channels NaN, off-pulse median removed)
    I_obs = np.load(_path(base, obs["cube"]), mmap_mode="r")[0].astype(float)
    if obs.get("flag"):
        flag = np.load(_path(base, obs["flag"]))
        if flag.dtype == bool and flag.size == I_obs.shape[0]:
            I_obs[flag] = np.nan
        else:
            I_obs[np.asarray(flag, int)] = np.nan
    I_obs = np.nanmean(I_obs, 0)
    I_obs -= np.nanmedian(I_obs[t_obs < obs.get("offpulse_before", -6.0)])
    # observed subband PA straight-line fits over the tail window
    to, pao, eo = _load_observed_subband(_path(base, obs["subband"]))
    w = (to >= tail[0] - 1e-9) & (to <= tail[1] + 1e-9)
    ref_o = np.nansum(pao[w] / eo[w] ** 2) / np.nansum(1 / eo[w] ** 2)
    obs_fit = []
    for k in range(pao.shape[1]):
        W = 1 / eo[w, k] ** 2
        A = np.vstack([np.ones(w.sum()), to[w]]).T
        obs_fit.append(np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * pao[w, k])))

    tt = np.linspace(*xl, 4000)
    w_ = pub_width()
    fig = plt.figure(figsize=(w_, w_ * cfg.get("height_ratio", 1.13)), layout="none")
    outer = fig.add_gridspec(len(rows), 2, hspace=0.36, wspace=0.22, left=0.075, right=0.985, top=0.96, bottom=0.05)
    axes = []
    for i, row in enumerate(rows):
        pair = []
        for j in range(2):
            sg = outer[i, j].subgridspec(2, 1, height_ratios=[0.8, 1.5], hspace=0)
            aI = fig.add_subplot(sg[0])
            aP = fig.add_subplot(sg[1], sharex=aI)
            aI.tick_params(labelbottom=False)
            pair.append((aI, aP))
        (aI0, aP0), (aI1, aP1) = pair
        kind = row["kind"]
        I, pa = intrinsic_model(kind, tt, md["mu"], md["sigma"], md["amp"], md.get("dpa", -60.0),
                                md.get("phase0", 0.0), md.get("offset_deg", -30.0))
        on = I >= 0.01
        aI0.plot(tt, I, color="k", lw=0.9)
        aP0.plot(tt, np.where(on, pa, np.nan), color="k", lw=1.1)
        dotted = tuple(cfg.get("dotted_pa_range", (-1.6, 0.2)))
        aP0.plot(tt, np.where(~on & (tt > dotted[0]) & (tt < dotted[1]), pa, np.nan), color="k", lw=0.6, ls=":")
        note = row.get("note") or {"ramp": f"PA ramp ${md.get('dpa', -60.0):.0f}^\\circ$ ms$^{{-1}}$",
                                   "offset": f"${md.get('offset_deg', -30.0):.0f}^\\circ$ step between sub-pulses",
                                   "const": "constant PA; RM($t_{\\rm d}$) applied in the screen"}[kind]
        aP0.text(0.97, 0.9, note, transform=aP0.transAxes, ha="right", va="top", fontsize=6.5)
        aP0.set_ylim(-45, 45)
        aP0.set_yticks([-30, 0, 30])
        prof = _path(base, row["profile"])
        ds = np.load(os.path.join(prof, "mean_ds.npy") if os.path.isdir(prof) else prof).astype(float)
        tc, pas, fr, Ib = subband_pa(ds, f_obs.copy(), t_obs, gate, dec, nsub)
        Ib = Ib / np.nanmax(Ib)
        Io = I_obs / np.nanmax(I_obs[(t_obs > -2) & (t_obs < 4)])
        aI1.plot(t_obs, Io, color="0.6", lw=0.6, label="observed" if i == 0 else None)
        aI1.plot(t_obs, Ib, color="k", lw=0.9, label="simulated" if i == 0 else None)
        m, mw = (tc >= xl[0]) & (tc <= xl[1]), (tc >= tail[0]) & (tc <= tail[1])
        ref = np.mean(pas[:, mw])
        for k in range(nsub):
            y = pas[k] + 180 * np.round((np.mean(pas[:, mw]) - np.mean(pas[k, mw])) / 180)
            aP1.plot(tc[m], y[m] - ref, color=cols[k], lw=1.0, label=f"{fr[k]:.1f} MHz" if i == 0 else None)
            b, ts = obs_fit[k], np.array(tail)
            aP1.plot(ts, b[0] + b[1] * ts - ref_o, color=cols[k], lw=0.9, ls="--", alpha=0.75)
        aP1.set_ylim(*cfg.get("scattered_pa_ylim", (-25, 30)))
        aP1.set_yticks([-20, 0, 20])
        for aI, aP in pair:
            aI.set_ylim(-0.08, 1.15)
            aI.set_yticks([0, 1])
            aI.set_xlim(*xl)
            for a in (aI, aP):
                a.grid(True, alpha=0.3)
        if t_post is not None:
            for a in (aI1, aP1):
                a.axvline(t_post, color="0.35", ls=":", lw=0.9)
            if i == 0:
                aI1.text(t_post + 0.05, 0.3, "emission\nends", fontsize=5.5, color="0.3", ha="left", va="center")
        aP1.axvspan(*tail, color="0.5", alpha=0.08, lw=0)
        aI0.set_title(row.get("title", ""), loc="left", fontsize=7.5, x=0.0, pad=3)
        if i == 0:
            aI0.text(0.98, 0.85, "intrinsic", transform=aI0.transAxes, ha="right", va="top", fontsize=6.5)
            aI1.text(0.98, 0.85, "scattered", transform=aI1.transAxes, ha="right", va="top", fontsize=6.5)
        aI0.set_ylabel("$I$", fontsize=7)
        aP0.set_ylabel("PA [deg.]", fontsize=7)
        aP1.set_ylabel("$\\Delta$PA [deg.]", fontsize=7)
        if i < len(rows) - 1:
            for a in (aP0, aP1):
                a.tick_params(labelbottom=False)
        else:
            for a in (aP0, aP1):
                a.set_xlabel("Time [ms]")
        axes.append(pair)
    top = axes[0][1][1]
    hs = [Line2D([], [], color="0.25", lw=1.0), Line2D([], [], color="0.25", lw=0.9, ls="--")]
    leg = top.legend(hs, ["simulation (solid)", "observed data: linear fit (dashed)"], loc="upper right",
                     fontsize=5.5, frameon=True, framealpha=0.9, edgecolor="0.7", handlelength=2.0)
    top.add_artist(leg)
    top.legend(loc="lower left", ncol=nsub, fontsize=5.5, handlelength=1.2, columnspacing=0.8, frameon=False)
    axes[0][1][0].legend(loc="upper right", bbox_to_anchor=(0.995, 0.72), fontsize=5.5, frameon=False, handlelength=1.2)
    _save(fig, out, png_dpi)


# ------------------------------------------------------------------------------------------------ CLI
def build_parser():
    ap = argparse.ArgumentParser(prog="frbop sim-plot", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("figure", choices=("compare", "intrinsic"), help="Which figure")
    ap.add_argument("layout", help="TOML layout file (relative paths in it are relative to this file)")
    ap.add_argument("-o", "--output", required=True, help="Output figure (extension sets the format)")
    ap.add_argument("--png-dpi", type=int, default=None,
                    help="Also write a PNG at this dpi (default: none)")
    return ap


def main(argv: Optional[Sequence[str]] = None):
    args = build_parser().parse_args(argv)
    with open(args.layout, "rb") as fh:
        cfg = tomllib.load(fh)
    base = os.path.dirname(os.path.abspath(args.layout))
    (plot_compare if args.figure == "compare" else plot_intrinsic)(cfg, base, args.output, args.png_dpi)


if __name__ == "__main__":
    main()
