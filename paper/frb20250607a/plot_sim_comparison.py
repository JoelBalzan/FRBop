"""FRB 20250607A Figure "fig: sims" (FRB_250607_sim_comparison.pdf): observed vs simulated 12-bin PA, derotated PA and RM.

Columns are groups of scenarios, rows the band-averaged PA, the PA after derotating each bin by its own RM, and the
RM. Black points: the observed ``frbop rm-evol`` .json; coloured line and band: median and 16-84th percentiles over
all noise realisations of a scenario (``perbin.json`` files, each ``{"trials": [<rm-evol style dict>, ...]}``, made
with FIRES by sims/run_sims.sh). Every curve is offset to zero weighted mean
over the tail window first.

Paths come from $FRB_FIGS (for the rm-evol .json, see make_figures.sh) and $FRB_SIMS (the folder with thin/ and
screens/; default data/perbin next to this script, the trials used for the paper). Usage: python plot_sim_comparison.py FRB_250607_sim_comparison.pdf
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from frbop.utils.plotting import IBM_PALETTE, pub_width, savefig, set_pub_col, set_pub_style  # noqa: E402

# The per-seed noise trials used for the paper are committed in data/perbin; set FRB_SIMS to use others
# (e.g. the output of sims/run_sims.sh).
os.environ.setdefault("FRB_SIMS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "perbin"))

CFG = dict(
    observed="$FRB_FIGS/work/rm_evol/FRB_250607_rm_evolution.json",   # frbop rm-evol output
    tail=(-0.2, 3.6),       # window the curves are offset to zero weighted mean over (ms)
    c2_start=-1.43,         # plot bins with t > this (ms)
    pub_col=1, height_ratio=0.7,
    ylim=[(-45, 45), (-50, 50), (-9, 9)],
    column=[
        dict(title="Scenario 1: intrinsic PA variation", run=[
            dict(glob="$FRB_SIMS/thin/paswing60_s*/perbin.json", label=r"1a: PA ramp $-60^\circ$ ms$^{-1}$", colour=0),
            dict(glob="$FRB_SIMS/thin/subpa30_s*/perbin.json", label=r"1b: sub-pulse PA offset $-30^\circ$", colour=3)]),
        dict(title="Scenario 2: delay-dependent RM", run=[
            dict(glob="$FRB_SIMS/thin/drm10_s*/perbin.json",
                 label=r"2: $d{\rm RM}/dt_{\rm d}=-1.0$ rad m$^{-2}$ ms$^{-1}$", colour=2)]),
        dict(title="Scenario 3: non-exponential kernels", run=[
            dict(glob="$FRB_SIMS/screens/paswing60_thick_s*/perbin.json",
                 label=r"3a: thick screen, PA ramp $-60^\circ$ ms$^{-1}$", colour=4),
            dict(glob="$FRB_SIMS/screens/paswing60_uniform_s*/perbin.json",
                 label=r"3b: uniform medium, PA ramp $-60^\circ$ ms$^{-1}$", colour=1)]),
    ],
)


def _colour(c):
    return IBM_PALETTE[c] if isinstance(c, int) else c


def _path(p):
    """Environment variables ($FRB_OBS, ...) and ~ expanded."""
    p = os.path.expanduser(os.path.expandvars(p))
    if "$" in p:
        raise SystemExit(f"unset environment variable in path {p!r}")
    return p


def _unwrap_pa(y):
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(y, float)) * 2) / 2)


def _save(fig, out, png_dpi):
    savefig(out, dpi=600, fig=fig)
    print(f"Saved {out}")
    if png_dpi and not out.endswith(".png"):
        savefig(os.path.splitext(out)[0] + ".png", dpi=png_dpi, fig=fig)
    plt.close(fig)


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


def plot_compare(cfg, out, png_dpi=None):
    tail, c2 = tuple(cfg.get("tail", (-0.2, 3.6))), float(cfg.get("c2_start", -1.43))
    cols = cfg["column"]
    set_pub_col(cfg.get("pub_col", 1))
    set_pub_style()
    w = pub_width()
    fig, axs = plt.subplots(3, len(cols), figsize=(w, w * cfg.get("height_ratio", 0.7)), sharex=True, sharey="row",
                            gridspec_kw=dict(hspace=0, wspace=0), squeeze=False)
    to, yo, eo = tail_offset_curves(_load_trials(_path(cfg["observed"]))[0], tail)
    mo = to > c2
    for j, col in enumerate(cols):
        axs[0, j].set_title(col.get("title", ""), fontsize=7.5)
        for i in range(3):
            axs[i, j].axvspan(*tail, color="0.5", alpha=0.08, lw=0)
            axs[i, j].grid(True, alpha=0.3)
            axs[i, j].errorbar(to[mo], yo[i][mo], eo[i][mo], fmt="o", color="k", ms=2.8, lw=0.8, capsize=0, zorder=5,
                               label="Observed" if (i == 0 and j == 0) else None)
        for run in col.get("run", []):
            files = sorted(glob.glob(_path(run["glob"])))
            if not files:
                raise SystemExit(f"no files match {run['glob']}")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("output", help="Output figure (extension sets the format)")
    ap.add_argument("--png-dpi", type=int, default=None, help="Also write a PNG at this dpi")
    args = ap.parse_args()
    plot_compare(CFG, args.output, args.png_dpi)


if __name__ == "__main__":
    main()
