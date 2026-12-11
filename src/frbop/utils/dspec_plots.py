"""Publication dynamic-spectrum figures of an observed burst (``frbop ds-plot``).

Two layouts, ported from the FIRES ``lv`` and ``qu`` plot modes so the figures can be made from FRBop alone:

* ``lv``: frequency-summed I, L and V above the Stokes I dynamic spectrum (asinh colour scale), with
  shaded, labelled component windows (C1, C2, ...);
* ``qu``: Q/L above U/L dynamic spectra, pixels with L below ``--qu-snr-min`` times the per-channel noise
  shown grey, with dashed lines at the component-window edges (``--qu-raw`` plots Q and U instead).

The data are scrunched first (``-ts``/``-fs``, block means). The profiles are sums over frequency; L is
debiased as in FIRES (L = sqrt(L_meas^2 - sigma_L^2) where L_meas / sigma_L >= 1.57, else 0), with the
noise taken from the bins before the 95%-flux boxcar window of the I profile. No RM correction is applied:
pass data already derotated.

Component windows are given in raw (unscrunched) time-bin indices, e.g. for FRB 20250607A::

    frbop ds-plot -c FRB_250607_ds.npy -f FRB_250607_htr_freq.npy -t FRB_250607_htr_time.npy \\
        --mode lv -ts 10 -fs 8 --component 321 482 --component 491 880 --label-dx 0 -0.15 \\
        --pub-col 2 -o FRB_250607_htr_t_0.0 --ext pdf
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from frbop.utils.cli_args import add_axes, add_output, add_stokes_inputs
from frbop.utils.plotting import IBM_PALETTE, pub_width, savefig, set_pub_col, set_pub_style
from frbop.utils.stokes_io import extract_stokes_components, load_dspec_with_axes

ASPECT = 1.414
COMPONENT_COLOURS = (IBM_PALETTE[4], IBM_PALETTE[1], IBM_PALETTE[2], IBM_PALETTE[0], IBM_PALETTE[3])


# ----------------------------------------------------------------------------------------------- data
def scrunch(ds: np.ndarray, freq: np.ndarray, time: np.ndarray, t_scrunch: int = 1, f_scrunch: int = 1):
    """Block-average a (nstokes, nfreq, ntime) cube by integer factors (trailing partial blocks dropped)."""
    if t_scrunch > 1:
        nt = ds.shape[2] // t_scrunch * t_scrunch
        ds = np.nanmean(ds[:, :, :nt].reshape(ds.shape[0], ds.shape[1], -1, t_scrunch), axis=3)
        time = time[:nt].reshape(-1, t_scrunch).mean(1)
    if f_scrunch > 1:
        nf = ds.shape[1] // f_scrunch * f_scrunch
        ds = np.nanmean(ds[:, :nf].reshape(ds.shape[0], -1, f_scrunch, ds.shape[2]), axis=2)
        freq = freq[:nf].reshape(-1, f_scrunch).mean(1)
    return ds, freq, time


def boxcar_window(profile: np.ndarray, frac: float = 0.95):
    """Narrowest (start, end) bins holding ``frac`` of the total flux, or (0, n-1)."""
    prof = np.nan_to_num(np.squeeze(profile))
    n = len(prof)
    cs = np.cumsum(prof)
    start_flux = np.concatenate(([0.0], cs[:-1]))
    ends = np.searchsorted(np.maximum.accumulate(cs), start_flux + frac * np.sum(prof), side="left")
    widths = np.where(ends < n, ends - np.arange(n) + 1, n)
    best = int(np.argmin(widths))
    return (0, n - 1) if widths[best] >= n else (best, int(ends[best]))


def profiles(ds: np.ndarray):
    """Frequency-summed I, Q, U, V, the debiased L, and the per-channel off-pulse noise (nstokes, nfreq)."""
    iquv = np.nansum(ds, axis=1)
    left, _ = boxcar_window(iquv[0])
    off = np.zeros(ds.shape[2], bool)
    off[:max(left, 0)] = True
    if off.sum() > 1:
        noise_spec = np.nanstd(ds[:, :, off], axis=2, ddof=1)
    else:
        noise_spec = np.full(ds.shape[:2], np.nan)
    noise = np.sqrt(np.nansum(noise_spec ** 2, axis=1))
    Q, U = iquv[1], iquv[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        Lm = np.hypot(Q, U)
        sL = np.sqrt(Q ** 2 * noise[1] ** 2 + U ** 2 * noise[2] ** 2) / np.maximum(Lm, 1e-12)
        det = Lm / np.maximum(sL, 1e-12) >= 1.57
    L = np.zeros_like(Lm)
    L[det] = np.sqrt(np.maximum(Lm[det] ** 2 - sL[det] ** 2, 0.0))
    return iquv, L, noise_spec


def asinh_norm(img: np.ndarray, noise_spec: Optional[np.ndarray] = None, upper_pct: float = 99.8,
               vmin: float = 0.0, scale: str = "asinh"):
    """Colour normalisation as FIRES: vmax at ``upper_pct``; for asinh, vmin raised to 0.7 x the median
    per-channel I noise and a linear width of 1% of the range."""
    fin = img[np.isfinite(img)]
    vmax = float(np.nanpercentile(fin, upper_pct)) if fin.size else 1.0
    if scale == "linear":
        return mpl_colors.Normalize(vmin=vmin, vmax=max(vmax, vmin + 1e-12))
    if noise_spec is not None:
        s = noise_spec[0][np.isfinite(noise_spec[0])]
        if s.size:
            vmin = max(vmin, 0.7 * float(np.nanmedian(s)))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return mpl_colors.AsinhNorm(vmin=vmin, vmax=vmax, linear_width=max((vmax - vmin) / 100.0, (vmax - vmin) * 1e-6))


def _scr_index(raw: int, t_scrunch: int, n: int) -> int:
    return min(max(int(round(raw / t_scrunch)), 0), n - 1)


def _style(pub_col: Optional[float]):
    set_pub_col(pub_col)
    set_pub_style()
    plt.rcParams.update({"font.size": 14, "legend.fontsize": 9})
    w = pub_width()
    return w, w * ASPECT


# ---------------------------------------------------------------------------------------------- plots
def plot_lv(ds, freq, time, output, components=(), label_dx=None, t_scrunch=1, upper_pct=99.8, vmin=0.0,
            scale="asinh", pub_col=2, cmap="magma"):
    """I/L/V profile above the Stokes I dynamic spectrum. ``ds`` is the scrunched (4, nfreq, ntime) cube,
    frequency ascending; ``components`` are raw (lo, hi) time-bin windows."""
    iquv, L, noise_spec = profiles(ds)
    I, V = iquv[0] / 1e3, iquv[3] / 1e3
    L = L / 1e3
    figsize = _style(pub_col)
    fig, axs = plt.subplots(2, 1, sharex=True, height_ratios=[0.6, 1], figsize=figsize, gridspec_kw={"hspace": 0.0})
    fig.set_layout_engine("none")
    fig.subplots_adjust(hspace=0.0, right=0.98, top=0.98, bottom=0.08)
    ax = axs[0]
    ax.hlines(0, time[0], time[-1], color="Gray", lw=0.5)
    ax.plot(time, I, color="Black", lw=0.8, label="I")
    ax.plot(time, L, color="Red", lw=0.5, alpha=0.8, label="L")
    ax.plot(time, V, color="Blue", lw=0.5, alpha=0.8, label="V")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune="both"))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7, prune="both"))
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(True, which="major", axis="both", alpha=0.25, linewidth=0.5)
    ax.set_xlim(time[0], time[-1])
    ax.set_ylabel(r"$S$ [arb.]")
    ax.set_yticklabels([])
    dx = list(label_dx) if label_dx is not None else [0.0] * len(components)
    for k, (lo, hi) in enumerate(components):
        a, b = _scr_index(lo, t_scrunch, time.size), _scr_index(hi, t_scrunch, time.size)
        if a < b:
            ax.axvspan(time[a], time[b], color=COMPONENT_COLOURS[k % 5], alpha=0.15, zorder=0)
    label_y = 0.82 * np.nanmax(I) if np.any(np.isfinite(I)) else 0
    for k, (lo, _) in enumerate(components):
        ax.text(time[min(int(round(lo / t_scrunch)), time.size - 1)] + (dx[k] if k < len(dx) else 0.0), label_y,
                rf"$C_{k + 1}$", fontsize=10, fontweight="bold", color="black", ha="left", va="bottom", zorder=10)
    ax = axs[1]
    ax.imshow(ds[0], aspect="auto", interpolation="none", origin="lower", cmap=cmap,
              norm=asinh_norm(ds[0], noise_spec, upper_pct, vmin, scale),
              extent=[time[0], time[-1], freq[0], freq[-1]])
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Freq. [MHz]")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    ax.tick_params(axis="both", which="major", colors="white", labelcolor="black")
    ax.tick_params(axis="both", which="minor", colors="white")
    savefig(output, dpi=600, bbox_inches="tight", fig=fig)
    plt.close(fig)
    print(f"Saved {output}")


def plot_qu(ds, freq, time, output, components=(), t_scrunch=1, snr_min=3.0, normalise=True, pub_col=2):
    """Q/L above U/L (or Q above U) dynamic spectra with dashed lines at the component-window edges."""
    figsize = _style(pub_col)
    fig, axs = plt.subplots(2, 1, sharex=True, height_ratios=[1, 1], figsize=figsize, gridspec_kw={"hspace": 0.0})
    fig.set_layout_engine("none")
    fig.subplots_adjust(hspace=0.0, right=0.92, top=0.98, bottom=0.08)
    cmap = plt.get_cmap("seismic").copy()
    cmap.set_bad(color="0.85")
    Qd, Ud = np.asarray(ds[1], float), np.asarray(ds[2], float)
    if normalise:
        L = np.hypot(Qd, Ud)

        def _mad(x):
            return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x, axis=1, keepdims=True)), axis=1)

        sig = np.sqrt(0.5 * (_mad(Qd) ** 2 + _mad(Ud) ** 2))
        bad = ~(L > snr_min * sig[:, None])
        with np.errstate(invalid="ignore", divide="ignore"):
            planes = (np.where(bad, np.nan, Qd / L), np.where(bad, np.nan, Ud / L))
        vmin, vmax, labels = -1.0, 1.0, (r"$Q/L$", r"$U/L$")
    else:
        planes = (Qd, Ud)
        v = np.concatenate((Qd.ravel(), Ud.ravel()))
        v = v[np.isfinite(v)]
        vmax = float(np.nanmax(np.abs(v))) if v.size else 1.0
        vmin, labels = -vmax, ("Q", "U")
    for i, (ax, img, lab) in enumerate(zip(axs, planes, labels)):
        im = ax.imshow(img, aspect="auto", interpolation="none", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=[time[0], time[-1], freq[0], freq[-1]])
        ax.set_xlim(time[0], time[-1])
        ax.set_ylabel("Freq. [MHz]")
        ax.text(0.95, 0.92, lab, transform=ax.transAxes, ha="right", va="top", fontsize=14, fontweight="bold", color="k")
        ax.tick_params(axis="both", direction="in")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
        ax.tick_params(axis="x", labelbottom=i == 1)
    for k, (lo, hi) in enumerate(components):
        for raw in (lo, hi):
            j = _scr_index(raw, t_scrunch, time.size)
            for ax in axs:
                ax.axvline(time[j], color=COMPONENT_COLOURS[k % 5], linestyle="--", linewidth=0.8, alpha=0.9, zorder=5)
    axs[1].set_xlabel("Time [ms]")
    b, t = axs[1].get_position(), axs[0].get_position()
    cax = fig.add_axes([b.x1 + 0.015, b.y0, 0.018, t.y1 - b.y0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Normalised Stokes parameter" if normalise else r"Polarised Intensity [arb.]")
    savefig(output, dpi=600, bbox_inches="tight", fig=fig)
    plt.close(fig)
    print(f"Saved {output}")


# ------------------------------------------------------------------------------------------------ CLI
def load_cube(args):
    """(4, nfreq, ntime) cube with frequency ascending, plus freq [MHz] and time [ms]."""
    if args.stokes_cube:
        cube, freq, time, _ = load_dspec_with_axes(args.stokes_cube, args.freq, args.time)
        cube = np.asarray(cube, float)
    else:
        if not all([args.stokes_i, args.stokes_q, args.stokes_u, args.stokes_v, args.freq, args.time]):
            raise SystemExit("give -c/--stokes-cube, or -i -q -u -v with --freq and --time")
        cube = np.stack([np.load(p).astype(float) for p in (args.stokes_i, args.stokes_q, args.stokes_u, args.stokes_v)])
        freq, time = np.load(args.freq), np.load(args.time)
    if cube.ndim == 3 and cube.shape[0] != 4:
        cube = np.stack(extract_stokes_components(cube)[:4])
    freq = np.asarray(freq, float)
    if freq[0] > freq[-1]:
        freq, cube = freq[::-1], cube[:, ::-1]
    if args.flag:
        flag = np.load(args.flag).astype(bool)
        if args.freq and np.load(args.freq)[0] > np.load(args.freq)[-1]:
            flag = flag[::-1]
        cube[:, flag] = np.nan
    return cube, freq, np.asarray(time, float)


def build_parser():
    ap = argparse.ArgumentParser(prog="frbop ds-plot", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add_stokes_inputs(ap)
    add_axes(ap)
    ap.add_argument("--flag", default=None, help="Boolean flagged-channel mask .npy (same channel order as --freq); "
                                                 "flagged channels are NaN (default: none)")
    ap.add_argument("--mode", choices=("lv", "qu"), nargs="+", default=["lv"], help="Figure(s) to make (default: lv)")
    ap.add_argument("-ts", "--t-scrunch", type=int, default=1, help="Time scrunch factor (default 1)")
    ap.add_argument("-fs", "--f-scrunch", type=int, default=1, help="Frequency scrunch factor (default 1)")
    ap.add_argument("--qu-t-scrunch", type=int, default=None, help="Time scrunch for qu (default: -ts)")
    ap.add_argument("--qu-f-scrunch", type=int, default=None, help="Frequency scrunch for qu (default: -fs)")
    ap.add_argument("--component", type=int, nargs=2, action="append", default=[], metavar=("LO", "HI"),
                    help="Component window in raw time-bin indices; repeat for C1, C2, ...")
    ap.add_argument("--label-dx", type=float, nargs="+", default=None,
                    help="lv: x offsets [ms] of the C_k labels from the window starts (default 0)")
    ap.add_argument("--dspec-scale", choices=("asinh", "linear"), default="asinh", help="lv colour scale (default asinh)")
    ap.add_argument("--upper-percentile", type=float, default=99.8, help="lv colour-scale maximum percentile (default 99.8)")
    ap.add_argument("--vmin", type=float, default=0.0, help="lv colour-scale minimum (default 0)")
    ap.add_argument("--qu-snr-min", type=float, default=3.0, help="qu: grey out pixels with L below this x noise (default 3)")
    ap.add_argument("--qu-raw", action="store_true", help="qu: plot Q and U instead of Q/L and U/L")
    add_output(ap, default="dspec", ext="pdf", pub_col=2, no_plot=False,
               help="Output stem; figures are <stem>_LV.<ext> and <stem>_QU.<ext> (default: dspec)")
    return ap


def main(argv: Optional[Sequence[str]] = None):
    args = build_parser().parse_args(argv)
    cube, freq, time = load_cube(args)
    if "lv" in args.mode:
        ds, f, t = scrunch(cube, freq, time, args.t_scrunch, args.f_scrunch)
        plot_lv(ds, f, t, f"{args.output}_LV.{args.ext}", args.component, args.label_dx, args.t_scrunch,
                args.upper_percentile, args.vmin, args.dspec_scale, args.pub_col)
    if "qu" in args.mode:
        ts = args.qu_t_scrunch or args.t_scrunch
        ds, f, t = scrunch(cube, freq, time, ts, args.qu_f_scrunch or args.f_scrunch)
        plot_qu(ds, f, t, f"{args.output}_QU.{args.ext}", args.component, ts, args.qu_snr_min,
                not args.qu_raw, args.pub_col)


if __name__ == "__main__":
    main()
