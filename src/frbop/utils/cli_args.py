"""Shared argparse options for the frbop subcommands.

Each helper adds one family of options with the same spelling, short form and meaning in every
subcommand that uses it. Spellings a subcommand used before the options were unified are kept
as aliases, so existing command lines keep working.
"""

import argparse
import os
from typing import Optional, Sequence, Tuple


def figure_ext(value: str) -> str:
    """argparse type for --ext: lower case, no leading dot."""
    ext = str(value).strip().lower().lstrip(".")
    if not ext:
        raise argparse.ArgumentTypeError("--ext must not be empty")
    return ext


def with_ext(path: str, ext: Optional[str]) -> str:
    """Append ``.ext`` to ``path`` unless it already has an extension."""
    if not path or not ext or os.path.splitext(path)[1]:
        return path
    return f"{path}.{ext}"


def add_stokes_inputs(parser: argparse.ArgumentParser, *, components: str = "IQUV",
                      cube_aliases: Sequence[str] = (), cube_help: Optional[str] = None):
    """-c/--stokes-cube plus one -i/--stokes-i style option per Stokes component."""
    group = parser.add_argument_group("input")
    group.add_argument(
        "-c", "--stokes-cube", *cube_aliases, default=None,
        help=cube_help or ("Stokes cube with I, Q, U(, V) on axis 0 (.npy), or a *_stokes.npz archive, "
                           "which also supplies the frequency and time axes"))
    for comp in components:
        low = comp.lower()
        group.add_argument(f"-{low}", f"--stokes-{low}", default=None,
                           help=f"Stokes {comp} file (freq x time, .npy or .txt)")
    return group


def add_axes(parser: argparse.ArgumentParser, *, freq_default: Optional[str] = None,
             time_default: Optional[str] = None, freq_help: Optional[str] = None,
             time_help: Optional[str] = None, freq: bool = True, time: bool = True) -> None:
    """-f/--freq and -t/--time axis files."""
    if freq:
        parser.add_argument("-f", "--freq", default=freq_default,
                            help=freq_help or "Frequency axis file [MHz] (not needed for a *_stokes.npz archive)")
    if time:
        parser.add_argument("-t", "--time", default=time_default,
                            help=time_help or "Time axis file [ms] (not needed for a *_stokes.npz archive)")


def add_flag_mask(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--flag", default=None,
                        help="Boolean flagged-channel mask .npy (same channel order as --freq)")


def add_tscrunch(parser: argparse.ArgumentParser, *, default=1, nargs=None, help: Optional[str] = None) -> None:
    """-tscr/--tscrunch (alias -ts): average every N time bins."""
    kwargs = dict(type=int, default=default,
                  help=help or f"Time scrunch factor: average every N time bins (default: {default})")
    if nargs is not None:
        kwargs["nargs"] = nargs
    parser.add_argument("-tscr", "--tscrunch", "-ts", **kwargs)


def add_peak_selection(parser: argparse.ArgumentParser, *, indices_help: Optional[str] = None) -> None:
    """--manual-peaks and --peak-indices."""
    parser.add_argument("--manual-peaks", action="store_true",
                        help="Select on-pulse regions by clicking start/end bounds on the pulse profile")
    parser.add_argument("--peak-indices", nargs="*", type=int, default=None,
                        help=indices_help or "On-pulse regions as index pairs: start1 end1 start2 end2 ...")


def add_offpulse_fraction(parser: argparse.ArgumentParser, *, default: float = 0.1, dest: str = "offpulse_fraction",
                          help: Optional[str] = None) -> None:
    """--offpulse-fraction (alias --offpulse): fraction of the time series used for the off-pulse noise."""
    parser.add_argument("--offpulse-fraction", "--offpulse", type=float, default=default, dest=dest,
                        help=help or f"Fraction of the start of the time series used as off-pulse (default: {default})")


def add_burst_gating(parser: argparse.ArgumentParser, *, smooth: int, threshold: float,
                     threshold_help: Optional[str] = None, pad: int = 50, fallback: int = 200) -> None:
    """--smooth, --threshold-sigma, --pad and --fallback-window for automatic burst gating."""
    parser.add_argument("--smooth", type=int, default=smooth,
                        help=f"Smoothing window for the time series [bins] (default: {smooth})")
    parser.add_argument("--threshold-sigma", "--threshold", type=float, default=threshold,
                        help=threshold_help or f"Gating threshold in robust sigma (default: {threshold})")
    parser.add_argument("--pad", type=int, default=pad,
                        help=f"Padding added to the detected burst window [bins] (default: {pad})")
    parser.add_argument("--fallback-window", "--fallback", type=int, default=fallback,
                        help=f"Half-width of the window used when detection fails [bins] (default: {fallback})")


def add_band_split(parser: argparse.ArgumentParser, *, purpose: str = "") -> None:
    """--freq-bands N (equal width) and --freq-bands-snr N (equal S/N)."""
    suffix = f" {purpose}" if purpose else ""
    parser.add_argument("--freq-bands", type=int, default=None,
                        help=f"Split the band into N equal-width contiguous subbands{suffix}")
    parser.add_argument("--freq-bands-snr", "--freq-snr", type=int, default=None,
                        help=f"Split the band into N contiguous subbands of equal total S/N{suffix}")


def add_rm_grid(parser: argparse.ArgumentParser, *, default_range: Tuple[float, float] = (-1000.0, 1000.0),
                default_n: int = 2000) -> None:
    """--rm-range MIN MAX and --n-rm."""
    parser.add_argument("--rm-range", nargs=2, type=float, default=list(default_range), metavar=("MIN", "MAX"),
                        help=f"RM search range [rad/m^2] (default: {default_range[0]:g} {default_range[1]:g})")
    parser.add_argument("--n-rm", type=int, default=default_n,
                        help=f"Number of RM trials (default: {default_n})")


def add_jackknife(parser: argparse.ArgumentParser, *, help: Optional[str] = None) -> None:
    """--jackknife K (alias --jackknife-k)."""
    parser.add_argument("--jackknife", "--jackknife-k", type=int, default=0, metavar="K", dest="jackknife",
                        help=help or "Delete-one jackknife errors from K interleaved subsets per time bin "
                                     "(default: 0 = theoretical errors)")


def add_pa_mask(parser: argparse.ArgumentParser, *, li_default: float = 2.0) -> None:
    """PA significance-mask options shared by the DM and RVM tools."""
    parser.add_argument("--pa-min-run", type=int, default=3,
                        help="Minimum consecutive PA samples kept after masking (default: 3)")
    parser.add_argument("--pa-fit-post-peak-only", "--pa-post-peak", action="store_true",
                        help="Restrict PA masking and fitting to samples at or after the Stokes-I peak")
    parser.add_argument("--li-sigma-cut", "--li-sig", type=float, default=li_default, dest="li_sigma_cut",
                        help=f"Stokes-I significance cut [sigma] for PA and L/I masking (default: {li_default})")


def add_output(parser: argparse.ArgumentParser, *, default: Optional[str], help: Optional[str] = None,
               flags: Sequence[str] = ("-o", "--output"), dest: Optional[str] = None,
               ext: Optional[str] = "png", pub_col: Optional[float] = 2, no_plot: bool = True) -> None:
    """-o/--output stem, --ext, --pub-col and --no-plot (``ext=None`` / ``pub_col=None`` leave those out)."""
    group = parser.add_argument_group("output")
    kwargs = dict(default=default, help=help or f"Output file stem (default: {default})")
    if dest:
        kwargs["dest"] = dest
    group.add_argument(*flags, **kwargs)
    if ext is not None:
        group.add_argument("--ext", type=figure_ext, default=ext,
                           help=f"Figure file extension, e.g. png, pdf, svg (default: {ext})")
    if pub_col is not None:
        group.add_argument("--pub-col", type=float, default=pub_col,
                           help=f"Publication figure column count: the figure is 1/N of the page width (default: {pub_col:g})")
    if no_plot:
        group.add_argument("--no-plot", action="store_true", help="Skip all figures")
