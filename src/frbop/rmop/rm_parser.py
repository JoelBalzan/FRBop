"""Argument parser for ``frbop rm``."""

import argparse

from frbop.utils.cli_args import (add_axes, add_jackknife, add_offpulse_fraction, add_output,
                                  add_peak_selection, add_rm_grid, add_stokes_inputs, add_tscrunch)

from .rm_tau.host_frame import DEFAULT_RM_HOST_SIGMA_MIN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RM fitting for Stokes IQUV data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Fit single spectrum from text files\n"
            "  frbop rm -i stokes_i.txt -q stokes_q.txt -u stokes_u.txt --freq freq.txt\n\n"
            "  # Fit from .npy files with time averaging\n"
            "  frbop rm -i stokes_i.npy -q stokes_q.npy -u stokes_u.npy --time-avg\n\n"
            "  # Time-avg plus auto-generated RM-tau correlation plot (sigma_RM passed automatically, RM supplied via --rm)\n"
            "  frbop rm -i stokes_i.npy -q stokes_q.npy -u stokes_u.npy --time-avg --rm 81542 --tau 0.5 --tau-err 0.05 --tau-freq 1300\n\n"
            "  # RM-tau plot with tau rescaled from 919.5 MHz to 1300 MHz using the scattering index\n"
            "  frbop rm -i stokes_i.npy -q stokes_q.npy -u stokes_u.npy --time-avg --rm 81542 --tau 0.5 --tau-freq 919.5 --scattering-index -4.19 --scattering-index-err 0.16\n\n"
            "  # Fit with custom RM range\n"
            "  frbop rm -i stokes_i.txt -q stokes_q.txt -u stokes_u.txt --rm-range -500 500\n\n"
            "  # Process 2D data as time series\n"
            "  frbop rm -i stokes_i.npy -q stokes_q.npy -u stokes_u.npy --time-series\n\n"
            "  # Manually click to select on-pulse window\n"
            "  frbop rm -i stokes_i.npy -q stokes_q.npy -u stokes_u.npy --time-series \\ \n"
            "      --onpulse-only --manual-peaks\n\n"
            "  # Provide peak start/end indices directly\n"
            "  frbop rm -i stokes_i.npy -q stokes_q.npy -u stokes_u.npy --time-series \\ \n"
            "      --onpulse-only --peak-indices 100 120 200 220\n"
        ),
    )

    # Input data
    inp = add_stokes_inputs(parser)
    add_axes(inp, freq_help="Frequency file [MHz] (.npy or .txt; not needed for a *_stokes.npz archive)",
             time_help="Time file [ms] (.npy or .txt; not needed for a *_stokes.npz archive)")

    # Data layout and processing
    parser.add_argument("--time-series", action="store_true", help="Process as time series data")
    parser.add_argument("--time-avg", action="store_true", help="Average over time axis for 2D data")
    add_tscrunch(parser, help="Time scrunch factor applied before peak finding and RM fitting (average every N time bins)")

    # RM fitting
    parser.add_argument(
        "--method",
        choices=["simple", "rm_synthesis", "qu_fitting", "rmnest"],
        default="rm_synthesis",
        help="RM fitting method (default: rm_synthesis)",
    )
    add_rm_grid(parser)

    # On-pulse selection
    parser.add_argument(
        "--onpulse-only",
        action="store_true",
        help="Fit RM only within on-pulse window",
    )
    parser.add_argument(
        "--onpulse-fraction",
        type=float,
        default=0.95,
        help="Fraction of flux to include in on-pulse window (default: 0.95)",
    )
    add_peak_selection(parser)

    # Output and plotting
    add_output(parser, default="rm_fitting_results", help="Output file prefix (default: rm_fitting_results)", pub_col=2)
    parser.add_argument(
        "--hide-rm-frac-panel",
        action="store_true",
        help="Hide the third (L/I and V/I) panel in plot_rm_results",
    )
    parser.add_argument(
        "--full-time",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the full time range in the time series plot (default: True). Use --no-full-time to zoom to the fitted region.",
    )

    # Poincare plots
    parser.add_argument(
        "--derotate-plot",
        action="store_true",
        default=False,
        help="Generate derotated (RM-corrected) time series plot",
    )
    parser.add_argument(
        "--legends",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show legends on plots (default: True)",
    )
    parser.add_argument(
        "--poincare",
        action="store_true",
        help="Generate Poincare sphere plot (time-dependent only; requires --time-series)",
    )
    parser.add_argument(
        "--poincare-interactive", "--poincare-int",
        action="store_true",
        help="Display Poincare plot interactively before saving",
    )
    parser.add_argument(
        "--poincare-surface",
        action="store_true",
        help="Force all Poincare points onto unit sphere surface",
    )
    parser.add_argument(
        "--poincare-subbands", "--poincare-sub",
        type=int,
        default=1,
        help="Split the full band into this many subbands and plot one Poincare sphere per band",
    )
    parser.add_argument(
        "--poincare-projections", "--poincare-proj",
        nargs="?",
        const="all",
        default=None,
        choices=["all", "gnom", "stere", "aeqd", "ortho", "equirect", "robin", "rect"],
        help=(
            "Generate Poincare projections. Use 'all' (default when flag is present) "
            "for a panel, or a single projection type: gnom, stere, aeqd, ortho, equirect, robin, rect. "
            "Requires --poincare."
        ),
    )
    parser.add_argument(
        "--pcrop",
        action="store_true",
        help=(
            "Crop the latitude range of the Robinson projection panel to the "
            "data's lat extent plus 10%% wiggle room."
        ),
    )
    parser.add_argument(
        "--pcrop-lat",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help=(
            "Explicit latitude crop band [deg] for the projection panel "
            "(overrides --pcrop auto-fit); also sets the latitude range of the --poincare-tilt plot. "
        ),
    )
    parser.add_argument(
        "--pcrop-lon",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help=(
            "Explicit longitude crop band [deg] for the projection panel "
            "(overrides --pcrop auto-fit). "
        ),
    )
    parser.add_argument(
        "--poincare-proj-center",
        type=float,
        nargs=3,
        metavar=("CX", "CY", "CZ"),
        default=None,
        help=(
            "Projection center as a Stokes (Q,U,V) unit vector. "
            "Defaults to the mean polarisation vector of the data."
        ),
    )
    parser.add_argument(
        "--poincare-circle-fit", "--circle-fit",
        nargs="?",
        const="auto",
        default=None,
        choices=["auto", "great", "small"],
        help="Fit circles to Poincare segments: auto (default), great, or small.",
    )
    parser.add_argument(
        "--poincare-circle-segments", "--circle-segments",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Point-index segment pairs for circle fitting: s1 e1 s2 e2 ... "
            "(indices refer to plotted Poincare points after masking/binning)."
        ),
    )
    parser.add_argument(
        "--poincare-tilt",
        nargs="?",
        type=int,
        const=50,
        default=None,
        metavar="NBINS",
        help=(
            "Time-average mode: Poincare small-circle tilt test (rotation axis at the V pole vs a tilted "
            "axis, e.g. GFR). Bins the good channels into NBINS (default 50; --exclude-edge-bins dropped at "
            "each end) after derotating each channel, rotates each bin back at its mean lambda^2, and fits "
            "latitude(longitude). Writes <output>_poincare_tilt.<ext> and a JSON summary."
        ),
    )
    parser.add_argument(
        "--poincare-tilt-rm",
        type=float,
        default=None,
        help="RM [rad/m^2] used for the channel derotation in --poincare-tilt (default: the RM fitted in this run).",
    )
    parser.add_argument(
        "--poincare-tilt-rm-applied",
        type=float,
        default=0.0,
        help=("RM [rad/m^2] already removed from the input cube, added back when rotating the bins "
              "(e.g. -428.2 for a cube derotated at that RM; default 0)."),
    )
    parser.add_argument(
        "--poincare-freq-bands", "--poincare-freq",
        type=int,
        default=None,
        help=(
            "Split the frequency band into N subbands for Poincare frequency plots. "
            "Use with --poincare and --time-avg."
        ),
    )
    parser.add_argument(
        "--poincare-freq-bands-snr", "--poincare-freq-snr",
        type=int, default=None,
        help="Split Poincare frequency subbands by equal SNR weight into N bands.",
    )
    parser.add_argument(
        "--poincare-freq-bands-min-channels", "--poincare-min-chan",
        type=int,
        default=4,
        help="Minimum channels per Poincare frequency subband (default: 4)",
    )
    parser.add_argument(
        "--poincare-freq-bands-manual", "--poincare-freq-manual",
        action="store_true",
        help="Manually select Poincare frequency subbands (interactive).",
    )
    # Peak separation
    parser.add_argument(
        "--separate-peaks",
        action="store_true",
        help="Create separate side-by-side plots for each detected peak region",
    )
    parser.add_argument(
        "--min-gap-bins",
        type=int,
        default=3,
        help="Minimum number of low-signal bins to separate peaks (default: 3)",
    )
    parser.add_argument(
        "--min-peak-bins",
        type=int,
        default=10,
        help="Minimum number of consecutive significant bins required for a valid peak (default: 10)",
    )
    parser.add_argument(
        "--max-merge-gap",
        type=int,
        default=0,
        help=(
            "Maximum gap size to merge nearby peaks. Peaks separated by fewer bins "
            "will be merged (default: 0, no merging)"
        ),
    )

    # RMNest
    parser.add_argument(
        "--rmnest-gfr",
        action="store_true",
        help="Use RMNest generalised Faraday rotation model",
    )
    parser.add_argument(
        "--rmnest-free-alpha",
        action="store_true",
        help="Allow alpha to vary for RMNest GFR model",
    )
    parser.add_argument(
        "--rmnest-outdir",
        default=None,
        help="Output directory for RMNest results (default: <output>_rmnest)",
    )
    parser.add_argument(
        "--rmnest-label",
        default=None,
        help="Label for RMNest run (default: <output>)",
    )
    parser.add_argument(
        "--rmnest-sampler",
        default="dynesty",
        help="Sampler for RMNest/Bilby (default: dynesty)",
    )

    # Binning and noise
    add_jackknife(parser, help="Time-series mode: delete-one jackknife uncertainties for RM, PA and derotated PA "
                                 "over K interleaved subsets of each time bin (default: 0 = off)")
    parser.add_argument(
        "--time-bins",
        type=int,
        default=None,
        help="Number of time bins to fit in time-series mode (default: no binning)",
    )
    parser.add_argument(
        "--rm-fit-start",
        type=float,
        default=None,
        help="Time-series plot: overlay the weighted straight-line dRM/dt fit to the binned RMs with "
             "t > this time in ms (as frbop rm-evol --fit-start; default: no fit)",
    )
    parser.add_argument(
        "--derot-pa",
        action="store_true",
        default=False,
        help="Time-series plot: show in the PA panel the PA of each RM time bin derotated by that "
             "bin's own RM (referenced to lambda = 0, RM error propagated; as frbop rm-evol). "
             "Only drawn when --time-bins is set (default: off)",
    )
    parser.add_argument(
        "--derot-pa-max-err",
        type=float,
        default=None,
        help="Time-series plot: draw derotated-PA points with uncertainty above this many degrees "
             "faint, without letting them set the y-range (display only; default: no cut)",
    )
    parser.add_argument(
        "--derot-pa-hide-masked",
        action="store_true",
        default=False,
        help="With --derot-pa-max-err: leave the high-error derotated-PA points out instead of drawing them faint",
    )
    parser.add_argument(
        "-pscr", "--pa-scrunch",
        type=int,
        default=1,
        help="PA/EA scrunch factor applied in the lower panel of the time-series plot (average every N PA samples)",
    )
    parser.add_argument(
        "--freq-bins",
        type=int,
        default=None,
        help="Number of frequency bins after --time-avg (default: no binning)",
    )
    parser.add_argument(
        "--exclude-edge-bins", "--edge-bins",
        type=int,
        default=0,
        help=(
            "Exclude N bins from each end of the spectrum for frequency-domain fitting "
            "(default: 0)"
        ),
    )
    parser.add_argument(
        "--freq-band-mhz", "--freq-band",
        type=float, nargs=2, default=None, metavar=("FMIN", "FMAX"),
        help="Crop to frequency band [FMIN, FMAX] in MHz",
    )
    parser.add_argument(
        "--freq-band-indices", "--freq-indices",
        type=int, nargs=2, default=None, metavar=("START", "STOP"),
        help="Crop to frequency band indices [START, STOP)",
    )
    parser.add_argument(
        "--manual-freq-bands", "--manual-freqs",
        action="store_true",
        help="Interactively select frequency band(s) from spectrum",
    )
    add_offpulse_fraction(parser, dest="offpulse", help="Fraction of Stokes I samples used for off-pulse noise estimation (default: 0.10)")

    # RM-tau correlation plot (auto-generated in --time-avg mode)
    parser.add_argument(
        "--rm",
        type=float,
        default=None,
        help="Measured rotation measure RM (rad/m^2) for the auto-generated RM-tau correlation plot "
        "(data is assumed already RM-corrected, so the measured RM is supplied here)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Scattering timescale tau (ms) for the auto-generated RM-tau correlation plot",
    )
    parser.add_argument(
        "--tau-err",
        type=float,
        default=None,
        help="Uncertainty on tau (ms) for the RM-tau correlation plot",
    )
    parser.add_argument(
        "--tau-freq",
        type=float,
        default=None,
        help="Observing frequency (MHz) at which --tau was measured; tau is rescaled from it to --ref-freq "
             "(Feng et al. 2022 convention) for the RM-tau plot. Required with --tau, unless --tau-name "
             "names a known burst that supplies it",
    )
    parser.add_argument(
        "--ref-freq",
        type=float,
        default=1300.0,
        help="Reference frequency (MHz) for tau rescaling (default: 1300)",
    )
    parser.add_argument(
        "--scattering-index",
        type=float,
        default=None,
        help="Scattering index alpha in tau ~ nu**alpha for tau rescaling "
             "(default: -4)",
    )
    parser.add_argument(
        "--scattering-index-err",
        type=float,
        default=None,
        help="Uncertainty on the scattering index (for error propagation)",
    )
    parser.add_argument(
        "--tau-name",
        default="This work",
        help="Legend label for this burst in the RM-tau correlation plot (default: 'This work')",
    )
    parser.add_argument(
        "--no-rm-tau",
        action="store_true",
        help="Disable the auto-generated RM-tau correlation plot in --time-avg mode",
    )

    parser.add_argument(
        "--ra",
        type=float,
        default=None,
        help="RA in degrees (ICRS), for the host-frame RM-tau correlation plot "
             "(Galactic RM subtraction via SPICE-RACS DR2)",
    )
    parser.add_argument(
        "--dec",
        type=float,
        default=None,
        help="Dec in degrees (ICRS), for the host-frame RM-tau correlation plot",
    )
    parser.add_argument(
        "--z",
        type=float,
        default=None,
        help="Redshift, for the host-frame RM-tau correlation plot",
    )
    parser.add_argument(
        "--rm-err",
        type=float,
        default=None,
        help="Uncertainty on --rm (rad/m^2)",
    )
    parser.add_argument(
        "--rm-host-sigma-min",
        type=float,
        default=DEFAULT_RM_HOST_SIGMA_MIN,
        help="Minimum significance |RM_host| / (Galactic RM error scaled to the "
             "host frame) for a reference source to appear in the "
             "reliable-foreground host-frame plot "
             f"(default: {DEFAULT_RM_HOST_SIGMA_MIN:g}). The error is the "
             "formal SPICE-RACS pixel error, except where the local neighbour "
             "scatter exceeds the warning threshold, in which case the "
             "scatter is used. A high scatter never rejects a source on its "
             "own; a very large RM passes either way. Your own burst is "
             "never dropped.",
    )

    # Physics helpers
    parser.add_argument(
        "--turbulent-radius-pc",
        type=float,
        default=21.0,
        help="Radius R of turbulent environment in pc for delta(n_e, B_parallel)",
    )
    parser.add_argument(
        "--screen-scale-cm",
        type=float,
        default=1e15,
        help="Plasma-screen scale l_screen in cm for delta(n_e, B_parallel)",
    )

    return parser
