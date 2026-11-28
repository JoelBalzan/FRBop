# snop_cli.py - Generalised version
import argparse
import logging
import os
import re
import subprocess
import sys
import types
from datetime import datetime

import numpy as np

from frbop.utils.plotting import set_pub_col
from frbop.utils.stokes_npz import write_stokes_npz


def _patch_scipy_bilby_compat(logger=None):
    """Patch known bilby/scipy symbol mismatches for older bilby releases."""
    try:
        import scipy.special._ufuncs as _ufuncs
    except Exception:
        return

    alias_map = {
        "btdtr": "bdtr",
        "btdtri": "bdtri",
        "btdtria": "bdtria",
    }
    for missing_name, fallback_name in alias_map.items():
        if hasattr(_ufuncs, missing_name):
            continue
        if hasattr(_ufuncs, fallback_name):
            setattr(_ufuncs, missing_name, getattr(_ufuncs, fallback_name))
            if logger:
                logger.warning(
                    "Applied scipy compatibility shim: scipy.special._ufuncs.%s -> %s",
                    missing_name,
                    fallback_name,
                )


def _patch_scipy_missing_symbol(missing_name: str, logger=None) -> bool:
    """Patch a single missing scipy.special._ufuncs symbol if a safe alias exists."""
    try:
        import scipy.special._ufuncs as _ufuncs
    except Exception:
        return False

    if hasattr(_ufuncs, missing_name):
        return True

    candidates = []
    if missing_name.startswith("btd"):
        # bilby expects older beta-CDF names that map to binomial-CDF symbols
        candidates.append("bd" + missing_name[3:])
    if missing_name.startswith("std"):
        candidates.append("sd" + missing_name[3:])

    for cand in candidates:
        if hasattr(_ufuncs, cand):
            setattr(_ufuncs, missing_name, getattr(_ufuncs, cand))
            if logger:
                logger.warning(
                    "Applied scipy compatibility shim: scipy.special._ufuncs.%s -> %s",
                    missing_name,
                    cand,
                )
            return True
    return False


def _import_frb_class(logger=None):
    """Import ILEX FRB, with a headless fallback for Tk backend failures."""
    _patch_scipy_bilby_compat(logger=logger)

    for _ in range(4):
        try:
            from ilex.frb import FRB
            return FRB
        except ImportError as exc:
            msg = str(exc)

            match = re.search(
                r"cannot import name '([^']+)' from 'scipy\.special\._ufuncs'",
                msg,
            )
            if match:
                missing = match.group(1)
                patched = _patch_scipy_missing_symbol(missing, logger=logger)
                if patched:
                    sys.modules.pop("ilex.frb", None)
                    sys.modules.pop("ilex.pyfit", None)
                    sys.modules.pop("bilby", None)
                    continue

            if "Tcl_SetVar" in msg or "backend_tkagg" in msg:
                # RM-Tools imports NavigationToolbar2Tk even for non-interactive runs.
                # Provide a minimal stub so headless execution can proceed.
                os.environ.setdefault("rmsy_mpl_backend", "Agg")
                tkagg_stub = types.ModuleType("matplotlib.backends.backend_tkagg")

                class _DummyToolbar:
                    def __init__(self, *args, **kwargs):
                        pass

                tkagg_stub.NavigationToolbar2Tk = _DummyToolbar
                sys.modules["matplotlib.backends.backend_tkagg"] = tkagg_stub

                # Clear partially imported modules from the failed first attempt.
                sys.modules.pop("ilex.frb", None)
                sys.modules.pop("ilex.fitting", None)
                sys.modules.pop("RMutils.util_plotTk", None)

                if logger:
                    logger.warning(
                        "Tk backend unavailable; using headless fallback for RM-Tools plotting imports."
                    )
                continue

            raise

    raise ImportError("Unable to import ilex.frb.FRB after applying compatibility fallbacks")


def auto_set_pa0_main(frb, Ldebias_threshold: float = 2.0, logger=None, **kwargs):
    """
    Local helper to compute the circular mean PA from FRB time-series and
    update `frb.par.pa0` so the mean PA becomes zero.

    This mirrors the previous helper that lived inside the installed `ilex` package
    but keeps the change local to this repository.
    """
    # Update instance params / crops
    try:
        frb._load_new_params(**kwargs)
    except Exception:
        pass

    if frb.this_metapar.terr_crop is None:
        msg = "Need terr_crop to estimate off-pulse rms for PA masking"
        if logger:
            logger.error(msg)
        else:
            print(msg)
        return None

    frb.get_data(["tI", "tQ", "tU"], **kwargs)
    if not frb._isdata():
        msg = "Unable to retrieve time-series data to compute PA"
        if logger:
            logger.error(msg)
        else:
            print(msg)
        return None

    Q = frb._t["Q"]
    U = frb._t["U"]
    Ierr = frb._t.get("Ierr", None)

    # compute PA and linear pol amplitude
    PA = 0.5 * np.arctan2(U, Q)
    L = np.sqrt(Q**2 + U**2)

    # mask low S/N using Ierr if available
    if Ierr is not None:
        valid = (~np.isnan(PA)) & (L > Ldebias_threshold * Ierr)
    else:
        valid = ~np.isnan(PA)

    if np.count_nonzero(valid) == 0:
        # fallback to any finite PA
        valid = ~np.isnan(PA)
        if np.count_nonzero(valid) == 0:
            msg = "No valid PA samples found to compute mean"
            if logger:
                logger.error(msg)
            else:
                print(msg)
            return None

    mean_two = np.angle(np.mean(np.exp(2j * PA[valid])))
    mean_pa = mean_two / 2.0
    new_pa0 = -mean_pa

    # normalise into [-pi/2, pi/2]
    while new_pa0 <= -np.pi/2:
        new_pa0 += np.pi
    while new_pa0 > np.pi/2:
        new_pa0 -= np.pi

    frb.set(pa0=new_pa0)
    if logger:
        logger.info("Auto-set pa0 to %.3f deg", np.rad2deg(new_pa0))
    else:
        print(f"Auto-set pa0 to {np.rad2deg(new_pa0):.3f} deg")

    return new_pa0


def _setup_logging(outdir, label):
    os.makedirs(outdir, exist_ok=True)
    safe_label = str(label).replace(" ", "_") if label else "snop"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(outdir, f"{safe_label}_{timestamp}.log")

    logger = logging.getLogger("snop")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger, log_path


def _run_command(cmd, logger):
    logger.info("Executing: %s", " ".join(cmd))
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as process:
        for line in process.stdout:
            logger.info("[subprocess] %s", line.rstrip())
        process.wait()
        return process.returncode


def _apply_supplied_dm_shift(args, logger, loaded_dt, cfreq, bw):
    """Apply a user-supplied delta DM shift to out_*.npy using ILEX script."""
    dedisp_script = "/home/joel/Documents/ILEX/scripts/incoherent_dedisperse.py"
    if not os.path.exists(dedisp_script):
        raise FileNotFoundError(f"DM shift script not found: {dedisp_script}")

    stokes_files = ["out_I.npy", "out_Q.npy", "out_U.npy", "out_V.npy"]
    for infile in stokes_files:
        if not os.path.exists(infile):
            raise FileNotFoundError(f"Required dynamic spectrum not found: {infile}")

    logger.info(
        "Applying supplied DM shift delDM=%.6f pc/cm^3 to out_*.npy",
        float(args.dm_shift),
    )

    for infile in stokes_files:
        tmp_out = infile.replace(".npy", "_dedisp_tmp.npy")
        cmd = [
            sys.executable,
            dedisp_script,
            "-i",
            infile,
            "--dt",
            str(float(loaded_dt)),
            "--cfreq",
            str(float(cfreq)),
            "--bw",
            str(float(bw)),
            "--delDM",
            str(float(args.dm_shift)),
            "-o",
            tmp_out,
        ]
        if args.dm_lower:
            cmd.append("--lower")

        returncode = _run_command(cmd, logger)
        if returncode != 0:
            raise RuntimeError(
                f"incoherent_dedisperse.py failed for {infile} with exit code {returncode}"
            )
        os.replace(tmp_out, infile)

    logger.info("DM shift application complete for out_I/Q/U/V.npy")




def load_config(filepath):
    """Load configuration file with sections marked by ****Section****"""
    config = {}
    section = "General"
    config[section] = {}
    keyval_re = re.compile(r'^([a-zA-Z0-9_]+)\s*=\s*(.*)$')
    section_re = re.compile(r'^\*{4}([a-zA-Z0-9_ ]+)\*{4}$')  # Added underscore here
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sec_match = section_re.match(line)
            if sec_match:
                section = sec_match.group(1).strip()
                config[section] = {}
                continue
            kv_match = keyval_re.match(line)
            if kv_match:
                key, val = kv_match.group(1), kv_match.group(2)
                if "#" in val:
                    val = val.split("#", 1)[0].strip()
                # Try to parse lists
                if val.startswith("[") and val.endswith("]"):
                    val = [v.strip() for v in val[1:-1].split(",") if v.strip()]
                    # Try to convert to int/float if possible
                    parsed_val = []
                    for v in val:
                        try:
                            parsed_val.append(int(v) if v.isdigit() else float(v))
                        except ValueError:
                            parsed_val.append(v)
                    val = parsed_val
                # Try to parse booleans
                elif val.lower() == "true":
                    val = True
                elif val.lower() == "false":
                    val = False
                # Try to parse None
                elif val.lower() == "none":
                    val = None
                # Try to parse numbers
                else:
                    try:
                        if "." in val or "e" in val.lower():
                            val = float(val)
                        else:
                            val = int(val)
                    except ValueError:
                        pass
                config[section][key] = val
    return config


def _write_stokes_archive(frb, outdir, label, stk_debias, parameters, logger):
    """Write the shared single-file archive {label}_stokes.npz (same data as the _htr_ds*.npy files)."""
    pdat = frb.get_data(['dsI', 'dsQ', 'dsU', 'dsV', 'freq', 'time'], stk_debias=stk_debias, get=True)
    stokes = np.stack([pdat[k] for k in ('dsI', 'dsQ', 'dsU', 'dsV')], axis=0)
    rm = getattr(frb.par, "RM", None)
    path = write_stokes_npz(
        os.path.join(outdir, f"{label}_stokes.npz"), stokes, pdat['freq'], pdat['time'],
        label=label, source="snop", flux_unit="arb",
        rm_applied=float(rm) if rm is not None else None,
        params=parameters,
    )
    logger.info("Saved Stokes archive %s (stk_debias=%s)", path, stk_debias)
    return path


def main():
    parser = argparse.ArgumentParser(description="Optimise S/N dynamic spectrum from X Y polarisation data")
    parser.add_argument(
        "-x", "--xdata",
        type=str,
        required=True,
        help="Path to x polarisation data file"
    )
    parser.add_argument(
        "-y", "--ydata",
        type=str,
        required=True,
        help="Path to y polarisation data file"
    )
    parser.add_argument(
        "-o", "--outdir",
        type=str,
        default=os.getcwd(),
        help="Output directory (default: current working directory)"
    )
    parser.add_argument(
        "-p", "--parameters",
        type=str,
        default="parameters.txt",
        help="Path to parameters.txt file (default: parameters.txt)"
    )
    parser.add_argument(
        "--fires-config-dir", "--fires-config",
        type=str,
        default=None,
        help="Config directory for FIRES (default: ~/Documents/GitHub/FIRES/paper/<frbname>/)"
    )
    parser.add_argument(
        "--skip-dynspec",
        action="store_true",
        help="Skip make_dynspec.py step (use existing out_*.npy files)"
    )
    parser.add_argument(
        "--skip-rm",
        action="store_true",
        help="Skip RM fitting (use RM=0 and skip second pass)"
    )
    parser.add_argument(
        "--rm-range",
        "--rm-prior",
        nargs=2,
        type=float,
        default=[-1000.0, 1000.0],
        metavar=("MIN", "MAX"),
        help="RM search prior range passed to ILEX fit_RM (default: -1000 1000)"
    )
    parser.add_argument(
        "--rm-stepsize",
        "--rm-step",
        dest="rm_stepsize",
        type=float,
        default=None,
        help="RM trial step size passed via fit_params to ILEX fit_RM"
    )
    parser.add_argument(
        "--nFFT",
        type=int,
        default=336,
        help="nFFT value to pass to make_dynspec.py (default: 336)"
    )
    parser.add_argument(
        "--guard",
        type=int,
        default=200,
        help="Guard ms passed to make_dynspec.py (default: 200 ms)"
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Show interactive plots during processing"
    )
    parser.add_argument(
        "--dm-shift",
        "--delDM",
        dest="dm_shift",
        type=float,
        default=None,
        help="Apply a supplied delta-DM shift (pc/cm^3) using incoherent_dedisperse.py before FRB analysis"
    )
    parser.add_argument(
        "--dm-lower",
        action="store_true",
        help="Pass --lower to incoherent_dedisperse.py (set if first channel is bottom of band)"
    )
    parser.add_argument(
        "--fires",
        action="store_true",
        help="Run FIRES analysis after processing"
    )
    parser.add_argument(
        "--tN",
        type=int,
        default=None,
        help="make_dynspec time averaging factor (overridden by --time-res-ms if provided)"
    )
    parser.add_argument(
        "--analysis-tN",
        "--findfrb-tN",
        dest="analysis_tN",
        type=int,
        default=None,
        help="Override find_frb optimised tN for FRB analysis and RM fitting"
    )
    parser.add_argument(
        "--time-res-ms",
        type=float,
        default=None,
        help="desired dynspec time resolution in ms; converted to nearest valid tN"
    )
    parser.add_argument('--pub-col', type=int, default=1, help='Publication figure column count (1, 2, 3, ...). Default: 1')
    args = parser.parse_args()
    set_pub_col(args.pub_col)

    # Load parameters
    parameters = load_config(args.parameters)
    cfreq = float(parameters['FRB']['centre_freq_frb'])
    bw = float(parameters['General']['bw'])
    label = str(parameters['General']['label']).replace(" ", "_")
    stk_debias = parameters['General'].get('stk_debias', False)
    # base time resolution (ms per voltage sample) -- fixed by the recorder
    # note: for the 336-MHz system this is ≈2.98e-6 ms; it does *not* scale
    # with bw.  Earlier versions multiplied by bw, which gave the wrong
    # behaviour when bw changed.
    raw_dt = 2.98e-6
    postfft_dt = raw_dt * args.nFFT

    if args.time_res_ms is not None and args.time_res_ms <= 0:
        raise ValueError("--time-res-ms must be > 0")
    if args.tN is not None and args.tN < 1:
        raise ValueError("--tN must be >= 1")
    if args.analysis_tN is not None and args.analysis_tN < 1:
        raise ValueError("--analysis-tN must be >= 1")
    if args.guard < 0:
        raise ValueError("--guard must be >= 0")
    if args.time_res_ms is not None and args.tN is not None:
        raise ValueError("Specify only one of --tN or --time-res-ms")
    if args.rm_range[1] <= args.rm_range[0]:
        raise ValueError("--rm-range/--rm-prior requires MAX > MIN")
    if args.rm_stepsize is not None and args.rm_stepsize <= 0:
        raise ValueError("--rm-stepsize/--rm-step must be > 0")

    if args.time_res_ms is not None:
        dynspec_tN = max(1, int(round(args.time_res_ms / postfft_dt)))
        target_dt = postfft_dt * dynspec_tN
    elif args.tN is not None:
        dynspec_tN = int(args.tN)
        target_dt = postfft_dt * dynspec_tN
    else:
        dynspec_tN = 50
        target_dt = postfft_dt * dynspec_tN

    analysis_tN = int(args.analysis_tN) if args.analysis_tN is not None else None
    analysis_tN_source = "override" if analysis_tN is not None else None

    # ILEX out_*.npy are loaded at post-FFT cadence; requested tN is applied in FRB analysis.
    loaded_dt = postfft_dt

    df = None
    # raw_dt tracks the instrument sample interval.
    # loaded_dt is the cadence of out_*.npy when loaded into FRB.
    # target_dt is the requested dynspec cadence after make_dynspec averaging by dynspec_tN.
    
    # Load FRB-specific settings with defaults
    frb_config = parameters.get('FRB_Config', {})
    f0 = frb_config.get('f0', 1000)
    # If pa0 provided in config it's degrees; otherwise we'll auto-set later
    if 'pa0' in frb_config:
        pa0_deg = frb_config['pa0']
        pa0 = np.deg2rad(pa0_deg)
        use_auto_pa0 = False
    else:
        pa0 = None
        use_auto_pa0 = True
    t_crop = frb_config.get('t_crop', None)
    terr_crop = frb_config.get('terr_crop', None)
    f_crop = frb_config.get('f_crop', None)
    ferr_crop = frb_config.get('ferr_crop', None)
    zap_channels = frb_config.get('zap_chan', None)
    
    # find_frb parameters (support both legacy and pass-based config sections)
    find_frb_config = {}
    find_frb_section = None
    for candidate in ('FindFRB_Pass1', 'FindFRB', 'FindFRB_Pass2'):
        if candidate in parameters:
            find_frb_config = parameters.get(candidate, {})
            find_frb_section = candidate
            break

    padding = find_frb_config.get('padding', 0.4)
    dt_from_peak_sigma = find_frb_config.get('dt_from_peak_sigma', 20)
    rms_guard = find_frb_config.get('rms_guard', None)
    rms_width = find_frb_config.get('rms_width', None)
    rms_offset = find_frb_config.get('rms_offset', None)
    
    # Plot settings
    plot_config = parameters.get('Plot', {})
    plot_pa = plot_config.get('plot_pa', True)
    plot_ds_intermediate = plot_config.get('plot_ds_intermediate', False)
    plot_ds_final = plot_config.get('plot_ds_final', False)

    logger, log_path = _setup_logging(args.outdir, label)
    FRB = _import_frb_class(logger=logger)
    logger.info("Logging to %s", log_path)
    logger.info(
        "Using find_frb config section: %s (dt_from_peak_sigma=%s, padding=%s)",
        find_frb_section or "defaults",
        dt_from_peak_sigma,
        padding,
    )
    if args.time_res_ms is not None:
        logger.info(
            "Using --time-res-ms=%.6f ms -> dynspec tN=%s (target dynspec dt=%.6f ms)",
            float(args.time_res_ms),
            dynspec_tN,
            target_dt,
        )
    elif args.tN is not None:
        logger.info("Using user-supplied dynspec tN=%s (target dynspec dt=%.6f ms)", dynspec_tN, target_dt)
    else:
        logger.info("Using default dynspec tN=%s (target dynspec dt=%.6f ms)", dynspec_tN, target_dt)

    if analysis_tN is not None:
        logger.info("Using analysis tN override=%s", analysis_tN)
    else:
        logger.info("No analysis tN override; will use find_frb optimised tN")

    # analysis_tN is chosen by find_frb unless explicitly overridden.

    # Step 1: Generate dynamic spectrum from X/Y polarisation data
    if not args.skip_dynspec:
        script_path = os.path.expanduser("~/Documents/ILEX/scripts/make_dynspec.py")
        cmd = [
            sys.executable,
            script_path,
            "-x",
            args.xdata,
            "-y",
            args.ydata,
            "--bline",
            "--QUV",
            "--do_chanflag",
            "--nFFT",
            str(args.nFFT),
            "--tN",
            str(dynspec_tN),
            "--guard",
            str(args.guard)
        ]
        returncode = _run_command(cmd, logger)
        if returncode != 0:
            logger.error("Dynamic spectrum generation failed with exit code %s", returncode)
            sys.exit(returncode)

    if args.dm_shift is not None:
        try:
            _apply_supplied_dm_shift(args, logger, loaded_dt=loaded_dt, cfreq=cfreq, bw=bw)
        except Exception as e:
            logger.error("Failed to apply supplied DM shift: %s", e)
            sys.exit(1)

    # Load generated data
    I = np.load("out_I.npy")
    Q = np.load("out_Q.npy")
    U = np.load("out_U.npy")
    V = np.load("out_V.npy")

    # Infer channel width from dynamic spectrum shape
    nchan = I.shape[0]
    nsamp_loaded = I.shape[1]
    df = bw / nchan
    # Loaded out_*.npy cadence before FRB-side averaging
    logger.info("=== Data loaded: %s channels × %s time samples ===", nchan, nsamp_loaded)
    logger.info("Loaded dynspec column width (post-FFT): %.6f ms", loaded_dt)
    logger.info("Target dynspec column width from make_dynspec: %.6f ms", target_dt)
    
    # Check if loaded data matches expected nFFT
    if args.skip_dynspec and nchan != args.nFFT:
        logger.warning("Loaded data has %s channels, but --nFFT %s was specified.", nchan, args.nFFT)
        logger.warning("The existing out_*.npy files were generated with a different nFFT value.")
        logger.warning("To use %s channels, remove --skip-dynspec flag to regenerate the files.", args.nFFT)
    elif nchan == args.nFFT:
        logger.info("Data has expected %s channels", args.nFFT)
    
    logger.info("Channel width: df = %.6f MHz", df)
    logger.info("Note: Matplotlib may downsample the display, but the full %s channels are in the data", nchan)
    
    # Calculate total observation time for automatic rms parameter calculation
    nsamp = I.shape[1]
    total_time = nsamp * loaded_dt  # Total time in milliseconds
    
    # Set automatic defaults for rms parameters if not specified
    # These define the off-pulse region used for noise estimation
    if rms_guard is None:
        rms_guard = total_time * 0.025  # 2.5% of total time
        logger.info("Auto-setting rms_guard = %.2f ms (2.5%% of total time)", rms_guard)
    if rms_width is None:
        rms_width = total_time * 0.1  # 10% of total time
        logger.info("Auto-setting rms_width = %.2f ms (10%% of total time)", rms_width)
    if rms_offset is None:
        rms_offset = total_time * 0.15  # 15% of total time
        logger.info("Auto-setting rms_offset = %.2f ms (15%% of total time)", rms_offset)
    
    # Don't set terr_crop yet - let find_frb() set it relative to the burst peak
    # Setting it now causes issues because there's no t_ref yet

    # Step 2: First pass - find FRB and fit RM
    logger.info("=== First pass: Finding FRB and fitting RM ===")
    frb_kwargs = {
        'name': label,
        'cfreq': cfreq,
        'bw': bw,
        'dt': loaded_dt,
        'df': df,
        'f0': f0,
        'zapchan': zap_channels,
    }
    if pa0 is not None:
        frb_kwargs['pa0'] = pa0
    if t_crop is not None:
        frb_kwargs['t_crop'] = t_crop
    # Don't pass terr_crop to FRB init - find_frb will set it
    if f_crop is not None:
        frb_kwargs['f_crop'] = f_crop

    frb = FRB(**frb_kwargs)
    frb.load_data(dsI="out_I.npy", dsQ="out_Q.npy", dsU="out_U.npy", dsV="out_V.npy")
    
    # Find FRB
    find_frb_kwargs = {
        'method': 'fluence',
        'mode': 'min',
        'padding': padding,
        'dt_from_peak_sigma': dt_from_peak_sigma,
    }
    if analysis_tN is not None:
        find_frb_kwargs['tN'] = int(analysis_tN)
    if rms_guard is not None:
        find_frb_kwargs['rms_guard'] = rms_guard
    if rms_width is not None:
        find_frb_kwargs['rms_width'] = rms_width
    if rms_offset is not None:
        find_frb_kwargs['rms_offset'] = rms_offset
    
    if analysis_tN is not None:
        frb.set(tN=int(analysis_tN))
    frb.find_frb(**find_frb_kwargs)
    if analysis_tN is None:
        analysis_tN = int(getattr(frb.metapar, "tN", 1) or 1)
        analysis_tN_source = "find_frb"
    frb.set(tN=int(analysis_tN))
    logger.info(
        "Requested averaging: make_dynspec tN=%s, FRB analysis tN=%s (%s)",
        int(dynspec_tN),
        int(analysis_tN),
        analysis_tN_source or "find_frb",
    )
  
    if plot_ds_intermediate or args.show_plots:
        frb.plot_data("dsI", show_plots=True)
    
    # Fit RM (unless skipped)
    if not args.skip_rm:
        try:
            rm_fit_params = None
            if args.rm_stepsize is not None:
                # Keep both key spellings for compatibility across ILEX versions.
                rm_fit_params = {
                    "nSamples": float(args.rm_stepsize),
                    "showPlots": True
                }

            logger.info(
                "Running RM fit with rm_prior=[%.3f, %.3f]%s",
                float(args.rm_range[0]),
                float(args.rm_range[1]),
                (
                    f", rm_stepsize={float(args.rm_stepsize):.6f}"
                    if args.rm_stepsize is not None
                    else ""
                ),
            )

            _, rmDict = frb.fit_RM(
                method="RMsynth",
                rm_prior=[float(args.rm_range[0]), float(args.rm_range[1])],
                fit_params=rm_fit_params,
                show_plots=False,
                tN=int(analysis_tN),
            )
            if rmDict is not None:
                logger.info("Found RM = %.2f +/- %.2f rad/m^2", rmDict['rm'], rmDict.get('rm_err', float('nan')))
                
                # Apply RM correction
                logger.info("=== Applying RM correction ===")
                frb.set(RM=rmDict['rm'])
            else:
                logger.warning("RM fitting returned None, using RM=0")
        except Exception as e:
            logger.warning("RM fitting failed: %s", e)
            logger.warning("Using RM=0. Consider using --skip-rm flag in future.")
    else:
        logger.info("Skipping RM fitting (using RM=0)")
    
    # Disable terr_crop after RM fitting to prevent crop parameter corruption
    # (ILEX has a bug where terr_crop causes negative array dimensions in some operations)
    #frb.metapar.terr_crop = None

    # Auto-center PA only if pa0 wasn't provided in config
    if use_auto_pa0:
        try:
            new_pa0_rad = auto_set_pa0_main(frb, logger=logger, tN=int(analysis_tN))
            if new_pa0_rad is not None:
                logger.info("Auto-set pa0 = %.3f deg", np.rad2deg(new_pa0_rad))
        except Exception as e:
            logger.warning("auto_set_pa0 failed: %s", e)
    
    if plot_pa:
        frb.plot_PA()
    
    if plot_ds_final or args.show_plots:
        frb.plot_data("dsI", show_plots=True)
    
    active_tN = int(getattr(frb.metapar, "tN", 1) or 1)
    active_fN = int(getattr(frb.metapar, "fN", 1) or 1)
    base_dt = float(getattr(frb.par, "dt", loaded_dt))
    base_df = float(getattr(frb.par, "df", df))
    frb_dt = float(getattr(frb.this_par, "dt", base_dt))  # sampling interval of FRB time series (final resolution)
    # compute time resolutions for reporting
    postfft_dt = raw_dt * args.nFFT  # time per FFT bin (before temporal averaging in make_dynspec)
    # target_dt = raw_dt * nFFT * dynspec_tN (requested dynspec time resolution)
    logger.info(
        "Time resolution chain: raw=%.6e ms → post-FFT loaded=%.6f ms (nFFT=%s) → target=%.6f ms (dynspec tN=%s) → FRB series=%.6f ms (active_tN=%s)",
        raw_dt,
        postfft_dt,
        args.nFFT,
        target_dt,
        dynspec_tN,
        frb_dt,
        active_tN,
    )
    logger.info(
        "Active frequency resolution: fN=%s, df=%.6f MHz (base %.6f MHz)",
        active_fN,
        base_df * active_fN,
        base_df,
    )
    logger.info("FRB parameters (base): %s", frb.par)
    
    # Step 4: Save processed data
    logger.info("=== Saving processed data ===")
    if stk_debias:
        logger.info("Saving with stk_debias=True (debiasing applied to Stokes parameters)")
    frb.save_data(
        data_list=['dsI', 'dsQ', 'dsU', 'dsV'],
        name=f"{label}_htr",
        stk_debias=stk_debias
    )
    stokes_npz_path = _write_stokes_archive(frb, args.outdir, label, stk_debias, parameters, logger)

    del frb
    I = np.load(f"{label}_htr_dsI.npy")
    Q = np.load(f"{label}_htr_dsQ.npy")
    U = np.load(f"{label}_htr_dsU.npy")
    V = np.load(f"{label}_htr_dsV.npy")
    ds = np.array([I, Q, U, V])
    np.save(os.path.join(args.outdir, f"{label}_ds.npy"), ds)

    # Step 5: Run FIRES analysis if requested
    if not args.fires:
        sys.exit(0)

    # Else: Run FIRES analysis
    logger.info("=== Running FIRES analysis ===")
    config_dir = args.fires_config_dir
    if config_dir is None:
        # Default to ~/Documents/GitHub/FIRES/paper/<frbname>/
        frbname_short = label.replace("FRB_", "").replace("FRB", "").lstrip("_").lstrip()
        config_dir = f"~/Documents/GitHub/FIRES/examples/20240318A/"#{frbname_short}/"
    
    cmd = [
        sys.executable, "-m", "fires",
        "-f", f"{label}_htr",
        "-p", "lvpa",
        "--obs-data", str(stokes_npz_path),
        "-v",
        "-o", args.outdir,
        "--config-dir", config_dir,
        "--override-param", "tau=0",
        "--plot-config", config_dir
    ]
    returncode = _run_command(cmd, logger)
    if returncode != 0:
        logger.error("FIRES analysis failed with exit code %s", returncode)
    sys.exit(returncode)


if __name__ == "__main__":
    main()
