import argparse
import runpy
import sys
from typing import Sequence

COMMANDS = {
    "dm": ("DM optimization", "frbop.dmop.dm_optimisation"),
    "ds-plot": ("I/L/V and Q/L, U/L dynamic-spectrum figures", "frbop.utils.dspec_plots"),
    "ln": ("Lensing search", "frbop.lnop.lnop_cli"),
    "pa": ("PA / RVM fitting", "frbop.paop.paop_cli"),
    "rm": ("RM fitting", "frbop.rmop.rm_fitting"),
    "rm-tau": ("RM-tau correlation", "frbop.rmop.rm_tau.rm_tau_correlation"),
    "rm-evol": ("Time-resolved RM / PA evolution tests", "frbop.rmop.rm_evolution"),
    "scint": ("Scintillation fit", "frbop.scop.fit_frb_scintillation"),
    "scatt": ("Scattering timescale fit", "frbop.scop.fit_scattering_timescale"),
    "scatt-joint": ("Joint multi-component scattering fit", "frbop.scop.joint_scattering"),
    "sim-plot": ("Figures comparing forward-modelled bursts with the data", "frbop.simop.sim_plots"),
    "sn": ("S/N optimization", "frbop.snop.snop_cli"),
}


def _run_module(module_name: str, forwarded_args: Sequence[str]) -> int:
    old_argv = sys.argv[:]
    try:
        sys.argv = [module_name, *forwarded_args]
        runpy.run_module(module_name, run_name="__main__")
        return 0
    except ModuleNotFoundError as exc:
        print(
            f"Missing dependency while running {module_name}: {exc}. "
            "Install the required extras, e.g. pip install -e '.[all]'"
        )
        return 2
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code)
        return 1
    finally:
        sys.argv = old_argv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frbop",
        description="Unified CLI for FRB optimization tools",
        epilog=(
            "Examples:\n"
            "  frbop dm --stokes-i I.npy --freq freq.npy --time time.npy\n"
            "  frbop pa -q Q.npy -u U.npy --time time.npy --period-ms 1.6\n"
            "  frbop rm -i I.npy -q Q.npy -u U.npy --freq freq.npy\n"
            "  frbop rm-tau --sigma-rm 30 --sigma-rm-err 2 --rm 400 --tau 0.5 --freq 1300\n"
            "  frbop rm-evol ds.npy --freq freq.npy --time time.npy --window-idx 340 874 --tail -0.2 3.6\n"
            "  frbop scint FRB_250607_htr_dsI.npy --freq FRB_250607_htr_freq.npy\n"
            "  frbop scatt FRB_250607_htr_dsI.npy --freq FRB_250607_htr_freq.npy\n"
            "  frbop scatt-joint ds.npy --freq freq.npy --time time.npy --comp -3 0.3 -4.5 -1.8 1.5 ... [--compare-screens]\n"
            "  frbop sn -x xpol.npy -y ypol.npy -p parameters.txt\n"
            "  frbop ln Vx.npy Vy.npy --dt 1.25e-9 --frame 2.56e-6"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", nargs="?", choices=sorted(COMMANDS.keys()), help="Tool to run")
    return parser


def main() -> int:
    argv = sys.argv[1:]
    parser = _build_parser()

    if not argv or argv[0] in {"-h", "--help"}:
        parser.print_help()
        return 0

    command = argv[0]
    if command not in COMMANDS:
        parser.error(f"invalid choice: '{command}' (choose from {', '.join(sorted(COMMANDS.keys()))})")

    remaining = argv[1:]
    if remaining and remaining[0] == "--":
        remaining = remaining[1:]

    module_name = COMMANDS[command][1]
    return _run_module(module_name, remaining)
