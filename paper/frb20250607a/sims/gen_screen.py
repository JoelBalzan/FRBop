"""Noiseless mean-Stokes cube for a scenario with a thick or uniform screen (rerun with the current FIRES
kernels: Williamson 1972 full solutions, FIRES 8095a49/c842fc3, tau = decay time of the exponential tail).

tau is set so that the kernel's median delay equals that of the thin screen used for the thin-screen sims
(tau = 1.575 ms at 919.5 MHz, kernel evaluated to PAD_FACTOR * tau, default 15), alpha = -4.57.
Before generating, the per-channel kernels actually used are checked to have decayed below 1e-4 of their
peak at the truncation point.
Usage: python gen_screen.py <scenario> <screen> <seed> <outdir>    (env RM0, PAD_FACTOR)
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_noiseless as G, make_sims as M
from fires.core.dspec import _williamson_kernel, _build_irf

PAD = float(os.environ.get("PAD_FACTOR", "15"))
TAU_THIN = 1.575


def median_per_tau(screen, pad=PAD, n=2_000_000):
    """Median delay / tau of the kernel truncated at pad*tau (fine midpoint grid, tau = 1)."""
    x = (np.arange(n) + 0.5) * pad / n
    h = np.exp(-x) if screen == "thin" else _williamson_kernel(x, 1.0, screen)
    c = np.cumsum(h); c /= c[-1]
    return float(np.interp(0.5, c, x))


MED = {s: median_per_tau(s) for s in ("thin", "thick", "uniform")}
TAU = {s: TAU_THIN * MED["thin"] / MED[s] for s in MED}


def kernel_check(screen, tau_ref):
    sim = M.base_config("x", 0)["simulation"]["grid"]
    f = np.arange(sim["f_start_MHz"], sim["f_end_MHz"] + sim["df_MHz"] / 2, sim["df_MHz"])
    taus = tau_ref * (f / 919.5) ** M.ALPHA
    irf, t, mp, L = _build_irf(taus, M.DT, 10, PAD, screen)
    worst = 0.0
    for k in range(len(taus)):
        nz = np.nonzero(irf[k])[0][-1]
        worst = max(worst, irf[k, nz] / irf[k].max())
    return dict(screen=screen, tau_ref=tau_ref, pad=PAD, tau_min=float(taus.min()), tau_max=float(taus.max()),
                dt=M.DT, worst_cut_over_peak=float(worst), median_per_tau=MED[screen])


if __name__ == "__main__":
    sc, screen, seed, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    chk = kernel_check(screen, TAU[screen])
    print(json.dumps(chk), flush=True)
    assert chk["worst_cut_over_peak"] < 1e-4, chk
    orig = M.scenarios

    def patched(seed):
        out = orig(seed)
        for k, (cfg, desc) in out.items():
            cfg["propagation"]["scattering"]["screen"] = screen
            for c in cfg["emission"]["components"]:
                c["tau_ms"] = TAU[screen]
        return out
    M.scenarios = patched
    tmp = os.path.join(outdir, f"_tmp_{screen}")   # per-screen staging dir: thick and uniform jobs run in parallel
    G.main(sc, seed, tmp)
    d = os.path.join(outdir, f"{sc}_{screen}_s{seed}")
    os.rename(os.path.join(tmp, f"{sc}_s{seed}"), d)
    json.dump(chk, open(os.path.join(d, "kernel_check.json"), "w"), indent=1)
