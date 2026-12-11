"""
Noiseless (mean Stokes, FIRES psn model) dynamic spectra for each scenario and microshot seed.
Usage: python gen_noiseless.py <scenario> <seed> <outdir>
Writes <outdir>/<scenario>_s<seed>/{fires.toml, mean_ds.npy (4, nchan, ntime; freq descending, float32)}.
"""
import os, sys, copy
import numpy as np, tomli_w
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import frbop_env  # noqa: F401 (tk stub)
import make_sims as M

def main(sc, seed, outdir):
    cfg, desc = M.scenarios(seed)[sc]
    cfg = copy.deepcopy(cfg); cfg["emission"]["model"] = "psn"
    rm0 = float(os.environ.get("RM0", "0"))
    if rm0: cfg["propagation"]["rm"]["RM"] = rm0   # constant RM relative to the derotation RM (static, pre-scattering)
    d = os.path.join(outdir, f"{sc}_s{seed}"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "fires.toml")
    with open(p, "wb") as fh: tomli_w.dump(cfg, fh)
    open(os.path.join(d, "README.txt"), "w").write(desc + f"; microshot seed {seed}; noiseless mean Stokes (psn)\n")
    import fires.core.dspec as _dspec
    # Rerun: scattering-kernel padding 15 (FIRES default 5 truncates the top channels' kernels after ~2.5 ms)
    _d = list(_dspec.scatter_dspec.__defaults__); _d[0] = int(os.environ.get("PAD_FACTOR", "15"))
    _dspec.scatter_dspec.__defaults__ = tuple(_d)
    from fires.core.genfrb import _master_to_internal, channel_centres
    from fires.core.genfns import psn_dspec
    from fires.utils.params import GDICT_KEYS
    from fires.utils.utils import dspecParams
    out = _master_to_internal(p)
    sim, prop, comps, sdp, amp, *_ = out
    freq = channel_centres(sim["f0"], sim["f1"], sim["f_res"])
    time = np.arange(sim["t0"], sim["t1"] + sim["t_res"], sim["t_res"], dtype=float)
    g = {k: np.array([getattr(c, k) for c in comps], dtype=float) for k in GDICT_KEYS}
    g["amp_sampling"] = amp; g["pa_swing"] = out[8]
    sd = {k: getattr(sdp, k) for k in sdp.__dataclass_fields__}
    dp = dspecParams(gdict=g, sd_dict=sd, scint_dict=None, prop_dict=prop, freq_mhz=freq,
                     freq_res_mhz=sim["f_res"], time_ms=time, time_res_ms=sim["t_res"], seed=seed, nseed=1,
                     sefd=0.0, ref_freq_mhz=sim["reference_freq"], phase_window="total", freq_window="full-band",
                     buffer_frac=1.0, sweep_mode="none")
    ds, *_ = psn_dspec(dp, False, xname=None, target_snr=None, baseline_correct=False, diagnostics=False)
    nt = len(M.t_obs)
    ds = np.asarray(ds)[:, ::-1, :nt]
    if ds.shape[2] < nt: ds = np.pad(ds, ((0, 0), (0, 0), (0, nt - ds.shape[2])))
    np.save(os.path.join(d, "mean_ds.npy"), ds.astype(np.float32))
    print(f"{sc} seed {seed}: done", flush=True)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
