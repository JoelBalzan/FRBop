"""
Scenario definitions for the FIRES forward simulations of FRB 20250607A (R1.4, R2.3(ii), R2.6).

scenarios(seed) returns {name: (fires config dict, description)}: null, paswing20, paswing60, subpa30,
drm08, drm10. The paper uses gen_noiseless.py (psn model, noiseless mean Stokes) + noise_trials.py on
these scenarios; gen_screen.py swaps the thin screen for a thick or uniform one.

The end-to-end efield path below (simulate / to_observed, run as
  python make_sims.py <scenario|all> <outdir> [seed])
was the first version and is superseded; it is kept for reference.
"""
import os, sys, copy, logging
import numpy as np
import tomli_w

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["FRB_OBS"]   # the spectra2.8k data folder

# ------------------------------------------------------------------ observed grid
t_obs = np.load(f"{DATA}/FRB_250607_htr_time.npy")
f_obs = np.load(f"{DATA}/FRB_250607_htr_freq.npy")           # descending, MHz
DT = float(np.median(np.diff(t_obs)))

# ------------------------------------------------------------------ base config
def component(t0, fwhm, amp, spec, pa=0.0, dpa=0.0, lfrac=0.97, vfrac=0.15, N=1000):
    return {
        "t0_ms": t0, "width_ms": fwhm, "amplitude_Jy": amp, "spectral_index": spec,
        "tau_ms": TAU, "dm": 0.0, "rm": 0.0, "pa_deg": pa, "lfrac": lfrac, "vfrac": vfrac,
        "dpa_deg_per_ms": dpa, "band_centre_MHz": 0.0, "band_width_MHz": 0.0,
        "microshots": {"N": N, "width_frac_low": 0.05, "width_frac_high": 0.20},
        "microshot_scatter": {
            "t0_sigma_ms": 0.0, "width_sigma_ms": 0.0, "amplitude_sigma": 0.0, "spectral_index_sigma": 0.0,
            "tau_sigma_ms": 0.0, "dm_sigma": 0.0, "rm_sigma": 3.5, "pa_sigma_deg": 0.0, "lfrac_sigma": 0.0,
            "vfrac_sigma": 0.0, "dpa_sigma": 0.0, "band_centre_sigma": 0.0, "band_width_sigma": 0.0},
        "amplitude_distribution": {"type": "normal",
                                   "powerlaw": {"alpha": 3.0, "xmin_scale": 0.01, "xmax_scale": 1.0},
                                   "lognormal": {"sigma": 0.3},
                                   "uniform": {"low_scale": 0.0, "high_scale": 2.0}},
    }

# Intrinsic components from the joint two-component scattered-Gaussian fit to the four subbands
# (C2a/C2b sigma = 0.113 ms, amplitude ratio 0.85, tau(919.5 MHz) = 1.575 ms, alpha = -4.57).
# A single scattered Gaussian fitted to these simulations returns tau ~ 1.3-1.45 ms, as for the data.
TAU, ALPHA = 1.575, -4.57
# Spectral indices and the C1 amplitude are tuned so the subband C1 and C2 fluences match the data.
C1  = dict(t0=-3.713, fwhm=0.53, amp=0.18, spec=-1.0, lfrac=0.97, vfrac=0.02)
C2A = dict(t0=-0.966, fwhm=0.266, amp=1.00, spec=2.6)
C2B = dict(t0=-0.548, fwhm=0.266, amp=0.85, spec=2.6)

def base_config(name, seed):
    return {
        "meta": {"name": name, "seed": seed, "version": 1},
        "simulation": {"grid": {
            "f_start_MHz": 751.5, "f_end_MHz": 1087.5, "df_MHz": 0.12,
            "t_start_ms": float(t_obs[0]), "t_end_ms": float(t_obs[-1]), "dt_ms": DT,
            "reference_freq_MHz": 919.5}},
        "propagation": {
            "scattering": {"index": ALPHA, "screen": "thin", "drm_dt": 0.0},
            "rm": {"RM": 0.0, "order": "pre"},
            "derotate": {"enable": False},
            "scintillation": {"enable": False, "timescale_s": 300, "bandwidth_Hz": 7.1e5,
                              "derive_from_tau": False, "N_images": 5000, "theta_extent": 3.0,
                              "return_field": False}},
        "emission": {
            "model": "efield",
            "rvm_swing": {"enable": False, "alpha_deg": 45.0, "beta_deg": 5.0, "period_ms": 1.0,
                          "phase0_ms": 0.0, "psi0_deg": 0.0},
            "components": [component(**C1), component(**C2A), component(**C2B)]},
        "analysis": {"buffer_fraction": 1.0, "sweep": {"enable": False, "mode": "none",
                     "parameter": {"component": 0, "name": "tau_ms", "start": 0.0, "stop": 1.0, "step": 1.0}}},
        "observation": {"sefd": 0, "target_snr": 0.0, "baseline_correct": False},
        "numerics": {"n_cpus": 1, "nseed": 1},
        "output": {"directory": "output"},
    }

# ------------------------------------------------------------------ scenarios
def scenarios(seed):
    S = {}
    c = base_config("null", seed); S["null"] = (c, "constant intrinsic PA, no delay-dependent RM")
    for dpa in (-20.0, -60.0):
        c = base_config(f"paswing{int(-dpa)}", seed)
        # FIRES dpa_deg_per_ms is referenced to each microshot's own t0, so it does not produce an
        # ensemble PA ramp; use the RVM swing instead. With alpha = -beta the RVM is exactly linear,
        # psi(t) = psi0 + 180 - 2 pi (t - phase0) / period, i.e. dPA/dt = -360/period deg/ms.
        c["emission"]["rvm_swing"] = {"enable": True, "alpha_deg": 30.0, "beta_deg": -30.0,
                                      "period_ms": 360.0 / abs(dpa), "phase0_ms": -0.757, "psi0_deg": -180.0}
        S[f"paswing{int(-dpa)}"] = (c, f"frequency-independent intrinsic PA ramp {dpa:+.0f} deg/ms across C2")
    c = base_config("subpa30", seed); c["emission"]["components"][2]["pa_deg"] = -30.0
    S["subpa30"] = (c, "C2b PA offset by -30 deg from C2a (unresolved sub-components)")
    c = base_config("drm08", seed); c["propagation"]["scattering"]["drm_dt"] = -0.8
    S["drm08"] = (c, "constant intrinsic PA, RM gradient with scattering delay -0.8 rad m^-2 per ms")
    c = base_config("drm10", seed); c["propagation"]["scattering"]["drm_dt"] = -1.0
    S["drm10"] = (c, "constant intrinsic PA, RM gradient with scattering delay -1.0 rad m^-2 per ms")
    return S

# ------------------------------------------------------------------ simulate
def simulate(cfg_path):
    sys.path.insert(0, HERE); import frbop_env  # noqa: F401 (tk stub)
    from fires.core.genfrb import _master_to_internal, channel_centres
    from fires.core.genfns import efield_dspec
    from fires.utils.params import GDICT_KEYS
    from fires.utils.utils import dspecParams
    out = _master_to_internal(cfg_path)
    sim, prop, comps, sd, amp_sampling, scint, *_ = out
    rvm = out[8]
    freq = channel_centres(sim["f0"], sim["f1"], sim["f_res"])
    time = np.arange(sim["t0"], sim["t1"] + sim["t_res"], sim["t_res"], dtype=float)
    gdict = {k: np.array([getattr(c, k) for c in comps], dtype=float) for k in GDICT_KEYS}
    gdict["amp_sampling"] = amp_sampling; gdict["pa_swing"] = rvm
    sd_dict = {k: getattr(sd, k) for k in sd.__dataclass_fields__}
    import tomllib
    seed = tomllib.load(open(cfg_path, "rb"))["meta"]["seed"]
    dp = dspecParams(gdict=gdict, sd_dict=sd_dict, scint_dict=None, prop_dict=prop, freq_mhz=freq,
                     freq_res_mhz=sim["f_res"], time_ms=time, time_res_ms=sim["t_res"], seed=seed, nseed=1,
                     sefd=0.0, ref_freq_mhz=sim["reference_freq"], phase_window="total", freq_window="full-band",
                     buffer_frac=1.0, sweep_mode="none")
    dspec, *_ = efield_dspec(dp, False, xname=None, target_snr=None, baseline_correct=False, diagnostics=False)
    return np.asarray(dspec), freq, time

def to_observed(dspec, freq, time, seed):
    """Match grid/orientation, scale to observed C2, add observed noise, copy flags."""
    nt = len(t_obs)
    d = dspec[:, ::-1, :nt]                                   # descending frequency
    if d.shape[2] < nt: d = np.pad(d, ((0, 0), (0, 0), (0, nt - d.shape[2])))
    assert np.allclose(freq[::-1], f_obs, atol=1e-6), "frequency grid mismatch"
    obs = np.load(f"{DATA}/FRB_250607_ds.npy", mmap_mode="r")
    pre = t_obs < -6
    good = np.all(np.isfinite(obs[0]), axis=1) & (np.nanstd(obs[0][:, pre], axis=1) > 0)
    # scale: band-averaged C2 fluence (samples 491-880) equal to observed
    s_obs = np.nansum(np.nanmean(obs[0][good][:, 491:881], axis=0))
    s_sim = np.nansum(np.nanmean(d[0][good][:, 491:881], axis=0))
    d = d * (s_obs / s_sim)
    rng = np.random.default_rng(seed + 1000)
    sig = np.nanstd(np.asarray(obs[:, :, pre]), axis=2)        # (4, nchan)
    d = d + rng.standard_normal(d.shape) * sig[:, :, None]
    d[:, ~good, :] = np.asarray(obs[:, ~good, :])            # copy flagged channels as in the data
    return d.astype(np.float64)

if __name__ == "__main__":
    which, outdir = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    os.makedirs(outdir, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    S = scenarios(seed)
    names = list(S) if which == "all" else which.split(",")
    for n in names:
        cfg, desc = S[n]
        d = os.path.join(outdir, n); os.makedirs(d, exist_ok=True)
        cfg_path = os.path.join(d, "fires.toml")
        with open(cfg_path, "wb") as fh: tomli_w.dump(cfg, fh)
        with open(os.path.join(d, "README.txt"), "w") as fh: fh.write(desc + "\n")
        ds, fr, tm = simulate(cfg_path)
        np.save(os.path.join(d, "noiseless_ds.npy"), ds[:, ::-1, :len(t_obs)].astype(np.float32))
        cube = to_observed(ds, fr, tm, seed)
        np.save(os.path.join(d, "FRB_250607_ds.npy"), cube)
        np.save(os.path.join(d, "FRB_250607_htr_time.npy"), t_obs)
        np.save(os.path.join(d, "FRB_250607_htr_freq.npy"), f_obs)
        print(f"{n}: {desc}; cube {cube.shape}", flush=True)
