"""
Radiometer-noise realisations of a noiseless FIRES profile, analysed with the 12-bin RM pipeline
(frbop.rmop.rm_evolution, theoretical errors, no jackknife).

Noise uses FIRES' own code: compute_required_sefd() sets the SEFD that gives the observed Stokes-I S/N
(same definition, 95% boxcar window), and add_noise() draws white radiometer noise in I, Q, U, V.
Flagged channels are removed as in the data.

Per realisation the statistics are (the scatter over realisations is the uncertainty):
  drm       weighted straight-line slope of the 12-bin RMs over C2 (rad m^-2 ms^-1)
  drm_tail  the same over the tail bins
  dpa_tail  weighted slope of the band-averaged PA over the tail bins (deg ms^-1)
  dpa_derot weighted slope of the per-bin derotated PA over the tail bins (deg ms^-1)
  rm_mean   weighted mean of the bin RMs over C2 (rad m^-2, residual to -428.2); the static RM offset
            (RM0) of each scenario is set so that this matches the data
Added in the rerun (rerun_rvm_per_frb):
  hb_diff       half-band test: weighted mean of RM(<919.5 MHz) - RM(>919.5 MHz) over the C2 bins
  hb_diff_tail  the same over the tail bins only (TAIL window)
  sb_slope_<f>  subband PA slopes (deg/ms) over the Fig. 8c tail window (-0.31, 1.98) ms, from FRBop's
                subband_pa_joint_fit (4 equal subbands, decimate 8, L S/N >= 3, burst samples 339-873);
                on the data this gives -5.18, -5.80, -6.90, -7.55 against -5.16, -5.66, -6.97, -7.26 from scatt

Usage: python noise_trials.py <noiseless dir | observed> <ntrials> <seed>
Writes <dir>/trials.json (or observed_stats.json next to this script).
Data directory: $FRB_OBS (required).
"""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frbop_env  # noqa: F401  (Tk stub for RM-Tools)
from frbop.rmop.rm_evolution import rm_evolution
from frbop.scop.pa_joint import subband_pa_joint_fit

OBS = os.environ["FRB_OBS"]
t = np.load(f"{OBS}/FRB_250607_htr_time.npy")
f_desc = np.load(f"{OBS}/FRB_250607_htr_freq.npy")
flag_desc = np.load(f"{OBS}/flagged_channels.npy").astype(bool)
order = np.argsort(f_desc); f = f_desc[order] * 1e6
WINDOW, NB, TAIL, C2_START = (340, 874), 12, (-0.2, 3.6), -1.43
SPLIT, SB_TAIL, SB_WIN = 919.5e6, (-0.31, 1.98), (339, 874)
_edges = np.linspace(0, len(f_desc), 5).astype(int)
SB_BANDS = [(float(np.mean(f_desc[a:b])), a, b) for a, b in zip(_edges[:-1], _edges[1:])]   # descending freq


def subband_slopes(ds_desc):
    lo, hi = SB_WIN
    r = subband_pa_joint_fit(SB_BANDS, ds_desc[1][:, lo:hi], ds_desc[2][:, lo:hi], t[lo:hi], f_desc,
                             ds_desc[1], ds_desc[2], len(t), decimate=8, snr_min=3.0, tail_window=SB_TAIL)
    if r is None:
        return {}
    return {f"sb_slope_{fr:.0f}": float(s) for fr, s in zip(r["freq"], r["slopes_deg_per_ms"])}


def stats(ds_desc):
    """ds_desc: (4, nchan, ntime), frequency descending, flagged channels NaN."""
    ds = ds_desc[:, order, :].astype(float)
    osd = np.nanstd(ds[:, :, t < -6], axis=2)
    r = rm_evolution(f, ds, t, WINDOW, NB, osd, fit_start=C2_START, tail=TAIL, split_freq_hz=SPLIT)
    tb, rm, erm = (np.asarray(r[k], float) for k in ("bin_t_ms", "bin_rm", "bin_rm_err"))
    c2 = (tb > C2_START) & np.isfinite(rm) & np.isfinite(erm)
    rm_mean = float(np.average(rm[c2], weights=1 / erm[c2] ** 2))  # weighted mean RM of C2 (residual to -428.2)
    th = np.asarray(r["halfband_t_ms"], float)
    d = np.asarray(r["halfband_rm_lo"], float) - np.asarray(r["halfband_rm_hi"], float)
    e2 = np.asarray(r["halfband_rm_lo_err"], float) ** 2 + np.asarray(r["halfband_rm_hi_err"], float) ** 2
    tw = (th > TAIL[0]) & (th < TAIL[1]) & np.isfinite(d) & np.isfinite(e2)
    hb_tail = float(np.sum(d[tw] / e2[tw]) / np.sum(1 / e2[tw])) if tw.any() else np.nan
    out = dict(drm=r["drm_dt"], drm_tail=r["drm_dt_tail"], dpa_tail=r["dpa_tail"], dpa_derot=r["dpa_derot"],
               rm_mean=rm_mean, hb_diff=r["halfband_mean_diff"], hb_diff_tail=hb_tail)
    out.update(subband_slopes(ds_desc))
    return out


def observed_snr(I_desc):
    """FIRES compute_required_sefd S/N definition applied to a (noisy) observed profile."""
    from fires.utils.profiles import boxcar_width
    prof = np.nansum(I_desc, axis=0)
    left, right = boxcar_width(prof, frac=0.95)
    off = prof[: max(left - 1, 10)]
    return float(np.nansum(prof[left:right + 1]) / (np.nanstd(off) * np.sqrt(right - left + 1)))


if __name__ == "__main__":
    D, ntr, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    obs = np.load(f"{OBS}/FRB_250607_ds.npy").astype(float)
    obs[:, flag_desc, :] = np.nan
    target = observed_snr(obs[0])
    if D == "observed":
        s = stats(obs); s["target_snr"] = target
        json.dump(s, open(os.path.join(HERE, "observed_stats.json"), "w"), indent=1); print(s); sys.exit()
    from types import SimpleNamespace
    from fires.core.noise import compute_required_sefd, add_noise
    mean = np.load(os.path.join(D, "mean_ds.npy")).astype(float)[:, ~flag_desc, :]
    fg = f_desc[~flag_desc]
    dp = SimpleNamespace(gdict={"width": np.array([0.53])}, time_res_ms=float(np.median(np.diff(t))))
    sefd, _ = compute_required_sefd(dp, mean, np.sort(fg), target_snr=target, n_pol=2, buffer_frac=1.0)  # FIRES expects ascending
    df_hz = abs(fg[1] - fg[0]) * 1e6; dt_s = dp.time_res_ms / 1e3
    np.random.seed(seed)
    out = dict(target_snr=target, sefd=float(sefd), trials=[])
    full = np.full((4, len(f_desc), len(t)), np.nan)
    for k in range(ntr):
        noisy, _, snr = add_noise(dp, mean, sefd, df_hz, dt_s, plot_multiple_frb=True, buffer_frac=1.0)
        full[:, ~flag_desc, :] = noisy
        s = stats(full); s["snr"] = float(snr); out["trials"].append(s)
    json.dump(out, open(os.path.join(D, "trials.json"), "w"), indent=1)
    print(D, "done", flush=True)
