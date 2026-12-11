"""25 radiometer-noise realisations of one noiseless profile (<profile dir>/mean_ds.npy), each measured with the
12-bin rm-evol pipeline; writes <profile dir>/perbin.json with the per-bin values, used by plot_sim_comparison.py.
Usage: perbin_trials.py <profile dir> <seed> [<trials.json to compare with>]
       perbin_trials.py observed 0         (observed values -> observed.json; frbop rm-evol gives the same)
Pass --keep-profile to keep mean_ds.npy (it is deleted afterwards by default, ~54 MB each)."""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
NT = os.path.join(HERE, "noise_trials.py"); ns = {"__file__": NT}
exec(open(NT).read().split('if __name__ == "__main__"')[0], ns)
from frbop.rmop.rm_evolution import rm_evolution
t, f_desc, flag_desc, order, f = ns["t"], ns["f_desc"], ns["flag_desc"], ns["order"], ns["f"]
K = ("bin_t_ms", "bin_pa", "bin_pa_err", "bin_pa_corr", "bin_pa_corr_err", "bin_rm", "bin_rm_err")
def bins(ds_desc):
    ds = ds_desc[:, order, :].astype(float); osd = np.nanstd(ds[:, :, t < -6], axis=2)
    r = rm_evolution(f, ds, t, ns["WINDOW"], ns["NB"], osd, fit_start=ns["C2_START"], tail=ns["TAIL"])
    tb, rm, erm = (np.asarray(r[k], float) for k in ("bin_t_ms", "bin_rm", "bin_rm_err"))
    c2 = (tb > ns["C2_START"]) & np.isfinite(rm) & np.isfinite(erm)
    o = {k: np.asarray(r[k], float).tolist() for k in K}
    o["rm_mean"] = float(np.average(rm[c2], weights=1 / erm[c2] ** 2)); o["drm"] = float(r["drm_dt"]); return o
keep = "--keep-profile" in sys.argv
argv = [a for a in sys.argv[1:] if a != "--keep-profile"]
D, seed, ref = argv[0], int(argv[1]), (argv[2] if len(argv) > 2 else None)
obs = np.load(f"{ns['OBS']}/FRB_250607_ds.npy").astype(float); obs[:, flag_desc, :] = np.nan
if D == "observed":
    json.dump(bins(obs), open("observed.json", "w")); sys.exit()
target = ns["observed_snr"](obs[0])
from types import SimpleNamespace
from fires.core.noise import compute_required_sefd, add_noise
mean = np.load(os.path.join(D, "mean_ds.npy")).astype(float)[:, ~flag_desc, :]; fg = f_desc[~flag_desc]
dp = SimpleNamespace(gdict={"width": np.array([0.53])}, time_res_ms=float(np.median(np.diff(t))))
sefd, _ = compute_required_sefd(dp, mean, np.sort(fg), target_snr=target, n_pol=2, buffer_frac=1.0)
np.random.seed(seed); full = np.full((4, len(f_desc), len(t)), np.nan); out = []
for k in range(25):
    noisy, _, _ = add_noise(dp, mean, sefd, abs(fg[1] - fg[0]) * 1e6, dp.time_res_ms / 1e3, plot_multiple_frb=True, buffer_frac=1.0)
    full[:, ~flag_desc, :] = noisy; out.append(bins(full))
res = dict(trials=out)
if ref:
    R = json.load(open(ref))["trials"]
    res["max_dev_vs_stored"] = max(abs(a["rm_mean"] - b["rm_mean"]) + abs(a["drm"] - b["drm"]) for a, b in zip(out, R))
    print(D, "max dev vs stored", res["max_dev_vs_stored"], flush=True)
json.dump(res, open(os.path.join(D, "perbin.json"), "w"))
if not keep:
    os.remove(os.path.join(D, "mean_ds.npy"))
print(D, "done", flush=True)
