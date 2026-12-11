# FRB 20250607A paper figures

Reproduction scripts for the paper, not general examples: they need the paper's data (the CRAFT `spectra2.8k`
products) and the FIRES simulation outputs, which are not in this repository. Point the environment variables
below at them.

`make_figures.sh` rebuilds every figure of the paper (under a minute). Eight come from FRBop commands, the two simulation
figures from the standalone scripts `plot_sim_comparison.py` and `plot_sim_intrinsic.py` here, and the I/L/V and
Q/L, U/L figures from FIRES (`fires` must be on the PATH for the `lv` and `qu` targets):

```bash
FRB_OBS=/mnt/Storage/craft_frb/Paper2/250607/spectra2.8k FRB_FIGS=paper_figures \
FRB_SIMS=$FRB_OBS/review_tests/forward_model_comments/fig9_allreal \
FRB_PROFILES=$FRB_OBS/review_tests/sims/rerun_rvm_per_frb/display_profiles \
FRB_PROFILES_TU=$FRB_OBS/review_tests/sims/rerun_thick_uniform/display/profiles \
./make_figures.sh            # or name figures: ./make_figures.sh lv pa_joint
```

| paper figure (label) | file | target | command |
|---|---|---|---|
| I/L/V and dynamic spectrum (`fig:htr_plot3`) | `FRB_250607_htr_t_0.0_LV.pdf` | `lv` | `fires -p lv` (FIRES) |
| Scintillation spectrum (`fig:scint_spectrum`) | `fit_scint_spectrum_powerlaw.pdf` | `scint` | `frbop scint --auto-peak-fwhm` |
| Scintillation ACF (`fig:acf`) | `fit_scint.pdf` | `scint` | same run |
| Time-resolved modulation index (`fig: mod idx`) | `fit_scint_modulation.pdf` | `modulation` | `frbop scint --peak-indices 491 800` |
| Joint subband scattering fit (`fig: sc idx`) | `scattering_fit_subbands.pdf` | `subbands` | `frbop scatt-joint --compare` |
| Time-resolved RM (`fig: RM`) | `FRB_250607_time_series.pdf` | `time_series` | `frbop rm --time-series` |
| Burn's law (`fig: burns law main`) | `FRB_250607_peak2_burns_law.pdf` | `burns` | `frbop rm --time-avg` |
| Poincaré tilt (`fig: poincare freq`) | `FRB_250607_poincare_tilt.pdf` | `poincare` | `frbop rm --poincare-tilt 50` |
| Subband PA fits (`fig: PA freq`) | `scattering_fit_pa_joint_fit.pdf` | `pa_joint` | `frbop scatt --pa-joint-fit` |
| Simulated vs observed PA/RM (`fig: sims`) | `FRB_250607_sim_comparison.pdf` | `sim_comparison` | `frbop rm-evol`, then `python plot_sim_comparison.py` |
| Intrinsic vs scattered (`fig: sim intrinsic`) | `FRB_250607_sim_intrinsic.pdf` | `sim_intrinsic` | `frbop scatt --pa-joint-fit`, then `python plot_sim_intrinsic.py` |
| Q/L, U/L dynamic spectra (`fig:QU`, appendix) | `FRB_250607_htr_t_0.0_QU.pdf` | `qu` | `fires -p qu` (FIRES) |

The full option lists are in `make_figures.sh`.

Notes:

* The subband PA figure marks the post-emission time from the joint fit (`--post-emission-model`, −0.21 ms), as its
  caption says. Without that option `frbop scatt` uses a single scattered Gaussian (+0.11 ms).
* The simulation figures plot FIRES products made outside FRBop: the per-seed noise trials measured with the
  12-bin pipeline (`perbin.json`, from `review_tests/forward_model_comments/fig9_allreal/run.sh`) and the
  noiseless profiles (`mean_ds.npy`). The observed side of both figures is computed here.
