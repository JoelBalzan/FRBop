#!/usr/bin/env bash
# Rebuild every figure of the FRB 20250607A paper: FRBop, FIRES for the lv and qu figures, and the two standalone
# scripts here (which use FRBop's plotting style) for the simulation figures.
#
#   FRB_OBS=/path/to/spectra2.8k FRB_FIGS=/path/to/output ./make_figures.sh [figure ...]
#
# FRB_OBS   folder with FRB_250607_ds.npy, FRB_250607_htr_{dsI,freq,time}.npy and flagged_channels.npy
#           (the data are dedispersed and derotated at RM = -428.2 rad m^-2)
# FRB_FIGS  output folder (default ./paper_figures); the figures land there under their paper file names,
#           intermediate products in $FRB_FIGS/work
# The intrinsic-vs-scattered figure also needs noiseless FIRES profiles (sims/run_sims.sh profiles makes them):
# FRB_SIMS        optional: folder with thin/<scenario>_s<seed>/perbin.json and screens/... (default: data/perbin,
#                 the noise trials used for the paper; sims/run_sims.sh regenerates them)
# FRB_PROFILES    noiseless thin-screen profiles, <scenario>_s<seed>/mean_ds.npy (plot_sim_intrinsic.py)
# FRB_PROFILES_TU the same for the thick-screen and uniform-medium kernels
#
# With no arguments every figure is made; otherwise only the named ones, from:
#   lv qu scint modulation subbands time_series burns poincare pa_joint sim_comparison sim_intrinsic
set -euo pipefail
: "${FRB_OBS:?set FRB_OBS to the data folder}"
export FRB_FIGS=$(realpath -m "${FRB_FIGS:-paper_figures}")
HERE=$(cd "$(dirname "$0")" && pwd)
D=$FRB_OBS
W=$FRB_FIGS/work
mkdir -p "$W"
export MPLBACKEND=Agg
CUBE=(--freq "$D/FRB_250607_htr_freq.npy" --time "$D/FRB_250607_htr_time.npy")
SCINT=(--redshift 0.2106 --ra-hms 02:32:43.44488639 --dec-dms=-39:20:27.9387337 --estimate-lg-ne2025
       --tau-ms 1.58 --lag-zoom 5 --fmin 760 --fmax 1080 --pub-col 2 --mod-plot --mod-nbins 40 --mod-sigma 10)
TARGETS=("$@")
want() { [ ${#TARGETS[@]} -eq 0 ] && return 0; for t in "${TARGETS[@]}"; do [ "$t" = "$1" ] && return 0; done; return 1; }
run() { echo "+ $*"; "$@"; }
in_dir() { mkdir -p "$W/$1"; cd "$W/$1"; }

# Fig. htr_plot3: I/L/V profile and dynamic spectrum (0.167 ms, 0.96 MHz); Fig. QU (appendix): Q/L, U/L (0.334 ms, 12 MHz).
# These two are made with FIRES (not FRBop), using fires.toml and plotparams.toml in $FRB_OBS
# (plotparams: t_scrunch = 10, f_scrunch = 8). Scrunch QU with --override-plot, not -ts/-fs.
if want lv || want qu; then
  in_dir fires
  FIRES=(-f FRB_250607_htr --obs-data "$D" -v -o . --config-dir "$D" --override-param "tau=0" --pub-col 2)
  if want lv; then run fires -p lv "${FIRES[@]}"; cp FRB_250607_htr_t_0.0_LV.pdf "$FRB_FIGS/"; fi
  if want qu; then
    run fires -p qu "${FIRES[@]}" --override-plot general.t_scrunch=20 general.f_scrunch=100
    cp FRB_250607_htr_t_0.0_QU.pdf "$FRB_FIGS/"
  fi
fi

# Fig. scintillation (a) spectrum + power law, (b) ACF + Lorentzian: C2 FWHM gate, 5 MHz maximum lag
if want scint; then
  in_dir scint_fwhm
  run frbop scint "$D/FRB_250607_htr_dsI.npy" "${CUBE[@]}" "${SCINT[@]}" --auto-peak-fwhm --fit-max-lag 5 --output fit_scint
  cp fit_scint.pdf fit_scint_spectrum_powerlaw.pdf "$FRB_FIGS/"
fi

# Fig. mod idx: time-resolved modulation index over bins 491-800
if want modulation; then
  in_dir scint_mod
  run frbop scint "$D/FRB_250607_htr_dsI.npy" "${CUBE[@]}" "${SCINT[@]}" --peak-indices 491 800 --fit-max-lag 5 --output fit_scint
  cp fit_scint_modulation.pdf "$FRB_FIGS/"
fi

# Fig. sc idx: joint three-component subband scattering fit (its .json also gives the post-emission time)
if want subbands || want pa_joint; then
  in_dir scatt_joint
  run frbop scatt-joint "$D/FRB_250607_ds.npy" "${CUBE[@]}" --flag "$D/flagged_channels.npy" \
      --comp -3.0 0.3 -4.5 -1.8 1.5 --comp -0.8 0.2 -1.6 1.5 1.5 --comp 0.5 0.3 -1.6 4.0 2.5 \
      --multistart -0.4 0.0 0.5 1.0 1.5 2.5 --compare --output scattering_fit_subbands
  cp scattering_fit_subbands.pdf "$FRB_FIGS/"
fi

# Fig. RM: time-resolved RM and polarisation, 12 bins, dRM/dt fit over C2
if want time_series; then
  in_dir rm_time_series
  run frbop rm --stokes-cube "$D/FRB_250607_ds.npy" "${CUBE[@]}" --time-series --peak-indices 340 874 --time-bins 12 \
      -pscr 20 --no-full-time --rm-fit-start -1.43 --ext pdf --output FRB_250607
  cp FRB_250607_time_series.pdf "$FRB_FIGS/"
fi

# Fig. burns law main: Burn's-law fit to C2 (the second of the two components), 100 frequency bins
if want burns; then
  in_dir rm_burns
  run frbop rm --stokes-cube "$D/FRB_250607_ds.npy" "${CUBE[@]}" --time-avg --peak-indices 321 482 491 880 \
      --freq-bins 100 --exclude-edge-bins 2 --pub-col 2 --ext pdf -o FRB_250607
  cp FRB_250607_peak2_burns_law.pdf "$FRB_FIGS/"
fi

# Fig. poincare freq: Poincare small-circle tilt test, 50 frequency bins (46 after the band edges)
if want poincare; then
  in_dir rm_tilt
  run frbop rm --stokes-cube "$D/FRB_250607_ds.npy" "${CUBE[@]}" --time-avg --peak-indices 491 880 \
      --freq-bins 100 --exclude-edge-bins 2 --pub-col 2 --poincare-tilt 50 --poincare-tilt-rm-applied -428.2 \
      --pcrop-lat 2 23 --ext pdf -o FRB_250607
  cp FRB_250607_poincare_tilt.pdf "$FRB_FIGS/"
fi

# Fig. PA freq: subband PA fits, tail window -0.31 to 1.98 ms, L S/N >= 3, post-emission line from the joint fit
if want pa_joint; then
  in_dir scatt_pa
  run frbop scatt "$D/FRB_250607_ds.npy" "${CUBE[@]}" --peak-indices 491 880 --freq-bands 4 --fit-index \
      --pa-joint-fit --pa-decimate 8 --pa-snr-min 3 --pa-tail-window -0.31 1.98 \
      --post-emission-model "$W/scatt_joint/scattering_fit_subbands.json" --output scattering_fit.pdf --pub-col 2
  cp scattering_fit_pa_joint_fit.pdf "$FRB_FIGS/"
fi

# Fig. sims: observed (rm-evol) vs simulated 12-bin PA, derotated PA and RM
if want sim_comparison; then
  in_dir rm_evol
  run frbop rm-evol "$D/FRB_250607_ds.npy" "${CUBE[@]}" --flag "$D/flagged_channels.npy" --window-idx 340 874 \
      --n-bins 12 --fit-start -1.43 --tail -0.2 3.6 --split-freq 919.5 --output FRB_250607_rm_evolution --no-plot
  run python "$HERE/plot_sim_comparison.py" "$FRB_FIGS/FRB_250607_sim_comparison.pdf"
fi

# Fig. sim intrinsic: intrinsic vs scattered C2 per scenario, with fits to the observed subband PAs (L S/N >= 8)
if want sim_intrinsic; then
  in_dir subband
  run frbop scatt "$D/FRB_250607_ds.npy" "${CUBE[@]}" --peak-indices 491 880 --freq-bands 4 --fit-index \
      --pa-joint-fit --pa-decimate 8 --pa-tail-window -0.31 1.98 --no-post-emission-line --output subband.pdf
  : "${FRB_PROFILES:?set FRB_PROFILES for sim_intrinsic}" "${FRB_PROFILES_TU:?set FRB_PROFILES_TU for sim_intrinsic}"
  run python "$HERE/plot_sim_intrinsic.py" "$FRB_FIGS/FRB_250607_sim_intrinsic.pdf"
fi

echo "Figures in $FRB_FIGS"
