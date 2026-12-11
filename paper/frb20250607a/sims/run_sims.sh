#!/usr/bin/env bash
# Regenerate the FIRES simulation products behind the figures "fig: sims" and "fig: sim intrinsic".
#
#   FRB_OBS=/path/to/spectra2.8k SIM_OUT=sims_out ./run_sims.sh [perbin] [profiles]
#
# Needs FRBop and FIRES importable (FIRES commit 8c09011 was used for the paper; set FIRES_SRC to its src/
# folder if it is not installed) and tomli_w. With no arguments both steps run.
#
# perbin    noiseless profiles for 4 microshot seeds (7-10) of each scenario, 25 radiometer-noise realisations
#           of each measured with the 12-bin rm-evol pipeline -> $SIM_OUT/{thin,screens}/<run>/perbin.json
#           (the copies in ../data/perbin are what the paper used; plot_sim_comparison.py reads those unless
#           FRB_SIMS points elsewhere, e.g. FRB_SIMS=$SIM_OUT)
# profiles  the noiseless display profiles of plot_sim_intrinsic.py -> $SIM_OUT/profiles (FRB_PROFILES) and
#           $SIM_OUT/profiles_tu (FRB_PROFILES_TU)
#
# RM0 is the static RM (relative to the derotation RM, -428.2 rad m^-2) that makes each scenario's mean C2 RM
# match the data; the values below were calibrated for the paper (review_tests calibrate_rm0.py).
# Noise seeds: 3000 + seed (thin), 4000 + seed (thick / uniform).
set -euo pipefail
: "${FRB_OBS:?set FRB_OBS to the data folder}"
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(realpath -m "${SIM_OUT:-sims_out}")
NCPU=${NCPU:-8}
PY=${PY:-python}
export FRB_OBS HERE OUT PY MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -n "${FIRES_SRC:-}" ] && export PYTHONPATH=$FIRES_SRC${PYTHONPATH:+:$PYTHONPATH}
export R_paswing60=1.33 R_subpa30=0.83 R_drm10=3.9 R_paswing60_thick=0.52 R_paswing60_uniform=-0.83
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(perbin profiles)
mkdir -p "$OUT/thin" "$OUT/screens" "$OUT/profiles" "$OUT/profiles_tu"

for step in "${STEPS[@]}"; do
case $step in
perbin)
  { for s in 7 8 9 10; do
      for n in paswing60 subpa30 drm10; do echo "thin $n $s"; done
      for scr in thick uniform; do echo "$scr paswing60 $s"; done
    done; } |
  xargs -P "$NCPU" -L 1 bash -c '
    if [ $0 = thin ]; then v=R_$1; d=$OUT/thin/$1_s$2
      RM0=${!v} "$PY" "$HERE/gen_noiseless.py" $1 $2 "$OUT/thin" > "$d.gen.log" 2>&1
      "$PY" "$HERE/perbin_trials.py" "$d" $((3000 + $2))
    else v=R_$1_$0; d=$OUT/screens/$1_$0_s$2
      RM0=${!v} "$PY" "$HERE/gen_screen.py" $1 $0 $2 "$OUT/screens" > "$d.gen.log" 2>&1
      "$PY" "$HERE/perbin_trials.py" "$d" $((4000 + $2))
    fi'
  ;;
profiles)
  printf "%s\n" "thin paswing60 22" "thin subpa30 23" "thin drm10 26" "thick paswing60 22" "uniform paswing60 22" |
  xargs -P "$NCPU" -L 1 bash -c '
    if [ $0 = thin ]; then v=R_$1
      RM0=${!v} "$PY" "$HERE/gen_noiseless.py" $1 $2 "$OUT/profiles" > "$OUT/profiles/$1_s$2.gen.log" 2>&1
    else v=R_$1_$0
      RM0=${!v} "$PY" "$HERE/gen_screen.py" $1 $0 $2 "$OUT/profiles_tu" > "$OUT/profiles_tu/$1_$0_s$2.gen.log" 2>&1
    fi; echo "profile $0 $1 $2 done"'
  ;;
*) echo "unknown step $step (perbin, profiles)" >&2; exit 1 ;;
esac
done
echo "Simulation products in $OUT"
