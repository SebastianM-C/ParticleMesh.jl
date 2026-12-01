#!/bin/sh
# WP-104: the 2D pulse-shape check over the rate law and the particle counts, on one GPU.
# sh study.sh time   -> the timing run only;  sh study.sh all -> the whole study (skips finished runs)
set -e
export PATH=$HOME/.juliaup/bin:$PATH JULIA_NUM_THREADS=8
cd /workspace/pm
D=scripts/runs/optim-pulse2d-opt-4080
chk() { env -u LD_LIBRARY_PATH julia +1.13 --project=scripts scripts/optim/pulse2d_opt.jl check $D backend=cuda "$@"; }
chk points=best power=7 grad=0 law=tong-lin ppc=2 ion_ppc=1
[ "$1" = time ] && { echo STUDY-TIME-DONE; exit 0; }
for c in "2 1" "4 2" "8 4"; do
  set -- $c
  chk points=best,reference power=7 grad=1 law=tong-lin ppc=$1 ion_ppc=$2
  chk points=best,reference power=10 grad=2 law=tong-lin ppc=$1 ion_ppc=$2
  [ "$1" = 2 ] && chk points=reference power=7 grad=0 law=adk ppc=2 ion_ppc=1
  [ "$1" = 2 ] || chk points=best,reference power=7 grad=0 law=adk ppc=$1 ion_ppc=$2
done
echo STUDY-ALL-DONE
