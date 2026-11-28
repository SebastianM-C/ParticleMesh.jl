#!/usr/bin/env bash
# Smilei on 4 OpenMP threads; the end and the wall time go to container.txt.
set -u
cd "$(dirname "$0")"
start=$(date +%s)
OMP_NUM_THREADS=${THREADS:-4} ${SMILEI:-smilei} namelist.py > smilei.log 2>&1
st=$?
echo "# end: exit $st, $(( $(date +%s) - start )) s" > container.txt
exit $st
