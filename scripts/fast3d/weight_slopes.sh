#!/usr/bin/env bash
# Whole 3D steps of the trapped case with today's kernels and with weight_slopes.jl's, twice each and in turn, on a rented NVIDIA
# machine (root, a fresh Ubuntu with the driver). It installs Julia and the checkout below, downloads only, and uploads nothing.
#
#   setsid nohup bash weight_slopes.sh > ~/weight_slopes.log 2>&1 &
#
# About 20 minutes, a quarter of them for the setup, and at most 45: what is left by then is skipped. The log's last line is
# always `WEIGHT SLOPES DONE`, the one before it the status. Results, small text files: ~/weight-slopes/out, summary.txt first.
# Nothing else may use the card meanwhile. Run again, it does only what has no result yet.
# WS_TEST=1 goes through it on the CPU with a tiny plasma.
set -u
COMMIT=195a16702f9e2745aae2affe90e79146d70c506a
W=$HOME/weight-slopes; OUT=$W/out; S=scripts/fast3d; mkdir -p "$W/pm" "$OUT"
END=$(($(date +%s) + 45 * 60)); FAILED=""; ENDED=""
unset LD_LIBRARY_PATH
export PATH=$HOME/.juliaup/bin:$PATH

finish() {
    [ -n "$ENDED" ] || { FAILED="$FAILED interrupted"; pkill -P $$; }
    { echo "commit $COMMIT"; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader 2> /dev/null
      echo; grep -H '^trapped.jl: ' "$OUT"/*.log 2> /dev/null | sed "s#$OUT/##"
      for f in "$OUT"/kernels-*.toml; do [ -f "$f" ] && { echo; echo "${f##*/}"; cat "$f"; }; done; } > "$OUT/summary.txt"
    cat "$OUT/summary.txt"
    echo "status: ${FAILED:-ok}"
    echo "WEIGHT SLOPES DONE"
}
trap finish EXIT

setup() {
    command -v git > /dev/null && command -v curl > /dev/null || { apt-get update -qq && apt-get install -y -qq git curl ca-certificates > /dev/null; } || return 1
    command -v juliaup > /dev/null || curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.13 > /dev/null || return 1
    julia +1.13 --version || juliaup add 1.13 || return 1
    cd "$W/pm" || return 1
    if [ ! -d .git ]; then
        git init -q; git remote add origin https://github.com/SebastianM-C/ParticleMesh.jl
        git config extensions.partialClone origin; git sparse-checkout set --no-cone '/*' '!/reports/'
    fi
    git fetch -q --depth 1 --filter=blob:none origin "$COMMIT" && git checkout -q "$COMMIT" || return 1
    timeout 1500 julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate()' > "$OUT/setup.log" 2>&1 || { tail -5 "$OUT/setup.log"; return 1; }
}

job() {                                                  # name, the file it leaves, the script and its arguments
    local name=$1 result=$2 left=$((END - $(date +%s))); shift 2
    [ -s "$result" ] && { echo "== $name: there already"; return; }
    [ $left -gt 120 ] || { echo "== $name: skipped, out of time"; FAILED="$FAILED $name:skipped"; return; }
    echo "== $name $(date -u +%T), other processes on the card: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | wc -l)"
    timeout $((left < 600 ? left : 600)) "$JL" --project=scripts -t 8 "$@" > "$OUT/$name.log" 2>&1
    local code=$?
    nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2> /dev/null
    if [ $code -eq 0 ] && [ -s "$result" ]; then grep '^trapped.jl: ' "$OUT/$name.log"; else FAILED="$FAILED $name:exit$code"; tail -5 "$OUT/$name.log" | cut -c1-500; fi
}
steps() {                                                # name, weight_slopes.jl's own key, keys: today's kernels and the slopes, twice in turn
    local run file
    for run in main-1 slopes-1 slopes-2 main-2; do
        file=trapped.jl; [ "${run%-*}" = slopes ] && file=weight_slopes.jl
        # shellcheck disable=SC2086
        job "$run-$1" "$OUT/$run-$1/result.toml" $S/$file run "$BACKEND" "$OUT/$run-$1" steps=reference-sort4 $([ "${run%-*}" = slopes ] && echo "$2") $CASE "${@:3}"
    done
}

BACKEND=cuda CASE="" KERNELS=""
[ -n "${WS_TEST:-}" ] && { BACKEND=cpu; CASE="cells=16 ppc=2 at=5 split=5"; KERNELS="at=3 small=1 repeats=3"; }
date -u
setup || { FAILED="setup"; ENDED=1; exit 1; }
JL=$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))')
echo "== setup done $(date -u +%T)"
steps p4 "" partials=4
steps p0 plain=1 partials=0                              # plain numbers: only the sums axis by axis change
# shellcheck disable=SC2086
for P in 4 0; do job "kernels-p$P" "$OUT/kernels-p$P.toml" $S/weight_slopes.jl kernels $BACKEND "$OUT/kernels-p$P.toml" partials=$P $KERNELS; done
ENDED=1; [ -z "$FAILED" ]
