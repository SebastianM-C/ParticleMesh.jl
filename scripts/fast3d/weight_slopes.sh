#!/usr/bin/env bash
# Whole 3D steps of the trapped case with the deposit of PR #707, twice each and in turn: its own gather, the gather axis by axis
# on whole duals, and the gather with weight_slopes.jl's slopes. For a rented NVIDIA machine (root, a fresh Ubuntu with the
# driver): it installs Julia and the checkout below, downloads only, and uploads nothing.
#
#   setsid nohup bash weight_slopes.sh > ~/weight_slopes.log 2>&1 &
#
# About 20 minutes, up to 5 of them for the setup, and at most 40: what is left by then is skipped. The log's last line is
# always `WEIGHT SLOPES DONE`, the one before it the status. Results, small text files: ~/weight-slopes-707/out, summary.txt first.
# Nothing else may use the card meanwhile. Run again, it does only what has no result yet.
# WS_TEST=1 goes through it on the CPU with a tiny plasma.
set -u
BASE=44c6bafbdc063f48c1107953835d1251807a5d8d              # PR #707
COMMIT=39423b92b3fe5b4c9859ace5a716ce50a2d68622            # of weight_slopes.jl
W=$HOME/weight-slopes-707; OUT=$W/out; S=scripts/fast3d; mkdir -p "$W/pm" "$OUT"
END=$(($(date +%s) + 40 * 60)); FAILED=""; ENDED=""
unset LD_LIBRARY_PATH
export PATH=$HOME/.juliaup/bin:$PATH

finish() {
    [ -n "$ENDED" ] || { FAILED="$FAILED interrupted"; pkill -P $$; }
    { echo "commit $BASE with weight_slopes.jl of $COMMIT"; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader 2> /dev/null
      echo; grep -H '^trapped.jl: ' "$OUT"/*.log 2> /dev/null | sed "s#$OUT/##"; } > "$OUT/summary.txt"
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
    git fetch -q --depth 1 --filter=blob:none origin "$BASE" "$COMMIT" && git checkout -q "$BASE" && git checkout -q "$COMMIT" -- $S/weight_slopes.jl || return 1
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
steps() {                                                # name, step, partials, the gathers in turn (own, axes, slopes)
    local gather run file n=0
    for gather in $4; do
        n=$((n + 1)); run=$1-$n-$gather; file="weight_slopes.jl"; [ "$gather" = own ] && file=trapped.jl
        # shellcheck disable=SC2086
        job "$run" "$OUT/$run/result.toml" $S/$file run $BACKEND "$OUT/$run" steps="$2" partials="$3" gather="$gather" deposit=engine plain=1 $CASE
    done
}

BACKEND=cuda CASE=""
[ -n "${WS_TEST:-}" ] && { BACKEND=cpu; CASE="cells=16 ppc=2 at=5 split=5"; }
date -u
setup || { FAILED="setup"; ENDED=1; exit 1; }
JL=$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))')
echo "== setup done $(date -u +%T)"
steps p4 reference-sort4 4 "own axes slopes slopes axes own"
steps p0 reference-sort4 0 "own axes axes own"
steps tile4 reference-sort4-tile4 4 "own slopes slopes own"
ENDED=1; [ -z "$FAILED" ]
