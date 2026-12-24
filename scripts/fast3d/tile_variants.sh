#!/usr/bin/env bash
# WP-127 on a rented NVIDIA machine (root, Ubuntu): the timings of every variant of tile_variants.jl, the hardware counters of
# some, and whole steps (trapped.jl) of this commit and of the commit of variant `main`.
#
#   curl -fsSL https://raw.githubusercontent.com/SebastianM-C/ParticleMesh.jl/<commit>/scripts/fast3d/tile_variants.sh -o tv.sh
#   bash tv.sh setup <commit>                                  # ~/tv/pm, ~/tv/main: Julia, the checkouts without reports/, ncu
#   setsid nohup bash tv.sh run > ~/tv/run.log 2>&1 &          # results in ~/tv/out; the log ends with ALL DONE
set -e
W=$HOME/tv; mkdir -p "$W/pm" "$W/out"
unset LD_LIBRARY_PATH
export PATH=$HOME/.juliaup/bin:$PATH
find_ncu() {                     # the newest ncu that runs here: the toolkit also brings builds for other processors
    { command -v ncu || true; find / -name ncu -path '*nsight*' -type f 2>/dev/null | sort -rV; } | while read -r f; do
        if "$f" --version > /dev/null 2>&1; then echo "$f"; break; fi
    done
}

setup() {
    nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total --format=csv
    grep RmProfilingAdminOnly /proc/driver/nvidia/params || true         # 0, or 1 and root: ncu can read the counters
    if [ -z "$(find_ncu)" ]; then
        . /etc/os-release
        apt-cache search --names-only '^cuda-nsight-compute-13' | grep -q . || {
            curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb" -o /tmp/k.deb
            dpkg -i /tmp/k.deb; apt-get update -qq; }
        apt-get install -y -qq "$(apt-cache search --names-only '^cuda-nsight-compute-13' | awk '{print $1}' | sort -V | tail -1)" > /dev/null
    fi
    n=$(find_ncu); [ -n "$n" ] || { echo "no ncu that runs here"; exit 1; }
    echo "ncu: $n"; "$n" --version | tail -1
    [ -d "$HOME/.juliaup" ] || curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.13 > /dev/null
    cd "$W/pm"
    if [ ! -d .git ]; then
        git init -q; git remote add origin https://github.com/SebastianM-C/ParticleMesh.jl
        git config extensions.partialClone origin; git sparse-checkout set --no-cone '/*' '!/reports/'
    fi
    git fetch -q --filter=blob:none origin "$1"; git checkout -q "$1"
    git fetch -q --filter=blob:none origin 64759f2aa7d98ce3a2f87b77e9d9d2e729f69726                      # the commit of variant main
    [ -d "$W/main" ] || git worktree add -q --detach "$W/main" 64759f2aa7d98ce3a2f87b77e9d9d2e729f69726
    julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate(); using CUDA; CUDA.versioninfo()'
    julia +1.13 --project="$W/main/scripts" -e 'using Pkg; Pkg.instantiate()'
    echo SETUP DONE
}

run() {
    cd "$W/pm"
    JL=$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))'); NCU=$(find_ncu); V=scripts/fast3d/tile_variants.jl
    timed() {                                            # case, float, partials
        echo "== times $* $(date -u +%T)"; o="$W/out/time-$1-$2-$3"
        timeout 1500 "$JL" --project=scripts -t 8 $V cuda "$1" "$2" "$3" "$o.toml" > "$o.log" 2>&1 || true
        tail -1 "$o.log"
    }
    counted() {
        echo "== counters $* $(date -u +%T)"; o="$W/out/ncu-$1-$2-$3"
        export PROFILE='^(default|main|split|split_one_path|split_spread)$'
        ONLY=$PROFILE timeout 1500 "$NCU" --profile-from-start off --set detailed --section WarpStateStats --section SchedulerStats --clock-control none \
            -f -o "$o" "$JL" --project=scripts -t 8 $V cuda "$1" "$2" "$3" "$o.toml" > "$o.log" 2>&1 || true
        "$NCU" --import "$o.ncu-rep" --csv --page raw > "$o.csv" 2>> "$o.log" || true
        unset PROFILE; tail -1 "$o.log"
        if [ -s "$o.csv" ]; then ls -la "$o.csv"; else echo "NO COUNTERS: see $o.log"; fi
    }
    stepped() {                                          # name, keys: main and this commit, one after the other
        for tree in main pm; do
            echo "== steps $tree $* $(date -u +%T)"; o="$W/out/$tree-$1"
            (cd "$W/$tree" && timeout 1500 "$JL" --project=scripts -t 8 scripts/fast3d/trapped.jl run cuda "$o" "${@:2}") > "$o.log" 2>&1 || true
            tail -1 "$o.log"
        done
    }
    timed 2d 32 0; timed 3d 32 4; timed 3d 32 0; timed 2d 64 4
    counted 2d 32 0; counted 3d 32 4; counted 3d 32 0; counted 2d 64 4
    two=(axes=2 ppl=32 ny=2 at=1200 steps=reference-sort4,reference-sort4-tile8)
    stepped trap3d-f32 steps=reference-sort4,reference-sort4-tile4
    stepped trap3d-f32-p4 partials=4 steps=reference-sort4,reference-sort4-tile4
    stepped trap2d-f32 "${two[@]}"
    stepped trap2d-f64-p4 "${two[@]}" float=64 partials=4
    timed 2d 32 4; timed 3d8 32 0; timed 2d16 32 0
    echo ALL DONE
}
"$@"
