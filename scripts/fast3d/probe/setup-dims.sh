# On a rented GPU machine: Julia, the engine with the zero-weight electrons skipped (WP-120's branch) and 20-dims.jl of
# commit $1, then every case in turn; logs in /w/out, the last line of /w/setup.log is ALL DONE.
P=$1; E=ceac782b2b1e1c260375e228d4e2a3a452acb47b
mkdir -p /w/out; cd /w
unset LD_LIBRARY_PATH
[ -d $HOME/.juliaup ] || curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.13 >/dev/null
export PATH=$HOME/.juliaup/bin:$PATH
get() {
    rm -rf /w/$1; mkdir -p /w/$1; cd /w/$1; git init -q; git remote add origin https://github.com/SebastianM-C/ParticleMesh.jl
    git config extensions.partialClone origin; git sparse-checkout set --no-cone '/*' '!/reports/'
    git fetch -q --depth 1 --filter=blob:none origin $2; git checkout -q FETCH_HEAD
}
get pm $E; get probes $P
cd /w/pm
JULIA_NUM_PRECOMPILE_TASKS=12 julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate()'
date -u
for c in "trapped2d 32 0" "trapped2d 64 4" "2d16 32 0" "2d16 64 4" "3d8 32 0" "trapped2d 64 0" "trapped2d 32 4" "2d16 32 4" "3d8 32 4" "2d4 32 0"; do
    set -- $c
    timeout 900 julia +1.13 --project=scripts -t 8 /w/probes/scripts/fast3d/probe/20-dims.jl cuda /w/pm $1 $2 $3 > /w/out/$1-f$2-p$3.log 2>&1
    echo "$c exit $?"; date -u
done
for c in "32 0" "64 4"; do
    set -- $c
    timeout 900 julia +1.13 --project=scripts -t 8 scripts/fast3d/trapped.jl run cuda /w/out/split-f$1-p$2 axes=2 ppl=32 ny=2 at=1200 float=$1 partials=$2 steps=reference-sort4 > /w/out/split-f$1-p$2.log 2>&1
    echo "split $c exit $?"; date -u
done
echo ALL DONE
