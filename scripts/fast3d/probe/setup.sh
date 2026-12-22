# On a rented GPU machine: Julia, the engine of pull request #695 at the commit the probes were written for, and the
# probe files of commit $1 in /w/in; then start run.sh. Without reports/, which is most of the download.
set -e
P=$1; E=7052498dcc74c68832161a1afcddc7a38b9bd60e
mkdir -p /w/in /w/out; cd /w
unset LD_LIBRARY_PATH
[ -d $HOME/.juliaup ] || curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.13 >/dev/null
export PATH=$HOME/.juliaup/bin:$PATH
get() {
    rm -rf /w/$1; mkdir -p /w/$1; cd /w/$1; git init -q; git remote add origin https://github.com/SebastianM-C/ParticleMesh.jl
    git config extensions.partialClone origin; git sparse-checkout set --no-cone '/*' '!/reports/'
    git fetch -q --depth 1 --filter=blob:none origin $2; git checkout -q FETCH_HEAD
}
get pm $E; get probes $P
echo cloned; date -u
cd /w/pm
JULIA_NUM_PRECOMPILE_TASKS=12 julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate(); using CUDA; CUDA.versioninfo()'
date -u
d=/w/probes/scripts/fast3d/probe; cp $d/server.jl $d/run.sh /w/
for n in 01 02 03 04 05 07 08 10 11 12 13 13b 14; do cp $d/$n-*.jl /w/in/; done
setsid nohup bash /w/run.sh >/dev/null 2>&1 &
echo SETUP DONE
