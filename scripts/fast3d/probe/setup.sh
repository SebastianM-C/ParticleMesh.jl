# On a rented GPU machine: Julia, the engine of pull request #695 at the commit the probes were written for, and the
# probe files of commit $1 in /w/in; then start run.sh. Logs in /w/setup.log and /w/out.
set -e
P=$1; E=7052498
mkdir -p /w/in /w/out /w/pm; cd /w
unset LD_LIBRARY_PATH
curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.13 >/dev/null
export PATH=$HOME/.juliaup/bin:$PATH
for x in "pm $E" "probes $P"; do
    set -- $x; mkdir -p /w/$1; cd /w/$1; git init -q; git remote add origin https://github.com/SebastianM-C/ParticleMesh.jl
    git fetch -q --depth 1 origin $(test $1 = pm && echo claude/project-thread-kbs1wu || echo $2)
    git checkout -q FETCH_HEAD
done
echo cloned; date -u
cd /w/pm; git fetch -q --depth 20 origin claude/project-thread-kbs1wu; git checkout -q $E
JULIA_NUM_PRECOMPILE_TASKS=12 julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate(); using CUDA; CUDA.versioninfo()'
date -u
d=/w/probes/scripts/fast3d/probe; cp $d/server.jl $d/run.sh /w/
for n in 01 02 03 04 05 07 08 10 11 12 13 14; do cp $d/$n-*.jl /w/in/; done
setsid nohup bash /w/run.sh >/dev/null 2>&1 &
echo SETUP DONE
