# The runs with the focus's bound at 140, in the trimmed case (/w/pm3 at the commit $1): opt from the optimum under the old bound and from two random starts, carrier phases, check.
export PATH=$HOME/.juliaup/bin:$PATH; export JULIA_NUM_PRECOMPILE_TASKS=14
git clone -q --single-branch --depth 5 -b claude/project-thread-7t3jtl https://github.com/SebastianM-C/ParticleMesh.jl /w/pm3
cd /w/pm3 && git checkout -q "$1" && env -u LD_LIBRARY_PATH julia +1.13 --project=scripts -e 'using Pkg; Pkg.instantiate()'
sed 's#cd /w/pm;#cd /w/pm3;#' /w/run.sh > /w/run3.sh
D=/w/pm3/scripts/runs/wp118-pulse3d-quality-f140
P="objective=quality free=focus,z12,gdd,tod focus_hi=140 gdd=-12:30 tod=-90:30 wait=36 tail=1e-3 length_wavelengths=18"
X1=110,0,0,0,0,0,0,0,0,-0.1,0,0,21.58,-73.15
X2=130,0,0,0,0,0,0,0,0,0,0,0,12,-18
bash /w/run3.sh f140 opt $D $P starts= "from=$X1;$X2"
bash /w/run3.sh f140-spectra spectra $D phases=4
bash /w/run3.sh f140-r opt $D $P starts=r1,r2 "from=$X1;$X2"
bash /w/run3.sh f140-spectra2 spectra $D phases=4
bash /w/run3.sh f140-check check $D
echo "CHAIN DONE $(date -u +%T)" > /w/chain4.log
