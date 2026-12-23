# The focus's bound at 140 with the dopant's electrons alone as the objective (/w/pm3 at the commit $1): opt from the best such points of the plasma-counting run, carrier phases.
export PATH=$HOME/.juliaup/bin:$PATH
cd /w/pm3 && git fetch -q --depth 3 origin claude/project-thread-7t3jtl && git checkout -q "$1" || exit 1
setsid nohup env -u LD_LIBRARY_PATH julia +1.13 --project=scripts -t 2 /w/converge.jl > /w/converge.log 2>&1 &
D=/w/pm3/scripts/runs/wp118-pulse3d-dopant-f140
P="objective=quality_born free=focus,z12,gdd,tod focus_hi=140 gdd=-12:30 tod=-90:30 wait=36 tail=1e-3 length_wavelengths=18"
X1=140,0,0,0,0,0,0,0,0,-0.0412,0,0,20.69,-74.94
X2=130,0,0,0,0,0,0,0,0,0,0,0,12,-18
bash /w/run3.sh dopant opt $D $P starts= "from=$X1;$X2"
bash /w/run3.sh dopant-spectra spectra $D phases=4
echo "CHAIN DONE $(date -u +%T)" > /w/chain5.log
