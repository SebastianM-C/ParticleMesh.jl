# After the dopant-only start x1 ends (or at $1 UTC): stop chain5 by its process ids, then finish start x2 of the plasma-counting run, then spectra of both.
export PATH=$HOME/.juliaup/bin:$PATH
while ! grep -q '^start x1:' /w/dopant.log && [ "$(date -u +%H%M)" -lt "$1" ]; do sleep 2; done
C=$(cat /w/chain5.pid); R=$(ps -o pid= --ppid $C | tr -d ' '); J=$(ps -o pid= --ppid $R | tr -d ' ')
kill $C; kill $R; kill $J; sleep 3
R3=/w/pm3/scripts/runs
[ -f $R3/wp118-pulse3d-dopant-f140/x1/result.json ] && bash /w/run3.sh dopant-spectra spectra $R3/wp118-pulse3d-dopant-f140 phases=4
P="objective=quality free=focus,z12,gdd,tod focus_hi=140 gdd=-12:30 tod=-90:30 wait=36 tail=1e-3 length_wavelengths=18"
X1=110,0,0,0,0,0,0,0,0,-0.1,0,0,21.58,-73.15
X2=130,0,0,0,0,0,0,0,0,0,0,0,12,-18
bash /w/run3.sh f140-x2 opt $R3/wp118-pulse3d-quality-f140 $P starts= "from=$X1;$X2"
bash /w/run3.sh f140-spectra2 spectra $R3/wp118-pulse3d-quality-f140 phases=4
echo "CHAIN DONE $(date -u +%T)" > /w/chain6.log
