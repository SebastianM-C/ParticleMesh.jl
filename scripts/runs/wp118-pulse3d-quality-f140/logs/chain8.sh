export PATH=$HOME/.juliaup/bin:$PATH; unset LD_LIBRARY_PATH; cd /w/pm3; R=/w/pm3/scripts/runs
julia +1.13 --project=scripts -t 2 /w/phases.jl $R/wp118-pulse3d-dopant-f140 phases-x1 -91 > /w/phases-dopant.log 2>&1
while ! grep -q '^start x2:' /w/f140-x2.log && [ "$(date -u +%H%M)" -lt 0401 ]; do sleep 2; done
if ! grep -q '^start x2:' /w/f140-x2.log; then kill $(cat /w/chain6.pid); kill $(cat /w/x2run.pid); kill $(cat /w/x2.pid); sleep 3; fi
julia +1.13 --project=scripts -t 2 /w/phases.jl $R/wp118-pulse3d-quality-f140 phases-x2 -25 > /w/phases-x2.log 2>&1
echo done > /w/chain8.log
