export PATH=$HOME/.juliaup/bin:$PATH
cd /workspace
while pgrep -f '[s]etup.sh' > /dev/null; do sleep 5; done
grep -q SETUP-DONE /workspace/setup.log || { echo SETUP-FAILED > /workspace/run2.done; exit 1; }
cd /workspace/ParticleMesh.jl
git pull -q
git log --oneline | head -1
J="env -u LD_LIBRARY_PATH julia +1.13 -t 8 --project=scripts"
JC="env -u LD_LIBRARY_PATH julia +1.13 -t 4 --project=scripts"
( $JC scripts/deposition/check.jl > /workspace/check.log 2>&1; echo CHECK-EXIT $? >> /workspace/check.log ) &
O="patch in registers,tiles S = 4,tiles S = 2,tiles S = 1,engine sort"
PM_BENCH_ONLY="$O" $J scripts/deposition/bench3d.jl cuda 64x64x64 8 f32,f64,d32 > /workspace/b3-64.log 2>&1; echo EXIT $? >> /workspace/b3-64.log
PM_BENCH_ONLY="$O" PM_BENCH_MAX_GIB=6 $J scripts/deposition/bench3d.jl cuda 96x96x96 8 d32 > /workspace/b3-96.log 2>&1; echo EXIT $? >> /workspace/b3-96.log
PM_BENCH_ONLY="$O" PM_BENCH_MAX_GIB=4 $J scripts/deposition/bench3d.jl cuda 128x128x128 8 f32,f64 > /workspace/b3-128.log 2>&1; echo EXIT $? >> /workspace/b3-128.log
PM_BENCH_ONLY="engine sort" $J scripts/deposition/bench2d.jl cuda S,M,L f32 > /workspace/b2.log 2>&1; echo EXIT $? >> /workspace/b2.log
PM_BENCH_ONLY="engine sort" PM_BENCH_REPS=5 $J scripts/deposition/bench3d.jl cuda 192x192x192 8 f32 > /workspace/b3-192.log 2>&1; echo EXIT $? >> /workspace/b3-192.log
wait
echo ALL-DONE > /workspace/run2.done
