# Nsight Compute over 16-ncu.jl: /w/prof/deposits.ncu-rep and its counters as /w/prof/deposits.csv
export PATH=$HOME/.juliaup/bin:$PATH; unset LD_LIBRARY_PATH
mkdir -p /w/defs /w/prof; cp /w/in/*.jl /w/defs/; rm -f /w/defs/03-* /w/defs/15-* /w/defs/16-*
sed -i '/^for (S, st, p) in/,$d' /w/defs/14-stale.jl
cd /w/pm
J=$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))')
timeout 900 ncu --profile-from-start off --set detailed --section WarpStateStats --section SchedulerStats --clock-control none -f -o /w/prof/deposits \
    $J --project=scripts -t 8 $1 > /w/prof/ncu.log 2>&1
ncu --import /w/prof/deposits.ncu-rep --csv --page raw > /w/prof/deposits.csv 2>> /w/prof/ncu.log
echo NCU DONE >> /w/prof/ncu.log
