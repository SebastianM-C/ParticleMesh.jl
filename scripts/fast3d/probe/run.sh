export PATH=$HOME/.juliaup/bin:$PATH; unset LD_LIBRARY_PATH
mkdir -p /w/out; cd /w/pm
julia +1.13 --project=scripts -t 8 /w/server.jl > /w/server.log 2>&1
