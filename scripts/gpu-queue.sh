#!/usr/bin/env bash
# gpu-run: one queue and one lock for this machine's GPU, shared by every job and every session.
# Install a copy outside any worktree, so that every job runs the same queue whatever its commit:
#   install -D -m 755 scripts/gpu-queue.sh ~/gpu-queue/gpu-run
# A test suite taken through the queue holds the card for its CPU testsets too; run it with
# PM_GPU_HOLD="~/gpu-queue/gpu-run --hold -t <tag>" instead, outside the queue, and its gpu.jl
# waits for its turn (lib/ParticleMeshCore/test/gpu_switch.jl).
#
#   gpu-run [-p PRIO] [-t TAG] [-l LOG] [-C DIR] [-w SECS] [-d] [--prep PREP] -- CMD [ARGS...]
#       Wait for the GPU in priority order, run CMD holding it, release it when CMD ends.
#       --prep runs the shell command PREP first, in DIR and into LOG, before the job takes its
#       place in the queue, so it overlaps whatever holds the GPU: Pkg.instantiate and
#       precompilation, a git checkout. PREP must not touch the GPU (no CUDA context). If it fails,
#       CMD does not run and the job finishes with PREP's exit code.
#       PRIO 0..9, lower runs first, default 5; equal priorities run in submission order.
#       Output goes to LOG (default ~/gpu-queue/logs/TAG-<time>.log), which starts with
#       "# gpu-run <time> ..." and ends with "# gpu-run finished: exit N after Ss; waited Ws; log: LOG"
#       (with "prep Ps;" before "log:" when there was a --prep).
#       -d detaches (setsid nohup) and prints the log path: the form to use over ssh.
#       -w gives up after SECS of waiting with exit 75 ("lock wait exceeded"); default: wait forever.
#       CMD runs in a process group of its own, which a stop ends: TERM, then KILL after
#       GPU_QUEUE_GRACE seconds (default 30). --timeout SECS stops it once it has held the GPU for
#       SECS (default GPU_QUEUE_TIMEOUT, 0: never). --stall SECS stops it once, for SECS, the GPU has
#       been at 0 %, its process group has used under 1 % of a core and LOG has not grown (default
#       GPU_QUEUE_STALL, 1800; 0: never): a job hung in a blocking wait shows that, a compiling one
#       does not, and one that spins while hung (busy-polling MPI or CUDA) is caught only by its
#       --timeout. A stopped job finishes with exit 124, and LOG and the history line say why.
#       --share GB lets CMD run beside other --share jobs while their GB, summed, stay within
#       GPU_QUEUE_SHARE_GB (default: the card's memory less 4 GB; with neither, it runs alone); GB is CMD's peak GPU memory, which
#       it must keep to. For jobs whose time is not a result (tests, gradient checks, optimizations,
#       production runs); timing, ncu and nsys runs keep the default, the card to themselves. Jobs
#       still start in queue order: a --share job at the head joins the running --share jobs if its
#       GB fit, and a job without --share at the head waits until they have all finished.
#       CMD sees GPU_QUEUE_JOB (its job id) and GPU_QUEUE_HOLDING=1. A container it starts sits
#       outside its process group: start it with `podman run --init --label gpu-run.job=$GPU_QUEUE_JOB`,
#       and a stop also stops the containers with that label.
#   gpu-run --fill
#       If nothing holds the GPU, waits for it or prepares for it, take the first file of the
#       backlog (~/gpu-queue/backlog/, sorted by name; each file a bash script, taken once into
#       backlog/taken/) and submit it detached at priority 9, tag fill-<file>, in $HOME, with a
#       timeout of GPU_QUEUE_FILL_TIMEOUT (default 1800 s), so a real job waits at most that long
#       behind it, in a clean environment (HOME, PATH, USER, LANG and the GPU_QUEUE_* and
#       PM_GPU_LOCK settings only). Every finished job, and every failed --prep, calls this, so the backlog keeps the card busy whenever the
#       queue runs dry; call it by hand after adding to the backlog of an idle queue.
#   gpu-run --hold [-p PRIO] [-t TAG] [--share GB]
#       For a process that needs the GPU only in its last part (a test suite's gpu.jl): wait in the
#       queue, print "granted" on stdout, keep the GPU until stdin closes (the caller exits).
#       Inside a job that already holds the GPU (GPU_QUEUE_HOLDING=1) it answers "granted" at once.
#   gpu-run --pid PID [-p PRIO] [-t TAG]
#       Book the GPU for a job that is already running outside the queue, until PID exits.
#   gpu-run --status        the jobs holding the GPU, waiting jobs in order, jobs in their PREP, nvidia-smi, the last finished jobs
#   gpu-run --cancel TAG    withdraw a waiting or preparing job (a running one is not touched)
#
# After every job, an executable ~/gpu-queue/notify, if there is one, gets the job's history line as
# its argument, for a push notification; it stays outside the repository with its address.
#
# The lock is flock on PM_GPU_LOCK (default /tmp/particlemesh-gpu.lock), the same file as the
# repository's scripts/gpu-lock.sh, so jobs started through either never share the card, except
# --share jobs with each other: they take the lock shared, every other job takes it exclusive.
# A waiting job polls every GPU_QUEUE_POLL seconds (default 2): the card is idle at most that long
# between two queued jobs.
set -uo pipefail
Q="${GPU_QUEUE_DIR:-$HOME/gpu-queue}"
LOCK="${PM_GPU_LOCK:-/tmp/particlemesh-gpu.lock}"
POLL="${GPU_QUEUE_POLL:-2}"
GRACE="${GPU_QUEUE_GRACE:-30}"
STALL_EVERY="${GPU_QUEUE_STALL_EVERY:-60}"
UTIL_CMD="${GPU_QUEUE_UTIL_CMD:-nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits}"
mkdir -p "$Q/tickets" "$Q/logs" "$Q/prep" "$Q/backlog" "$Q/running"
HIST="$Q/history.log"

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
pstart() { [ -r "/proc/$1/stat" ] && sed 's/^.*) //' "/proc/$1/stat" | awk '{print $20}'; }
alive() { [ -n "$1" ] && [ -n "$2" ] && [ "$(pstart "$1")" = "$2" ]; }
field() { sed -n "s/^$2=//p" "$1" 2>/dev/null | head -n1; }

# The first live ticket in order; tickets whose process is gone are removed.
head_ticket() {
  local t
  for t in $(ls "$Q/tickets" 2>/dev/null | sort); do
    if alive "$(field "$Q/tickets/$t" pid)" "$(field "$Q/tickets/$t" start)"; then echo "$t"; return; fi
    rm -f "$Q/tickets/$t"
  done
}

# The jobs holding the GPU, one file each in running/; files of jobs that are gone are removed.
running_jobs() {
  local t
  for t in $(ls "$Q/running" 2>/dev/null | sort); do
    if alive "$(field "$Q/running/$t" pid)" "$(field "$Q/running/$t" start)"; then echo "$t"; else rm -f "$Q/running/$t"; fi
  done
}

# GB of GPU memory that --share jobs may take together.
share_budget() {
  local m
  [ -n "${GPU_QUEUE_SHARE_GB:-}" ] && { echo "$GPU_QUEUE_SHARE_GB"; return; }
  m=$(timeout -k 2 10 nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc 0-9)
  [ -n "$m" ] && echo $(( m / 1024 - 4 ))
}

# Whether this job may take the GPU now, its ticket being at the head of the queue.
admit() {
  local t used=0 budget
  [ "$share" -gt 0 ] && budget=$(share_budget)
  # Without a budget (no card to read it from) a --share job takes the GPU alone, like any other.
  if [ "$share" -eq 0 ] || [ -z "$budget" ]; then flock -n -x 9; return; fi
  for t in $(running_jobs); do
    [ "$(field "$Q/running/$t" share)" -gt 0 ] 2>/dev/null || return 1
    used=$(( used + $(field "$Q/running/$t" share) ))
  done
  [ $(( used + share )) -le "$budget" ] && flock -n -s 9
}

# CPU time, in clock ticks, of every process in process group $1.
group_cpu() {
  cat /proc/[0-9]*/stat 2>/dev/null | awk -v g="$1" '{sub(/^.*\) /, ""); if ($3 == g) s += $12 + $13} END {print s + 0}'
}

# The GPU's utilization in percent; 0 when it cannot be read.
gpu_util() {
  local u; u=$(timeout -k 2 10 bash -c "$UTIL_CMD" 2>/dev/null | head -n1 | tr -dc 0-9)
  echo "${u:-0}"
}

# Stop process $1 and, when it leads one (it does once its setsid has run), its process group.
stop_child() {
  local c="$1" g target i
  g=$(sed 's/^.*) //' "/proc/$c/stat" 2>/dev/null | awk '{print $3}')
  target="$c"; [ "$g" = "$c" ] && target="-$c"
  kill -TERM -- "$target" 2>/dev/null
  if command -v podman >/dev/null; then
    podman ps -q --filter "label=gpu-run.job=$me" 2>/dev/null | xargs -r podman stop -t "$GRACE" >/dev/null 2>&1 &
  fi
  for ((i = 0; i < GRACE; i++)); do kill -0 -- "$target" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "$target" 2>/dev/null
  wait
}

# Run the job's process $1 to its end, stopping it on --timeout or --stall; returns its exit code,
# or 124 when it was stopped, with the reason in $stopped.
supervise() {
  local c="$1" t t0 act chk=0 sz lsz=-1 cpu lcpu=-1 why=""
  t0=$(date +%s); act=$t0
  while kill -0 "$c" 2>/dev/null; do
    sleep 0.5
    t=$(date +%s)
    if [ "$tmo" -gt 0 ] && [ $((t - t0)) -ge "$tmo" ]; then
      why="timeout: it held the GPU for ${tmo}s"; break
    fi
    if [ "$stall" -gt 0 ] && [ $((t - chk)) -ge "$STALL_EVERY" ]; then
      sz=$(stat -c %s "$log" 2>/dev/null || echo 0)
      cpu=$(group_cpu "$c")
      # Under 1 % of a core since the last check counts as idle: about one clock tick per second.
      if [ "$sz" != "$lsz" ] || [ $((cpu - lcpu)) -gt $((t - chk)) ] || [ "$(gpu_util)" -gt 0 ]; then act=$t; fi
      lsz=$sz; lcpu=$cpu; chk=$t
      if [ $((t - act)) -ge "$stall" ]; then
        why="stall: no GPU use, no CPU use and no output for $((t - act))s"; break
      fi
    fi
  done
  if [ -n "$why" ]; then
    stopped="${why%%:*}"
    echo "# gpu-run $(now) $why; stopping it"
    stop_child "$c"
    wait "$c" 2>/dev/null
    return 124
  fi
  wait "$c"
}

fill() {
  local b="$Q/backlog" f t g
  f=$(find "$b" -maxdepth 1 -type f -printf '%f\n' 2>/dev/null | sort | head -n1)
  [ -n "$f" ] || return 0
  case "${GPU_QUEUE_FILL_TIMEOUT:-1800}" in ''|*[!0-9]*) return 0 ;; esac
  [ -z "$(head_ticket)" ] || return 0
  [ -z "$(running_jobs)" ] || return 0
  for t in $(ls "$Q/prep" 2>/dev/null); do
    alive "$(field "$Q/prep/$t" pid)" "$(field "$Q/prep/$t" start)" && return 0
  done
  # The lock may be held outside the queue (scripts/gpu-lock.sh); a test of it settles that.
  ( exec 8>>"$LOCK"; flock -n 8 ) || return 0
  mkdir -p "$b/taken"
  g="$b/taken/$f-$(date -u +%Y%m%dT%H%M%SZ)"
  mv "$b/$f" "$g" 2>/dev/null || return 0    # rename is atomic: two fills never take the same file
  # A clean environment, so a backlog job does not inherit the last job's (PM_GPU_HOLD among it).
  local keep=() v
  for v in $(compgen -e); do
    case "$v" in GPU_QUEUE_JOB | GPU_QUEUE_HOLDING) ;; GPU_QUEUE_* | PM_GPU_LOCK) keep+=("$v=${!v}") ;; esac
  done
  env -i HOME="$HOME" PATH="$PATH" USER="${USER:-}" LOGNAME="${LOGNAME:-}" LANG="${LANG:-C.UTF-8}" "${keep[@]}" \
    "$0" -d -p 9 -t "fill-$f" -C "$HOME" --timeout "${GPU_QUEUE_FILL_TIMEOUT:-1800}" -- bash "$g" >/dev/null 2>&1
}

# Record a finished job in the history and pass the line to the notify hook, if any.
record() {
  echo "$1" >>"$HIST"
  [ -x "$Q/notify" ] && ( setsid "$Q/notify" "$1" </dev/null >/dev/null 2>&1 & )
  return 0
}

status() {
  local t
  echo "== GPU queue on $(hostname -s) at $(now) (lock $LOCK)"
  local r; r=$(running_jobs)
  if [ -n "$r" ]; then
    for t in $r; do
      echo "running: tag=$(field "$Q/running/$t" tag) since=$(field "$Q/running/$t" since) prio=$(field "$Q/running/$t" prio)$( [ "$(field "$Q/running/$t" share)" -gt 0 ] 2>/dev/null && echo " share=$(field "$Q/running/$t" share)GB")"
      echo "         cmd=$(field "$Q/running/$t" cmd)"
      echo "         log=$(field "$Q/running/$t" log)"
    done
  else
    echo "running: nothing through the queue"
    # flock(1) records its own short-lived pid in /proc/locks, so only the inode says who is locked.
    local ino; ino=$(stat -c %i "$LOCK" 2>/dev/null)
    if [ -n "$ino" ] && awk -v i=":$ino\$" '$2 == "FLOCK" && $6 ~ i {f = 1} END {exit !f}' /proc/locks; then
      echo "         but the lock is held outside the queue (scripts/gpu-lock.sh or a job started by hand)"
    fi
  fi
  echo "waiting, in the order they will run:"
  local t n=0
  for t in $(ls "$Q/tickets" 2>/dev/null | sort); do
    alive "$(field "$Q/tickets/$t" pid)" "$(field "$Q/tickets/$t" start)" || { rm -f "$Q/tickets/$t"; continue; }
    n=$((n + 1))
    echo "  $n. tag=$(field "$Q/tickets/$t" tag) prio=${t%%-*} since=$(field "$Q/tickets/$t" submitted) mode=$(field "$Q/tickets/$t" mode) share=$(field "$Q/tickets/$t" share)GB"
    echo "     cmd=$(field "$Q/tickets/$t" cmd)"
  done
  [ "$n" -eq 0 ] && echo "  (none)"
  n=0
  for t in $(ls "$Q/prep" 2>/dev/null | sort); do
    alive "$(field "$Q/prep/$t" pid)" "$(field "$Q/prep/$t" start)" || { rm -f "$Q/prep/$t"; continue; }
    [ "$n" -eq 0 ] && echo "preparing, not yet queued:"
    n=$((n + 1))
    echo "  tag=$(field "$Q/prep/$t" tag) prio=$(field "$Q/prep/$t" prio) since=$(field "$Q/prep/$t" since)"
    echo "     prep=$(field "$Q/prep/$t" prep)"
  done
  if command -v nvidia-smi >/dev/null; then
    echo "nvidia-smi:"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader | sed 's/^/  /'
    nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader | sed 's/^/  app: /'
  fi
  n=$(find "$Q/backlog" -maxdepth 1 -type f 2>/dev/null | wc -l)
  echo "backlog, run when the queue is empty: $n job(s)$( [ "$n" -gt 0 ] && echo ", next $(find "$Q/backlog" -maxdepth 1 -type f -printf '%f\n' | sort | head -n1)")"
  echo "last finished:"
  tail -n 5 "$HIST" 2>/dev/null | sed 's/^/  /'
}

mode=run prio=5 tag="" log="" dir="" wait=0 detach=0 target="" prep="" share=0
tmo="${GPU_QUEUE_TIMEOUT:-0}" stall="${GPU_QUEUE_STALL:-1800}" stopped=""
while [ $# -gt 0 ]; do
  case "$1" in
    --status) status; exit 0 ;;
    --fill) fill; exit 0 ;;
    --timeout) tmo="$2"; shift 2 ;;
    --stall) stall="$2"; shift 2 ;;
    --share) share="$2"; shift 2 ;;
    --cancel)
      for t in $(ls "$Q/tickets" 2>/dev/null); do
        [ "$(field "$Q/tickets/$t" tag)" = "$2" ] || continue
        kill "$(field "$Q/tickets/$t" pid)" 2>/dev/null && echo "cancelled $2"; rm -f "$Q/tickets/$t"
      done
      for t in $(ls "$Q/prep" 2>/dev/null); do
        [ "$(field "$Q/prep/$t" tag)" = "$2" ] || continue
        kill "$(field "$Q/prep/$t" pid)" 2>/dev/null && echo "cancelled $2 in its prep (the prep command may still finish)"; rm -f "$Q/prep/$t"
      done
      exit 0 ;;
    --hold) mode=hold; shift
      if [ "${GPU_QUEUE_HOLDING:-}" = 1 ]; then echo granted; cat >/dev/null; exit 0; fi ;;
    --pid) mode=pid; target="$2"; shift 2 ;;
    -p) prio="$2"; shift 2 ;;
    -t) tag="$2"; shift 2 ;;
    -l) log="$2"; shift 2 ;;
    -C) dir="$2"; shift 2 ;;
    -w) wait="$2"; shift 2 ;;
    -d) detach=1; shift ;;
    --prep) prep="$2"; shift 2 ;;
    --) shift; break ;;
    -*) echo "gpu-run: unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
case "$prio" in [0-9]) ;; *) echo "gpu-run: PRIO must be one digit 0..9" >&2; exit 2 ;; esac
case "$tmo$stall" in *[!0-9]*) echo "gpu-run: --timeout and --stall take whole seconds" >&2; exit 2 ;; esac
case "$share" in ''|*[!0-9]*) echo "gpu-run: --share takes whole GB" >&2; exit 2 ;; esac
[ "$mode" = run ] && [ $# -eq 0 ] && { echo "gpu-run: no command (see the header of $0)" >&2; exit 2; }
[ -n "$prep" ] && [ "$mode" != run ] && { echo "gpu-run: --prep goes with a command, not with --$mode" >&2; exit 2; }
[ "$mode" = pid ] && { [ -n "$target" ] && [ -d "/proc/$target" ] || { echo "gpu-run: --pid needs a running PID" >&2; exit 2; }; }
tag="${tag:-$(basename "${1:-$mode}")}"
tag="${tag//[^A-Za-z0-9._-]/_}"

if [ "$mode" = run ]; then
  [ -n "$log" ] || log="$Q/logs/$tag-$(date -u +%Y%m%dT%H%M%SZ).log"
  case "$log" in /*) ;; *) log="$PWD/$log" ;; esac
  if [ "$detach" -eq 1 ]; then
    args=(-p "$prio" -t "$tag" -l "$log" -C "${dir:-$PWD}" -w "$wait" --timeout "$tmo" --stall "$stall" --share "$share")
    [ -n "$prep" ] && args+=(--prep "$prep")
    args+=(-- "$@")
    setsid nohup "$0" "${args[@]}" >/dev/null 2>&1 </dev/null &
    echo "$log"
    exit 0
  fi
  exec >>"$log" 2>&1
fi

prepsecs=0
if [ -n "$prep" ]; then
  echo "# gpu-run $(now) tag=$tag prep, before queueing: $prep"
  pf="$Q/prep/$tag-$$"
  printf 'tag=%s\npid=%s\nstart=%s\nprio=%s\nsince=%s\nprep=%s\nlog=%s\n' \
    "$tag" "$$" "$(pstart $$)" "$prio" "$(now)" "$prep" "$log" >"$pf"
  tp=$(date +%s)
  ( if [ -n "$dir" ]; then cd "$dir" || exit 2; fi; exec bash -c "$prep" ) </dev/null; prc=$?
  prepsecs=$(( $(date +%s) - tp ))
  rm -f "$pf"
  if [ "$prc" -ne 0 ]; then
    record "$(now) tag=$tag mode=prep prio=$prio exit=$prc prep=${prepsecs}s"
    echo "# gpu-run finished: exit $prc after 0s; waited 0s; prep failed after ${prepsecs}s, so the command did not run; log: $log"
    fill
    exit "$prc"
  fi
  echo "# gpu-run $(now) prep done after ${prepsecs}s"
fi

cmdline="$*"; [ "$mode" = hold ] && cmdline="(hold for the caller, pid $PPID)"; [ "$mode" = pid ] && cmdline="(book for running pid $target: $(tr '\0' ' ' </proc/"$target"/cmdline 2>/dev/null))"
me="$prio-$(date +%s%N)-$$"
mystart="$(pstart $$)"
printf 'tag=%s\npid=%s\nstart=%s\nmode=%s\nsubmitted=%s\nshare=%s\ncmd=%s\nlog=%s\n' \
  "$tag" "$$" "$mystart" "$mode" "$(now)" "$share" "$cmdline" "${log:-}" >"$Q/tickets/$me"
cleanup() {
  rm -f "$Q/tickets/$me"
  rm -f "$Q/running/$me"
}
trap cleanup EXIT
child=""
# A signal stops the job too, and a job that had started still gets its history and finish lines.
on_signal() {
  if [ -n "$child" ]; then
    stop_child "$child"
    record "$(now) tag=$tag mode=$mode prio=$prio exit=143 waited=${waited}s ran=$(( $(date +%s) - t1 ))s prep=${prepsecs}s stopped=signal"
    echo "# gpu-run finished: exit 143 after $(( $(date +%s) - t1 ))s; waited ${waited}s; stopped by a signal; log: $log"
    cleanup
    exec 9>&-
    fill
  fi
  exit 143
}
trap on_signal TERM INT HUP

[ "$mode" = run ] && echo "# gpu-run $(now) tag=$tag prio=$prio host=$(hostname -s) cwd=${dir:-$PWD} cmd=$cmdline"
exec 9>>"$LOCK"
t0=$(date +%s)
while :; do
  if [ "$(head_ticket)" = "$me" ] && admit; then break; fi
  if [ "$wait" -gt 0 ] && [ $(( $(date +%s) - t0 )) -ge "$wait" ]; then
    msg="gpu-run: lock wait exceeded: the GPU was not free within ${wait}s, so the command did not run"
    echo "$msg" >&2; [ "$mode" = run ] && echo "# gpu-run finished: exit 75 after 0s; waited ${wait}s; log: $log"
    exit 75
  fi
  sleep "$POLL"
done
touch "$LOCK" 2>/dev/null    # a lock file left untouched for days is what systemd-tmpfiles deletes from /tmp
waited=$(( $(date +%s) - t0 ))
# The running file comes before the ticket goes, so the next --share job counts this one's GB.
printf 'tag=%s\npid=%s\nstart=%s\nprio=%s\nsince=%s\nshare=%s\ncmd=%s\nlog=%s\n' \
  "$tag" "$$" "$mystart" "$prio" "$(now)" "$share" "$cmdline" "${log:-}" >"$Q/running/$me"
rm -f "$Q/tickets/$me"
t1=$(date +%s)
rc=0
case "$mode" in
  run)
    echo "# gpu-run $(now) got the GPU after waiting ${waited}s"
    # setsid makes CMD the leader of a process group of its own, so that a stop reaches all of it.
    ( if [ -n "$dir" ]; then cd "$dir" || exit 2; fi
      GPU_QUEUE_JOB="$me" GPU_QUEUE_HOLDING=1 exec setsid "$@" ) 9>&- <&0 &
    child=$!
    supervise "$child" || rc=$?
    child="" ;;
  hold)
    echo granted
    cat >/dev/null 9>&- ;;
  pid)
    while [ -d "/proc/$target" ]; do sleep "$POLL"; done ;;
esac
ran=$(( $(date +%s) - t1 ))
record "$(now) tag=$tag mode=$mode prio=$prio exit=$rc waited=${waited}s ran=${ran}s prep=${prepsecs}s${stopped:+ stopped=$stopped}"
[ "$mode" = run ] && echo "# gpu-run finished: exit $rc after ${ran}s; waited ${waited}s;${prep:+ prep ${prepsecs}s;} log: $log"
# Release the GPU before looking at the backlog, which needs it free.
cleanup
exec 9>&-
fill
exit "$rc"
