#!/usr/bin/env bash
# Deletes the run branches that are no record (F3): the CPU box's test and smoke runs
# (scripts/cpu-box.sh, the request's category), two weeks after their result, unless a tracked file
# names the tag. Every other branch under runs/ stays: a run of another category, a request without
# a result, the run data that run-data.sh published.
#
#   scripts/rundata/prune-runs.sh [--dry-run] [--days <n>]
#
# Run from the root of a checkout of the default branch: "a tracked file names the tag" is read at
# HEAD. A weekly workflow runs it (.github/workflows/prune-runs.yml), because a cloud session cannot
# delete a remote branch (#602); --dry-run works anywhere and only lists. One line per branch that
# goes, with its commit, so a branch can be pushed back while that commit still exists somewhere.
# A branch whose head changed after it was read is left alone, and a delete that fails exits 1.
set -euo pipefail
set -f
REMOTE="${RUN_DATA_REMOTE:-origin}"
die() { echo "prune-runs: $*" >&2; exit 64; }
dry=0 days=14
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1 ;;
    --days) shift; [[ "${1:-}" =~ ^[0-9]{1,4}$ ]] || die "--days takes a number of days"; days="$1" ;;
    *) die "usage: prune-runs.sh [--dry-run] [--days <n>]" ;;
  esac
  shift
done
[ -e .git ] || die "run from the root of your worktree"
now="${PRUNE_RUNS_NOW:-$(date +%s)}"   # the clock, which the tests set
[[ "$now" =~ ^[0-9]+$ ]] || die "PRUNE_RUNS_NOW is seconds since the epoch"
url="$(git remote get-url "$REMOTE")" || die "no remote $REMOTE"
# The heads of the run branches, without their files and without touching this clone: a scratch
# repository takes each head's commit and trees, and the one small file read below comes on demand.
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
git init -q --bare "$tmp/heads.git"
git -C "$tmp/heads.git" remote add origin "$url"
if [ -z "$(git ls-remote "$url" 'refs/heads/runs/*')" ]; then
  echo "prune-runs: no run branches"; exit 0
fi
git -C "$tmp/heads.git" fetch -q --depth=1 --filter=blob:none origin '+refs/heads/runs/*:refs/runs/*' 2>/dev/null ||
  git -C "$tmp/heads.git" fetch -q --depth=1 origin '+refs/heads/runs/*:refs/runs/*'
gone=0 kept=0 failed=0
while read -r sha stamp ref; do
  tag="${ref#refs/runs/}"
  kept=$((kept + 1))
  [ $((now - stamp)) -gt $((days * 86400)) ] || continue
  [ -n "$(git -C "$tmp/heads.git" ls-tree "$sha" box-status.toml)" ] || continue   # a result of the box
  category="$(git -C "$tmp/heads.git" show "$sha:box-request.toml" 2>/dev/null | python3 -c '
import sys, tomllib
try:
    print(tomllib.loads(sys.stdin.read()).get("category", ""))
except Exception:
    pass
' || true)"
  [ "$category" = test ] || [ "$category" = smoke ] || continue
  ! git grep -I -q -F -e "$tag" HEAD -- . || continue
  kept=$((kept - 1)) gone=$((gone + 1))
  when="$(date -u -d "@$stamp" +%F)"
  if [ "$dry" = 1 ]; then
    echo "would delete runs/$tag ($category run, result of $when, $sha)"
  elif err="$(git push -q "$REMOTE" --force-with-lease="refs/heads/runs/$tag:$sha" ":refs/heads/runs/$tag" 2>&1)"; then
    echo "deleted runs/$tag ($category run, result of $when, $sha)"
  else
    kept=$((kept + 1)) gone=$((gone - 1)) failed=$((failed + 1))
    echo "prune-runs: could not delete runs/$tag (it moved, or the push was refused): $err" >&2
  fi
done < <(git -C "$tmp/heads.git" for-each-ref --format='%(objectname) %(committerdate:unix) %(refname)' refs/runs)
if [ "$dry" = 1 ]; then
  echo "prune-runs: $gone to delete, $kept to keep (test and smoke runs go $days days after their result)"
else
  echo "prune-runs: $gone deleted, $kept kept (test and smoke runs go $days days after their result)"
fi
[ "$failed" = 0 ] || exit 1
