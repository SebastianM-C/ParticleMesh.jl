#!/usr/bin/env bash
# Pull requests and issues of this repository over GitHub's REST API, for cloud sessions, whose
# proxy refuses the GraphQL API that `gh pr` and `gh issue` use. `gh api` stays denied in
# .claude/settings.json because it reaches everything; this script is allow-listed instead and
# offers only the calls below, on this repository only: nothing that merges, closes, deletes,
# assigns, requests a review or edits someone else's text. Bodies are read from a file.
#
#   pr-list [open|closed|all]            number, draft, branch, title
#   pr-view <n>                          state, branch, head commit, mergeable, auto-merge, url
#   pr-checks <n>                        check runs on the head commit
#   pr-comments <n>                      comments and reviews
#   pr-create <branch> <title> <body-file> [draft]
#   pr-edit-body <n> <body-file>         replace the description (title stays)
#   pr-comment <n> <body-file>
#   pr-ready <n>                         mark a draft ready for review
#   pr-auto-merge <n>                    enable auto-merge, squash
#   pr-draft <n>                         put a PR back into draft
#   pr-auto-merge-off <n>                turn auto-merge off
#   issue-list [label] [search words]    open issues
#   issue-view <n>                       body and comments
#   issue-create <title> <body-file> [label...]
#   issue-comment <n> <body-file>
#
# GH_REST_DRY_RUN=1 prints each call instead of making it.
set -euo pipefail
REPO="SebastianM-C/ParticleMesh.jl"
R="repos/$REPO"

call() {
  if [ "${GH_REST_DRY_RUN:-0}" = 1 ]; then
    printf 'gh api'; printf ' %q' "$@"; printf '\n'
  else
    gh api "$@"
  fi
}
need() { [ "$1" -ge "$2" ] || { echo "gh-rest: $3" >&2; exit 2; }; }
num() { [[ "$1" =~ ^[0-9]+$ ]] || { echo "gh-rest: not a number: $1" >&2; exit 2; }; }
file() { [ -f "$1" ] || { echo "gh-rest: no such body file: $1" >&2; exit 2; }; }

cmd="${1:-}"; shift || true
case "$cmd" in
  pr-list)
    call -X GET "$R/pulls" -f state="${1:-open}" -f per_page=100 \
      --jq '.[] | "\(.number)\t\(if .draft then "draft" else "ready" end)\t\(.head.ref)\t\(.title)"' ;;
  pr-view)
    need $# 1 "pr-view <n>"; num "$1"
    call "$R/pulls/$1" --jq '"#\(.number) \(.title)\nstate: \(.state)\(if .merged then " (merged)" else "" end)\(if .draft then ", draft" else "" end)\nbranch: \(.head.ref) at \(.head.sha)\nmergeable: \(.mergeable_state)\nauto-merge: \(if .auto_merge then .auto_merge.merge_method else "off" end)\n\(.html_url)"' ;;
  pr-checks)
    need $# 1 "pr-checks <n>"; num "$1"
    sha=$(call "$R/pulls/$1" --jq .head.sha)
    call -X GET "$R/commits/$sha/check-runs" -f per_page=100 \
      --jq '.check_runs[] | "\(.conclusion // .status)\t\(.name)"' ;;
  pr-comments)
    need $# 1 "pr-comments <n>"; num "$1"
    call -X GET "$R/issues/$1/comments" -f per_page=100 --jq '.[] | "--- \(.user.login), \(.created_at)\n\(.body)"'
    call -X GET "$R/pulls/$1/reviews" -f per_page=100 --jq '.[] | "--- review \(.state) by \(.user.login), \(.submitted_at)\n\(.body)"'
    call -X GET "$R/pulls/$1/comments" -f per_page=100 --jq '.[] | "--- \(.user.login) on \(.path):\(.line // .original_line)\n\(.body)"' ;;
  pr-create)
    need $# 3 "pr-create <branch> <title> <body-file> [draft]"; file "$3"
    draft=false; [ "${4:-}" = draft ] && draft=true
    call "$R/pulls" -f head="$1" -f base=main -f title="$2" -F body=@"$3" -F draft="$draft" --jq '"#\(.number) \(.html_url)"' ;;
  pr-edit-body)
    need $# 2 "pr-edit-body <n> <body-file>"; num "$1"; file "$2"
    call -X PATCH "$R/pulls/$1" -F body=@"$2" --jq .html_url ;;
  pr-comment|issue-comment)
    need $# 2 "$cmd <n> <body-file>"; num "$1"; file "$2"
    call "$R/issues/$1/comments" -F body=@"$2" --jq .html_url ;;
  pr-ready)
    need $# 1 "pr-ready <n>"; num "$1"
    call -X POST "$R/pulls/$1/ccr/ready_for_review" ;;
  pr-auto-merge)
    need $# 1 "pr-auto-merge <n>"; num "$1"
    call -X PUT "$R/pulls/$1/ccr/auto_merge" -f merge_method=squash ;;
  pr-draft)
    need $# 1 "pr-draft <n>"; num "$1"
    call -X POST "$R/pulls/$1/ccr/convert_to_draft" ;;
  pr-auto-merge-off)
    need $# 1 "pr-auto-merge-off <n>"; num "$1"
    call -X DELETE "$R/pulls/$1/ccr/auto_merge" ;;
  issue-list)
    q="repo:$REPO is:issue is:open"
    [ $# -ge 1 ] && [ -n "$1" ] && q="$q label:$1"
    [ $# -ge 2 ] && q="$q ${*:2}"
    call -X GET search/issues -f q="$q" -f per_page=100 \
      --jq '.items[] | "\(.number)\t\([.labels[].name] | join(","))\t\(.title)"' ;;
  issue-view)
    need $# 1 "issue-view <n>"; num "$1"
    call "$R/issues/$1" --jq '"#\(.number) \(.title) [\(.state)] \([.labels[].name] | join(","))\n\(.body)"'
    call -X GET "$R/issues/$1/comments" -f per_page=100 --jq '.[] | "--- \(.user.login), \(.created_at)\n\(.body)"' ;;
  issue-create)
    need $# 2 "issue-create <title> <body-file> [label...]"; file "$2"
    args=(-f title="$1" -F body=@"$2")
    for l in "${@:3}"; do args+=(-f "labels[]=$l"); done
    call "$R/issues" "${args[@]}" --jq '"#\(.number) \(.html_url)"' ;;
  *)
    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
