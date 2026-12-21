#!/usr/bin/env bash
# Opens a `factory` issue about an unattended workflow run that failed or produced nothing, or comments
# on the open one, so that a run nobody watches does not fail unseen.
#
#   .github/report-failure.sh <title> <body-file>
#
# The title identifies the problem: while an issue with exactly this title is open, later runs comment
# on it. Needs GH_TOKEN with `issues: write` and GH_REPO.
set -euo pipefail
[ $# -eq 2 ] && [ -f "$2" ] || { echo "usage: report-failure.sh <title> <body-file>" >&2; exit 64; }
# Listed, not searched: the search index lags behind new issues.
number=$(gh issue list --state open --label factory --limit 200 --json number,title |
  jq -r --arg title "$1" 'map(select(.title == $title)) | .[0].number // empty')
if [ -n "$number" ]; then
  gh issue comment "$number" --body-file "$2"
else
  gh issue create --title "$1" --label factory --body-file "$2"
fi
