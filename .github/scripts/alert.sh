#!/usr/bin/env bash
# Open (or add to) the single open "meter-alert" issue. GitHub e-mails and notifies the repo owner.
# usage: alert.sh "<title>" <body-file>
set -euo pipefail
label=meter-alert
gh label create "$label" --color B60205 --description "Automatic meter integrity or freshness alert" >/dev/null 2>&1 || true
n=$(gh issue list --label "$label" --state open --json number -q '.[0].number' || true)
if [ -n "$n" ]; then
  gh issue comment "$n" --body-file "$2"
else
  gh issue create --title "$1" --label "$label" --body-file "$2"
fi
