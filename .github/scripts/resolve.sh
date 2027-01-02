#!/usr/bin/env bash
# Close any open "meter-alert" issue once every check passes again.
# usage: resolve.sh <body-file>
set -euo pipefail
for n in $(gh issue list --label meter-alert --state open --json number -q '.[].number' || true); do
  gh issue close "$n" --comment "$(cat "$1")"
done
