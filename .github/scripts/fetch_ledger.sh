#!/usr/bin/env bash
# Clone the append-only ledger branch into ./ledger-wt. Start an empty ledger ONLY if GitHub confirms the
# branch does not exist; any other failure stops the run.
set -euo pipefail
url="$1"
for i in 1 2 3 4 5; do
  if git clone -q --single-branch -b ledger "$url" ledger-wt 2>/dev/null; then echo "ledger fetched"; exit 0; fi
  rm -rf ledger-wt
  set +e; git ls-remote --exit-code --heads "$url" ledger > /dev/null; rc=$?; set -e
  if [ "$rc" = "2" ]; then
    git init -q -b ledger ledger-wt
    git -C ledger-wt remote add origin "$url"
    echo "no ledger branch yet: starting a new ledger"; exit 0
  fi
  echo "could not fetch the ledger (try $i of 5); retrying in 20 s"; sleep 20
done
echo "::error::Could not fetch the ledger. Stopping."; exit 1
