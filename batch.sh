#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source server.env
: "${LAYER:?Set layer selected from dev in server.env first}"
R="LLMGeneration/CH4/$RUN_ID"
test -f "$R/directions.npz"
python -m pip freeze > "$R/environment.txt"
for corpus in README CEFR-SP;do
 bash run.sh test "$corpus" 0
 bash run.sh report "$corpus" test
done
echo 'Both corpora completed'
