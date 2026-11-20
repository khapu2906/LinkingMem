#!/bin/zsh
# Phase 5 evals in priority order; stops at the first failure (e.g. daily quota).
# Everything is cached in bench/eval/results/, so rerunning resumes.
#   export LINKINGMEM_EVAL_BASE_URL=… LINKINGMEM_EVAL_API_KEY=…
#   bench/eval/run_phase5.sh 2>&1 | tee /tmp/phase5_eval.log
setopt pipefail errexit
cd "${0:A:h}/../.."
M=${MODEL:-gemini/gemini-3.1-flash-lite-preview}
PY=sdk/python/.venv/bin/python
quiet() { grep --line-buffered -vE "Loading weights|redirects" }

echo "=== scenarios $(date +%T)"
$PY -I bench/eval/learn_scenarios.py --model $M --rpm 12 --verbose 2>&1 | quiet
for mode in facts turns both; do
  echo "=== $mode $(date +%T)"
  $PY -I bench/eval/locomo_qa.py --model $M --memory $mode --per-category 20 --configs k10,k20 --concurrency 2 --rpm 12 2>&1 | quiet
done
echo "=== all done $(date +%T)"
