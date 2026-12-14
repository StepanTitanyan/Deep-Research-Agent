#!/usr/bin/env bash
# End-to-end offline check of the whole pipeline (mock LLM, no API key, ~1 minute).
set -euo pipefail
cd "$(dirname "$0")/.."
C="--config configs/smoke.yaml"
python tests/fixtures/make_fixture.py
dra $C prepare
dra $C index
dra $C translate --mock
for g in main retriever budget verifier stretch; do dra $C suite --group $g --mock; done
dra $C run --exp agentic_verify --mock --runs 3          # 3 runs for the main config
dra $C ask --mock --exp agentic_verify "Which river flows through the capital of Armenia?"
dra $C analyze
dra $C report --out results_smoke/report_smoke.md
dra $C estimate
echo "SMOKE TEST OK"
