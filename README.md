# Project A — Deep-Research Agent with Verified Answers

An agent that answers multi-hop questions over a Wikipedia collection (HotpotQA) by searching,
reading and re-searching through **MCP tools**, then **verifies** its answer: it splits the answer into
atomic claims, checks each claim against independently retrieved evidence
(SUPPORTED / REFUTED / NOT_ENOUGH_INFO) and returns per-claim sentence citations.

What the brief asks for, and where it is in the code:

| Brief requirement | Where |
|---|---|
| BM25 + dense retrieval (+ hybrid, reranker) | `src/dra/retrieval/` |
| Retrieval served as MCP tools (`search`, `open_document`) | `src/dra/mcp_server.py` (MCP SDK 2.x), client in `src/dra/tools.py` |
| Agent loop with tool-call budget | `src/dra/agents/agentic.py` |
| Claim-level verifier with per-claim citations | `src/dra/agents/verifier.py` |
| Single-shot RAG vs agentic vs agentic + verifier (plus a closed-book control) | `configs/experiments.yaml` group `main` |
| Ablations: retriever, reranker, budget sweep, verifier on/off | groups `retriever`, `budget`, `verifier` |
| ≥ 200 questions with gold answers | 200 HotpotQA dev questions (seeded, stratified) |
| Accuracy, citation precision, hallucination rate, cost / question | `src/dra/eval/metrics.py`, `analyze.py` |
| 95 % bootstrap CIs, paired tests, repeated runs (3 for the main systems, 2 with the verifier, 1 per ablation) | `src/dra/eval/metrics.py` |
| QA interface | `dra ask "…"` (CLI) and `dra ui` (Gradio) |
| Custom NeMo Gym environment (suggested in the brief) | `nemo_gym_env/hotpot_verified/`: written for nemo-gym 0.7.0 but **not run against NeMo Gym**; no reported result depends on it |
| Stretch: calibration, Pareto curve, verifier-based rejection, cross-lingual (Armenian) | `dra analyze` figures + `crossling_hy` |
| Engineering rules: config/env, disk cache, pinned versions, throttle/backoff, cost reporting | `configs/`, `.env`, `src/dra/llm.py`, `requirements.txt` |
| Tables, figures and report text from the results | `dra analyze`, then `dra report` |
| Final report (PDF) | `report/Group3_Final_Report.pdf` |

> **Status.** The experiments were run on 14–15 December 2026 with `nvidia/nemotron-3.5-lightning-30b-a3b`
> (agent and default verifier) and `nvidia/nemotron-3-ultra-550b-a55b` (larger judge), on 200 HotpotQA
> questions. The raw outputs are not stored in git (`results/` is ignored); the steps below recreate them
> with your own API key, and the code is also tested offline (unit tests and an end-to-end run with a mock model).

Main result (200 questions, mean over runs; right / wrong / withheld, %):

| System | Right | Wrong | Withheld |
|---|---|---|---|
| Closed book | 27.7 | 72.3 | 0 |
| Single-shot RAG | 56.7 | 43.3 | 0 |
| Agentic search | 67.3 | 32.2 | 0 |
| Agentic search + verifier | 45.8 | 17.0 | 36.8 |

---

## 0. Prerequisites

* Python ≥ 3.12 (tested with 3.13). A laptop is enough: the LLM runs remotely. Building the dense index
  of ~66k paragraphs takes a few minutes on a GPU and ~15–25 min on a laptop CPU. `retrieval.device: auto`
  uses CUDA when present and the CPU otherwise (on a Mac too).
* One free API account per teammate (see §6 for why):
  * **NVIDIA API Catalog** (recommended, no daily cap but ~40 req/min): <https://build.nvidia.com>, phone verification.
  * **OpenRouter** `:free` models: only ~50 requests/day per account, so use it for debugging, not for the full grid.
  * **Ollama** locally for debugging without quota (`ollama pull qwen3:4b`).

## 1. Install

```bash
git clone https://github.com/StepanTitanyan/Deep-Research-Agent && cd Deep-Research-Agent
python -m venv .venv && source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows with an NVIDIA GPU: install a CUDA build of torch first (command from pytorch.org)
pip install -r requirements.txt
pip install -e .                                        # installs the `dra` command
bash scripts/smoke_test.sh                              # offline end-to-end check, ~1 min, no key needed
pytest -q                                               # unit + end-to-end tests
```

## 2. Configure the model (never put keys in code)

```bash
cp .env.example .env
# edit .env: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (exact model id from the live catalog)
dra check
```

`dra check` sends one plain request, one function-calling request and one verifier judge request. If it
prints `NO native tool call returned`, set `llm.tool_mode: react` in `configs/default.yaml` (JSON-in-text
actions) or choose another model. **Pin the exact model ID** and write it down with the date.

Candidate models on build.nvidia.com (check the live catalog): `nvidia/nemotron-3.5-lightning-30b-a3b`
(small and fast) and `nvidia/nemotron-3-ultra-550b-a55b` (large). `configs/default.yaml` turns Nemotron's
reasoning off through `llm.extra_body`; with it on, replies are easily cut off by `max_tokens`.

## 3. Data: download HotpotQA and build the corpus

```bash
dra download          # HotpotQA dev (distractor), 46 MB; falls back to the Hugging Face mirror
dra prepare           # 200 eval questions (seed 13) + corpus of all dev paragraphs (~66k docs)
```

Outputs: `data/processed/eval_questions.jsonl`, `data/processed/corpus.jsonl`. On a slow laptop you can
shrink the corpus with `data.corpus_questions: 2000` in `configs/default.yaml` (the gold paragraphs of
the 200 eval questions are always kept). Report whichever size you use.

## 4. Build the indexes and sanity-check retrieval

```bash
dra index                                   # BM25 + dense (BAAI/bge-small-en-v1.5)
dra eval-retrieval                          # recall of gold paragraphs per retriever, no API calls
dra serve --transport streamable-http &     # optional: inspect the MCP server with the MCP Inspector
dra ask --exp agentic_verify "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?"
```

The `ask` command prints the answer, each claim's verdict with evidence ids, and the cost. Use Colab
for `dra index` if your laptop is slow: copy `data/index/` back afterwards (see `notebooks/colab_run.ipynb`).

## 5. Run the experiments

Pilot first (20 questions) to measure real calls per question and catch prompt/format problems:

```bash
dra run --exp agentic_verify --limit 20
dra analyze && open results/analysis/results.md
```

Then the full grid, group by group (each command is **resumable**: re-run it after a crash or a
quota stop and it continues where it left off):

```bash
dra suite --group main --runs 1        # closed_book, rag, agentic, agentic_verify: first headline numbers
dra suite --group main --runs 3        # adds runs 2 and 3 (run 1 is not repeated)
dra suite --group retriever            # bm25 / dense / hybrid / bm25+rerank
dra suite --group budget               # tool-call budget 1, 2, 4, 8, 16
dra suite --group verifier             # verifier variants (abstain / annotate / revise / per-claim / on RAG)
dra translate --file translations/eval_questions_hy.tsv   # Armenian question files from the table
dra run --exp crossling_hy             # Armenian questions, names in Armenian script
dra run --exp crossling_hy_names       # same, with English names in brackets
dra run --exp react_mode               # JSON-in-text tool calls (optional)
```

The Armenian questions are kept in `translations/eval_questions_hy.tsv` (English question, Armenian question
with the English spelling of names in brackets); the command above builds both variants from it. Check a
sample by hand before reporting. `dra translate --lang hy` (without `--file`) translates with the model instead
and writes the same two variants.

`dra estimate` prints the expected number of API calls (≈ 16k for main+retriever+budget+verifier,
i.e. ~9 h at 30 requests/min; identical sub-runs are free because they hit the cache).

If the verifier rejects too much, `dra diagnose` reads the saved results and says why (unreadable or
empty judge replies, missing evidence ids, or real NOT_ENOUGH_INFO labels), with examples. No API calls.

## 6. Splitting the work across three accounts

Free-tier limits are per account, so each teammate runs a shard with **their own key**:

```bash
# teammate 0                          # teammate 1                          # teammate 2
dra suite --group main --runs 3 \     dra suite --group main --runs 3 \     dra suite --group main --runs 3 \
  --shard 0/3                           --shard 1/3                           --shard 2/3
```

Each writes `results/<exp>/run<r>/preds.part<i>of3.jsonl`. Copy everyone's `results/` folders into one
(file names don't clash) and `dra analyze` merges them automatically. The cache files cannot be merged
by copying them (they have the same name), so each teammate keeps their own. Use the **same code, model
ID and config** on all machines: the runner refuses to add to a folder produced differently, and
`dra analyze` warns when parts of an experiment do not match.

## 7. Analysis, report and demo

```bash
dra analyze        # results/analysis/: results.md, summary.csv, paired.csv, per_question.csv, figures
dra report         # report/report.md with all tables/figures filled in; write the ✍️ sections
                   # once you have edited report.md it is left alone: new numbers go to report.generated.md
dra ui             # Gradio demo at http://localhost:7860  (add --share for a public link in Colab)
```

Figures: `budget_sweep.png` (accuracy vs budget and vs tokens), `pareto_all.png`,
`calibration_<exp>.png` (reliability diagram + abstention trade-off, i.e. the "verifier rejects answers"
stretch goal for every threshold, computed offline from stored scores), `error_taxonomy.png`.

For error analysis, every record in `results/<exp>/run0/preds.jsonl` holds the full `transcript`, every
tool call (`events`), the claims and evidence, and the automatic `error_category` is in
`results/analysis/per_question.csv`.

## 8. NeMo Gym environment (optional, recommended by the brief)

`nemo_gym_env/hotpot_verified/` is a resources server for nemo-gym 0.7.0 with `search`/`open_document`
tool endpoints and a `verify()` that scores strict answer match plus citation precision/recall
(optional citation-weighted reward for RL). It has **not been run against NeMo Gym yet**: the commands
in `nemo_gym_env/README.md` come from the 0.7.0 quickstart and may need small fixes. It needs its own environment
(Python ≥ 3.13.14, older `openai`/`mcp` than this project) and Linux, macOS or WSL2.

---

## How it works

```
question ─► agent (policy LLM, native function calling)
              │  search(query,k) / open_document(doc_id)  ──MCP──►  BM25 | dense | hybrid (RRF) [+ cross-encoder]
              ▼  final_answer(answer, justification, citations)   (forced when the tool budget runs out)
            verifier: decompose → per-claim evidence (cited sentences + fresh search) → judge
              ▼  SUPPORTED / REFUTED / NOT_ENOUGH_INFO, evidence ids, support probability
            final: answer + per-claim citations + score   (abstain if score < 0.5 | annotate | revise once)
```

* **Corpus.** One document per HotpotQA paragraph (doc id = title). Sentence ids `Title#i` keep HotpotQA
  indices, so citations are scored against the gold supporting facts.
* **Accuracy** uses NeMo Gym's HotpotQA strict matcher (vendored in `src/dra/eval/hotpot_scoring.py`), so
  numbers match the Gym environment. EM and F1 are reported too.
* **Hallucination rate** = answered with a wrong answer / all questions. Abstaining is not hallucinating;
  the abstention rate and the right-but-abstained share are reported next to it.
* **Caching.** Every model call is cached in `cache/llm_cache.sqlite` (key = hash of the full request +
  run index). Re-running analysis never calls the API; identical sub-configurations share calls, so
  e.g. `agentic_verify` reuses `agentic`'s trajectories and the verifier on/off comparison is paired.
* **Cost** per question: LLM calls, prompt/completion tokens, tool calls, and wall-clock seconds (model
  latency is stored with the cache, so cached re-runs still report the original latency).

## Repository layout

```
configs/default.yaml        all settings (model via env vars)       configs/experiments.yaml  named experiments
src/dra/llm.py              OpenAI-compatible client, cache, throttle, retries;  llm_mock.py  offline stand-in
src/dra/data.py             download, sampling, corpus               src/dra/retrieval/        BM25, dense, RRF, rerank
src/dra/mcp_server.py       MCP tools                                src/dra/tools.py          sync MCP client
src/dra/agents/             rag.py, agentic.py, verifier.py, common.py
src/dra/pipeline.py         one question end-to-end                  src/dra/prompts.py        every prompt
src/dra/eval/               runner, metrics, analyze, estimate       src/dra/report.py         report filler
src/dra/ui/                 Gradio demo (app, session, views)        nemo_gym_env/             NeMo Gym environment
tests/                      unit + end-to-end tests (mock LLM)       scripts/smoke_test.sh     offline full run
```

## Troubleshooting

* **The verifier abstains on everything**: run `dra diagnose`, then `dra check`.
* **429 / quota**: the client backs off and retries; after 5 consecutive failed questions the run stops
  with a message. Re-run the same command later to resume. Lower `llm.requests_per_minute` and
  `run.concurrency`.
* **Empty answers / `no_answer_format` errors**: the model isn't calling tools properly. Try `tool_mode: react`,
  a larger `max_tokens`, or another model; check `transcript` in `preds.jsonl`.
* **"different config" error**: you changed the config but kept the old results folder. Use
  `--output-dir results_v2` or delete that experiment's folder.
* **Dense model download fails**: you need Hugging Face access (Colab has it). As a last resort,
  `retrieval.dense_backend: lsa` (TF-IDF + SVD) runs offline, but say so in the report.
