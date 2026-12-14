# NeMo Gym environment: `hotpot_verified`

A resources server for **nemo-gym 0.7.0** that exposes the project's corpus as tools and verifies answers.

* `POST /search {query, k}` and `POST /open_document {doc_id}` use the same retrieval code as the MCP
  server (`dra.retrieval`), configured in `configs/hotpot_verified.yaml`.
* `verify()` reads the final JSON message `{"answer", "justification", "citations"}` and returns
  `is_correct_strict` (NeMo Gym's own HotpotQA matcher), `answer_em`, `answer_f1`, `citation_precision`,
  `citation_recall`, `n_tool_calls`.
* `reward = is_correct_strict`, or `is_correct_strict × ((1−w) + w × citation_precision)` with
  `citation_weight: w`, which rewards grounded answers if you later train a policy on it (Unsloth / NeMo RL).

## Use

NeMo Gym needs Python ≥ 3.13 and changes between releases; pin `nemo-gym==0.7.0`.

```bash
# 1. in the project: build data + index, export the tasks
dra prepare && dra index
dra gym-export                      # -> nemo_gym_env/hotpot_verified/data/eval.jsonl

# 2. in a NeMo Gym checkout (or `gym env init hotpot_verified` scaffold), copy the folder in
cp -r nemo_gym_env/hotpot_verified <Gym>/resources_servers/
export DRA_ROOT=/absolute/path/to/project-a      # lets the server import `dra` and find data/index

# 3. run (commands as in the Gym 0.7 quickstart; point policy_model at your OpenAI-compatible endpoint
#    and LOWER num_concurrent_requests: the default 1000 will be rejected by free tiers)
gym env start  …  resources_servers/hotpot_verified/configs/hotpot_verified.yaml
gym eval run   …
```

The exact `gym env start` / `gym eval run` flags differ between Gym releases: copy them from the
quickstart of the version you pinned. The verifier unit tests run without a server:

```bash
cd nemo_gym_env/hotpot_verified && DRA_ROOT=../.. python -m pytest -q tests/   # in the Gym venv (+ pytest-asyncio)
```

The Gym agent here is NeMo Gym's `simple_agent` (tool loop until the model replies without a tool
call), not our agent. Our main results come from `dra run`, which adds the tool-call budget, the
verifier and per-stage cost accounting. The Gym environment gives a second, harness-independent
measurement of the same task and a path to RL training.
