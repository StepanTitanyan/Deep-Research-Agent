# 10-minute presentation outline (≈ 10 slides)

1. **Problem** — one multi-hop example; why single-shot RAG fails on hop 2; fluent but unsupported answers.
2. **System** — architecture diagram (agent ↔ MCP tools ↔ hybrid retriever; verifier). One sentence per box.
3. **Verifier** — the Corliss Archer example decomposed into claims with SUPPORTED/NEI labels and evidence ids (screenshot of `dra ui`).
4. **Setup** — 200 HotpotQA questions, ~66k-paragraph corpus, model ID + date, metrics (accuracy, citation precision, hallucination rate, cost), 3 runs + bootstrap CIs.
5. **Main result** — RAG vs agentic vs agentic+verifier table with CIs; paired Δ and p-values.
6. **Hallucination vs coverage** — risk–coverage plot from `calibration_agentic_verify.png`: what the verifier buys and what it costs.
7. **Ablations** — retriever/reranker table; budget sweep plot (where accuracy saturates).
8. **Cost** — Pareto plot; cost per correct answer.
9. **Error analysis** — taxonomy bar + two concrete failure transcripts (bridge entity never searched; verifier false reject).
10. **Stretch + limitations** — calibration numbers, Armenian cross-lingual result, NeMo Gym environment; limitations and next steps.

Live demo (optional, 1 min): `dra ui`, ask a question from the eval set and one outside it.
