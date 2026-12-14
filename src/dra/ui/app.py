"""Gradio QA interface: ask a question, see the answer, per-claim verdicts and citations, and the trajectory."""
from __future__ import annotations

import html
import threading

from ..config import deep_merge, load_experiments
from ..llm import make_llm
from ..pipeline import answer_question
from ..tools import ToolClient

UI_EXPS = ["agentic_verify", "agentic", "rag", "agentic_verify_revise", "rag_verify"]
_clients: dict[str, ToolClient] = {}
_lock = threading.Lock()


def _tools(cfg) -> ToolClient:
    key = repr(sorted(cfg["retrieval"].items()))
    with _lock:
        if key not in _clients:
            _clients[key] = ToolClient(cfg["retrieval"], cfg["data"]["corpus_path"], "inprocess")
        return _clients[key]


def render(rec: dict) -> tuple[str, list[list], str]:
    if rec["abstained"]:
        head = f"### 🤷 Abstained\nThe verifier could not confirm the candidate answer **{html.escape(rec['pre_verifier_answer'])}**."
    else:
        head = f"### {html.escape(rec['answer'])}"
    ver = rec.get("verification")
    if rec.get("justification"):
        head += f"\n\n{html.escape(rec['justification'])}"
    if ver:
        icon = {"verified": "✅", "refuted": "❌", "unverified": "⚠️"}.get(ver["verdict"], "")
        head += f"\n\n**Verifier:** {icon} {ver['verdict']} · support score {ver['score']:.2f}"
    else:
        head += f"\n\n**Citations:** {', '.join(rec['citations']) or '(none)'}"
    c = rec["cost"]
    head += (f"\n\n<small>{c['llm_calls']} LLM calls · {c['total_tokens']:,} tokens · {c['tool_calls']} tool calls · "
             f"~{c['est_wall_s']:.1f}s</small>")
    rows = [[v["label"], f"{v['support_probability']:.2f}", v["claim"], "\n".join(v["evidence"])]
            for v in (ver or {}).get("claims", [])]
    traj = "\n\n".join(f"**{m['role']}**: {html.escape(m['content'])}" for m in rec.get("transcript", [])[2:]) \
        or "_(single-shot RAG: no trajectory)_"
    return head, rows, traj


def launch(base_cfg: dict, share: bool = False, port: int = 7860):
    import gradio as gr
    exps = [e for e in UI_EXPS if e in load_experiments()]

    def ask(question, exp):
        if not question.strip():
            return "Type a question.", [], ""
        ov = {k: v for k, v in load_experiments()[exp].items() if k != "group"}
        cfg = deep_merge(base_cfg, ov)  # keeps the --config the UI was started with
        llm = make_llm(cfg["llm"])
        vllm = make_llm(cfg["verifier_llm"]) if cfg.get("verifier_llm") else llm
        rec = answer_question({"id": f"ui-{abs(hash(question)) % 10**8}", "question": question, "answer": ""},
                              cfg, llm, vllm, _tools(cfg))
        return render(rec)

    with gr.Blocks(title="Deep-Research Agent (Project A)") as demo:
        gr.Markdown("## Deep-Research Agent with Verified Answers\nMulti-hop QA over HotpotQA Wikipedia paragraphs. "
                    "Answers come with per-claim verdicts and sentence citations.")
        with gr.Row():
            q = gr.Textbox(label="Question", scale=4,
                           placeholder="What government position was held by the woman who portrayed Corliss Archer in Kiss and Tell?")
            exp = gr.Dropdown(exps, value=exps[0], label="System", scale=1)
        btn = gr.Button("Ask", variant="primary")
        ans = gr.Markdown()
        claims = gr.Dataframe(headers=["Verdict", "p(support)", "Claim", "Evidence"], wrap=True, label="Claims")
        with gr.Accordion("Agent trajectory", open=False):
            traj = gr.Markdown()
        btn.click(ask, [q, exp], [ans, claims, traj])
        q.submit(ask, [q, exp], [ans, claims, traj])
    demo.launch(share=share, server_port=port)
