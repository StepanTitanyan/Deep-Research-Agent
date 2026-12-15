"""Web app: ask a question, see whether the answer passed the check, and read the evidence.

Layout and events live here. Running a question is in session.py, the HTML in views.py and
results.py, the styling in style.css.
"""
from __future__ import annotations

from pathlib import Path

from ..config import load_experiments
from ..llm import llm_settings
from . import results, session, views

SYSTEMS = [  # label, experiment, one-line explanation
    ("Agent + checker", "agentic_verify", "Searches step by step, then checks every claim. Our full system."),
    ("Agent only", "agentic", "Searches step by step and answers without checking."),
    ("Single search", "rag", "One search, one answer. The simple baseline."),
    ("Agent + checker, tries again", "agentic_verify_revise", "If the check fails, the agent searches again."),
    ("Single search + checker", "rag_verify", "The baseline, with its answer checked."),
]
EXAMPLES = [  # button label, question. Keep the text exactly: saved replies are found by it.
    ("Two-step search", "What was the nationality of Bernhard Heiden's teacher?"),
    ("Yes or no", "Are both  Bright Eyes and Disturbed rock bands from America?"),
    ("Checker catches an error",
     "W41AP is a station owned by the daily newspaper serving what nearby city in Erie County?"),
    ("Find a person", "Which cast member of Pitch Perfect 2 was born March 9, 1986?"),
]
HEADER = ("<div class='dra-header'><h1>Research agent that checks its answers</h1>"
          "<p>It answers questions that need more than one Wikipedia paragraph, then shows the sentence "
          "behind every claim.</p></div>")


def _hint(exp: str) -> str:
    return f"<p class='dra-hint'>{next(text for _, e, text in SYSTEMS if e == exp)}</p>"


def build(base_cfg: dict):
    import gradio as gr

    known = load_experiments()
    systems = [s for s in SYSTEMS if s[1] in known]
    results_dir = Path(base_cfg["run"]["output_dir"])
    corpus = Path(base_cfg["data"]["corpus_path"])
    n_paragraphs = "the"
    if corpus.exists():
        with corpus.open("rb") as f:
            n_paragraphs = f"{sum(1 for _ in f):,}"
    model = llm_settings(base_cfg["llm"])["model"] or "not set"

    def ask(question: str, exp: str):
        if not question or not question.strip():
            yield views.render_message("Type a question first, or pick an example.")
            return
        stats = results.load_stats(results_dir).get(exp)
        for up in session.run_question(question, exp, base_cfg):
            if not up.done:
                yield views.render_progress(up.events, up.activity, up.elapsed)
            elif up.error is not None:
                yield views.render_error(up.error, up.events)
            else:
                yield views.render_result(up.record, up.sentences, up.paragraphs, stats)

    with gr.Blocks(title="Research agent with verified answers") as demo:
        gr.HTML(HEADER, padding=False)
        with gr.Tabs():
            with gr.Tab("Ask"):
                with gr.Row(elem_id="dra-ask"):
                    question = gr.Textbox(show_label=False, placeholder="Type your question and press Enter",
                                          scale=6, lines=1, max_lines=4, container=False, autofocus=True)
                    button = gr.Button("Ask", variant="primary", scale=1, min_width=110)
                with gr.Row(elem_id="dra-examples"):
                    gr.HTML("<p class='dra-hint'>Try an example:</p>", padding=False)
                    examples = [(gr.Button(label, size="sm"), text) for label, text in EXAMPLES]
                with gr.Row(elem_id="dra-system"):
                    system = gr.Dropdown([(label, exp) for label, exp, _ in systems], value=systems[0][1],
                                         label="Which system answers", scale=2, min_width=260)
                    with gr.Column(scale=3):
                        hint = gr.HTML(_hint(systems[0][1]), padding=False)
                output = gr.HTML(views.render_empty(), elem_classes="dra-out", padding=False)
            with gr.Tab("Test results") as results_tab:
                table = gr.HTML(results.render_results(results_dir), elem_classes="dra-out", padding=False)
            with gr.Tab("How it works"):
                gr.HTML(views.render_how(model, n_paragraphs), elem_classes="dra-out", padding=False)

        run = dict(fn=ask, inputs=[question, system], outputs=output, show_progress="hidden")
        button.click(**run)
        question.submit(**run)
        for example, text in examples:
            example.click(lambda t=text: t, None, question).then(**run)
        system.change(_hint, system, hint, show_progress="hidden")
        results_tab.select(lambda: results.render_results(results_dir), None, table)
    return demo


def launch(base_cfg: dict, share: bool = False, port: int = 7860):
    import gradio as gr
    demo = build(base_cfg)
    session.warm_up(base_cfg)
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                           font=["system-ui", "Segoe UI", "sans-serif"],
                           font_mono=["Cascadia Mono", "Consolas", "monospace"])
    demo.queue().launch(share=share, server_port=port, theme=theme, css_paths=Path(__file__).with_name("style.css"),
                        footer_links=[])
