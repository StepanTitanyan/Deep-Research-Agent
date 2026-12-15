"""The web app's page builders and progress wrappers (no Gradio server needed)."""
from dra.ui import results, session, views


def _record(**kw):
    rec = {"answer": "German", "pre_verifier_answer": "German", "abstained": False, "justification": "Because.",
           "citations": ["Paul Hindemith#0"], "events": [], "cost": {"llm_calls": 2, "cached_calls": 2},
           "verification": {"verdict": "verified", "claims": [
               {"claim": "Hindemith was German.", "label": "SUPPORTED", "evidence": ["Paul Hindemith#0"]}]}}
    rec.update(kw)
    return rec


def test_status_covers_each_outcome():
    assert views.status_of(_record()) == "passed"
    assert views.status_of(_record(abstained=True, answer="")) == "withheld"
    assert views.status_of(_record(verification=None)) == "unchecked"
    assert views.status_of(_record(answer="")) == "no_answer"
    assert views.status_of(_record(verification={"verdict": "unverified", "claims": []})) == "flagged"
    assert views.status_of(_record(verification={"verdict": "error", "claims": []})) == "check_failed"


def test_each_claim_is_shown_with_its_sentence():
    page = views.render_result(_record(), {"Paul Hindemith#0": "Hindemith was a German composer."},
                               {"Paul Hindemith": [("Paul Hindemith#0", "Hindemith was a German composer.")]})
    assert "Passed the check" in page and "1 of 1 supported" in page
    assert "Hindemith was a German composer." in page and "Paul Hindemith, sentence 1" in page
    assert "Replayed from replies saved" in page


def test_withheld_answer_is_marked_as_a_guess():
    page = views.render_result(_record(abstained=True, answer="", pre_verifier_answer="Sandusky"), {}, {})
    assert "Answer withheld" in page and "Unconfirmed guess" in page and "Sandusky" in page
    assert "class='answer'>" not in page  # never styled like a confirmed answer


def test_model_and_document_text_is_escaped():
    bad = "<img src=x onerror=alert(1)>"
    events = [{"type": "tool", "stage": "agent", "name": "search", "args": {"query": bad}, "docs": [bad], "ok": True}]
    rec = _record(answer=bad, justification=bad, events=events,
                  verification={"verdict": "verified", "claims": [
                      {"claim": bad, "label": "SUPPORTED", "evidence": [f"{bad}#0"]}]})
    page = views.render_result(rec, {f"{bad}#0": bad}, {bad: [(f"{bad}#0", bad)]})
    assert "<img" not in page
    assert "<img" not in views.render_progress(events, bad, 1.0)


def test_timeline_sums_up_the_checker_searches():
    events = [{"type": "llm", "tag": "verify_decompose"},
              {"type": "tool", "stage": "verifier", "name": "search", "args": {}, "docs": []},
              {"type": "tool", "stage": "verifier", "name": "open_document", "args": {}, "docs": []},
              {"type": "llm", "tag": "verify_judge"}]
    page = views.render_progress(events, "", 0)
    assert "1 searches, 1 paragraphs read" in page


def test_rate_limit_is_explained_in_plain_words():
    headline, advice = views.explain_error(RuntimeError("Error code: 429 - Too Many Requests"))
    assert "limiting" in headline and "Wait" in advice


def test_partial_runs_are_left_out_of_the_results(tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "summary.csv").write_text(
        "exp,n_questions,correct,correct_lo,correct_hi,hallucinated,abstained,total_tokens,est_wall_s,pre_verifier_acc\n"
        "agentic_verify,200,0.44,0.37,0.51,0.17,0.39,9994,11,0.67\n"
        "rag,13,0.9,0.8,1.0,0.1,0,900,2,\n", encoding="utf-8")
    stats = results.load_stats(tmp_path)
    assert list(stats) == ["agentic_verify"]
    assert round(stats["agentic_verify"]["passed_right"], 2) == 0.72
    assert round(stats["agentic_verify"]["withheld_were_right"], 2) == 0.59
    assert "Outcomes on 200" in results.render_results(tmp_path)


def test_question_ids_keep_exact_text():
    assert session.question_id("Are both  A and B?") != session.question_id("Are both A and B?")


def test_withheld_answer_names_the_failed_claim_first():
    claims = [{"claim": "Good one.", "label": "SUPPORTED", "evidence": []},
              {"claim": "Bad one.", "label": "NOT_ENOUGH_INFO", "evidence": []}]
    page = views.render_result(_record(abstained=True, answer="",
                                       verification={"verdict": "unverified", "claims": claims}), {}, {})
    assert "Could not be confirmed" in page
    assert page.index("Bad one.") < page.index("Good one.")


def test_raw_sentence_ids_are_removed_from_the_explanation():
    assert views.readable("A was German (Paul Hindemith#0).") == "A was German."
    assert views.readable("Released then [Kiss and Tell (1945 film)#0, A#1] here.") == "Released then here."
    assert views.readable("Item #1 (the first) stays.") == "Item #1 (the first) stays."
