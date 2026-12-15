"""HTML for the web app. Pure functions; everything from a model or a document is escaped."""
from __future__ import annotations

import html
import json
import re

_CLAIM = {  # verifier label -> css class, icon, words
    "SUPPORTED": ("ok", "✓", "Supported"),
    "REFUTED": ("bad", "✕", "Contradicted"),
    "NOT_ENOUGH_INFO": ("warn", "?", "No support found"),
}
_STATUS = {  # outcome -> css class, icon, headline, what it means
    "passed": ("ok", "✓", "Passed the check", "The checker found a supporting sentence for every claim."),
    "withheld": ("bad", "✕", "Answer withheld",
                 "At least one claim is not supported, so the system does not give an answer."),
    "flagged": ("warn", "!", "Shown with a warning", "Not every claim is supported. Check the claims below."),
    "unchecked": ("neutral", "–", "Not checked", "This system does not check its answers."),
    "check_failed": ("warn", "!", "Check failed", "The checker's reply could not be read, so nothing was verified."),
    "no_answer": ("neutral", "–", "No answer", "The system finished without giving an answer."),
}


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


_PART = r"(?:[^()\[\]]|\([^()]*\))*?"  # title text, one level of parentheses allowed
_ID_REFS = re.compile(rf"\s*[(\[]{_PART}#\d+(?:\s*[,;]{_PART}#\d+)*[)\]]")


def readable(text) -> str:
    """The model's explanation without raw sentence ids such as "(Paul Hindemith#0)"."""
    return _ID_REFS.sub("", str(text or "")).strip()


def status_of(rec: dict) -> str:
    ver = rec.get("verification")
    if rec.get("abstained"):
        return "withheld"
    if not str(rec.get("answer") or "").strip():
        return "no_answer"
    if not ver:
        return "unchecked"
    if ver["verdict"] == "verified":
        return "passed"
    return "flagged" if ver["verdict"] in ("refuted", "unverified") else "check_failed"


# ------------------------------------------------------------------------ evidence
def _split(sid: str) -> tuple[str, str]:
    title, _, n = sid.rpartition("#")
    return (title, n) if title else (sid, "")


def _quote(sid: str, sentences: dict, paragraphs: dict) -> str:
    title, n = _split(sid)
    text = sentences.get(sid)
    where = f"{esc(title)}, sentence {int(n) + 1}" if n.isdigit() else esc(sid)
    body = f"<blockquote>{esc(text)}</blockquote>" if text else ""
    if title not in paragraphs:
        return f"<figure class='source'>{body}<figcaption>{where}</figcaption></figure>"
    marked = " ".join(f"<mark>{esc(t)}</mark>" if i == sid else esc(t) for i, t in paragraphs[title])
    return (f"<figure class='source'>{body}<details><summary>{where} · show paragraph</summary>"
            f"<div class='para'>{marked}</div></details></figure>")


def _claim(i: int, claim: dict, sentences: dict, paragraphs: dict) -> str:
    if claim.get("parse_error"):
        cls, icon, words = "warn", "!", "Could not be checked"
    else:
        cls, icon, words = _CLAIM.get(claim.get("label"), _CLAIM["NOT_ENOUGH_INFO"])
    sources = "".join(_quote(s, sentences, paragraphs) for s in claim.get("evidence", []))
    if not sources:
        sources = "<div class='muted'>The checker named no sentence that supports this.</div>"
    return (f"<li class='claim {cls}'><div class='claim-head'><span class='badge {cls}'><b>{icon}</b> {words}</span>"
            f"<span class='muted'>Claim {i}</span></div><div class='claim-text'>{esc(claim.get('claim'))}</div>"
            f"{sources}</li>")


# ------------------------------------------------------------------------ timeline
def _final_answer(event: dict) -> str | None:
    for call in event.get("tool_calls") or []:
        if call.get("name") == "final_answer":
            try:
                return str(json.loads(call.get("arguments") or "{}").get("answer", ""))
            except (json.JSONDecodeError, AttributeError):
                return ""
    return None


def _steps(events: list[dict]) -> list[tuple[str, str]]:
    """Turn the call log into (who, what happened) lines; the checker's searches are summed up."""
    steps: list[tuple[str, str]] = []
    checks = {"search": 0, "open_document": 0}

    def flush():
        if any(checks.values()):
            steps.append(("check", f"Looked for evidence: {checks['search']} searches, "
                                   f"{checks['open_document']} paragraphs read"))
            checks.update(search=0, open_document=0)

    for e in events:
        if e.get("type") == "tool":
            if e.get("stage") == "verifier":
                checks[e["name"]] = checks.get(e["name"], 0) + 1
                continue
            flush()
            if e["name"] == "search":
                chips = "".join(f"<span class='chip'>{esc(d)}</span>" for d in e.get("docs", []))
                steps.append(("search", f"Searched for <q>{esc(e['args'].get('query'))}</q>"
                                        f"<div class='chips'>{chips or 'No results'}</div>"))
            else:
                title = esc(e["args"].get("doc_id"))
                steps.append(("search", f"Read <span class='chip'>{title}</span>" if e.get("ok")
                              else f"Tried to open <span class='chip'>{title}</span>, which does not exist"))
        elif e.get("type") == "llm":
            tag = e.get("tag")
            if tag in ("verify_decompose", "verify_judge"):
                flush()
                steps.append(("check", "Split the answer into claims" if tag == "verify_decompose"
                              else "Compared each claim with the evidence"))
            elif tag == "rag":
                steps.append(("search", "Wrote an answer from these paragraphs"))
            elif tag == "closed_book":
                steps.append(("search", "Answered from memory, without documents"))
            elif (answer := _final_answer(e)) is not None:
                flush()
                steps.append(("search", f"Gave the answer <strong>{esc(answer)}</strong>"))
    flush()
    return steps


def _timeline(events: list[dict], activity: str = "") -> str:
    who = {"search": "Search", "check": "Check"}
    items = "".join(f"<li class='{k}'><span class='who'>{who[k]}</span><div>{text}</div></li>"
                    for k, text in _steps(events))
    if activity:
        items += f"<li class='now'><span class='who'><span class='spinner'></span></span><div>{esc(activity)}…</div></li>"
    return f"<ol class='timeline'>{items}</ol>"


# ------------------------------------------------------------------------ pages
def render_empty() -> str:
    return ("<section class='panel empty'><h3>Ask a question that needs two facts</h3>"
            "<p>For example: who was someone's teacher, and where was that teacher from? The system searches "
            "Wikipedia paragraphs, answers, and then checks its own answer claim by claim.</p>"
            "<p class='muted'>Pick an example above to see it. Those answers are saved on this laptop, so they "
            "appear at once.</p></section>")


def render_message(text: str) -> str:
    return f"<section class='panel'><p>{esc(text)}</p></section>"


def render_progress(events: list[dict], activity: str, elapsed: float) -> str:
    return (f"<section class='panel' aria-live='polite'><h3>Working <span class='muted'>{elapsed:.0f} s</span></h3>"
            f"{_timeline(events, activity or 'Working')}</section>")


def _reliability(status: str, stats: dict | None) -> str:
    """How far to trust this outcome, from the test run."""
    if not stats:
        return ""
    if status == "passed" and "passed_right" in stats:
        return f"In testing, {stats['passed_right']:.0%} of answers that passed this check were right."
    if status == "withheld" and "withheld_were_right" in stats:
        return (f"The checker is strict: in testing, {stats['withheld_were_right']:.0%} of the answers it "
                "withheld were in fact right.")
    if status == "unchecked":
        return f"In testing, this system answered {stats['right']:.0%} of questions correctly."
    return ""


def render_result(rec: dict, sentences: dict, paragraphs: dict, stats: dict | None = None) -> str:
    status = status_of(rec)
    cls, icon, headline, meaning = _STATUS[status]
    note = _reliability(status, stats)
    if status == "withheld":
        answer = (f"<p class='answer struck-note'>Unconfirmed guess: <span>{esc(rec.get('pre_verifier_answer'))}"
                  "</span></p>")
    elif status == "no_answer":
        answer = ""
    else:
        answer = f"<p class='answer'>{esc(rec.get('answer'))}</p>"
    text = readable(rec.get("justification"))
    why = f"<p class='why'>{esc(text)}</p>" if text else ""
    claims = (rec.get("verification") or {}).get("claims", [])
    failed = [c for c in claims if c.get("label") != "SUPPORTED"]
    missing = ""
    if failed and status in ("withheld", "flagged"):  # the reason, before any detail
        missing = ("<div class='missing'><strong>Could not be confirmed:</strong><ul>"
                   + "".join(f"<li>{esc(c.get('claim'))}</li>" for c in failed) + "</ul></div>")
    out = [f"<section class='panel verdict {cls}'><div class='verdict-head'><span class='badge {cls}'><b>{icon}</b> "
           f"{headline}</span></div>{answer}{why}{missing}<p class='meaning'>{meaning} {note}</p></section>"]

    if claims:
        good = sum(c.get("label") == "SUPPORTED" for c in claims)
        ordered = sorted(enumerate(claims, 1), key=lambda pair: pair[1].get("label") == "SUPPORTED")  # problems first
        items = "".join(_claim(i, c, sentences, paragraphs) for i, c in ordered)
        out.append(f"<section class='panel'><h3>Claims checked <span class='muted'>{good} of {len(claims)} "
                   f"supported</span></h3><ol class='claims'>{items}</ol></section>")
    else:
        sources = "".join(_quote(s, sentences, paragraphs) for s in rec.get("citations", []))
        out.append("<section class='panel'><h3>Sources the system cited</h3>"
                   f"{sources or '<p class=muted>It cited no sentences.</p>'}</section>")

    cost = rec.get("cost", {})
    calls, cached = cost.get("llm_calls", 0), cost.get("cached_calls", 0)
    origin = "Replayed from replies saved on this laptop" if calls and calls == cached else "Run live"
    out.append(f"<details class='panel'><summary>How it got there</summary>{_timeline(rec.get('events', []))}</details>")
    out.append(f"<p class='foot muted'>{origin} · {calls} model calls · {cost.get('tool_calls', 0)} searches and reads "
               f"· {cost.get('total_tokens', 0):,} tokens · about {cost.get('est_wall_s', 0):.0f} s when run live</p>")
    return "".join(out)


def explain_error(e: Exception) -> tuple[str, str]:
    """(headline, what to do) in plain words for the usual failures."""
    text = f"{type(e).__name__}: {e}"
    low = text.lower()
    if "429" in low or "ratelimit" in low or "too many requests" in low:
        return ("The model service is limiting requests",
                "Wait a minute and ask again. The examples run with “Agent + checker” are saved on this laptop.")
    if "missing api key" in low or "missing endpoint" in low or "401" in low or "403" in low:
        return ("The API key is missing or was rejected",
                "Check LLM_API_KEY and LLM_BASE_URL in the .env file, then restart the app.")
    if "connection" in low or "timeout" in low or "timed out" in low:
        return ("The model service did not respond", "Check the internet connection and ask again.")
    if "index" in low or "no such file" in low or "filenotfound" in low:
        return ("The search data is missing", "Run “dra prepare” and “dra index”, then restart the app.")
    return ("Something went wrong while answering", "Ask again. The technical details are below.")


def render_error(e: Exception, events: list[dict]) -> str:
    headline, advice = explain_error(e)
    steps = f"<details><summary>Steps before it stopped</summary>{_timeline(events)}</details>" if events else ""
    return (f"<section class='panel verdict bad'><div class='verdict-head'><span class='badge bad'><b>!</b> "
            f"{esc(headline)}</span></div><p>{esc(advice)}</p><details><summary>Technical details</summary>"
            f"<pre>{esc(f'{type(e).__name__}: {e}'[:800])}</pre></details>{steps}</section>")


def render_how(model: str, n_paragraphs: str) -> str:
    return f"""<section class='panel'><h3>Two parts: one answers, one checks</h3>
<ol class='flow'>
<li><b>Search</b><span>An agent searches {esc(n_paragraphs)} Wikipedia paragraphs and reads the ones it needs, up to
8 searches and reads per question.</span></li>
<li><b>Answer</b><span>It gives a short answer and names the sentences it used.</span></li>
<li><b>Split</b><span>The checker breaks the answer into small claims.</span></li>
<li><b>Check</b><span>It searches again for each claim and marks it supported, contradicted or not found.</span></li>
<li><b>Decide</b><span>If any claim lacks support, the answer is withheld.</span></li>
</ol></section>
<section class='panel'><h3>What the labels mean</h3><dl>
<dt><span class='badge ok'><b>✓</b> Passed the check</span></dt><dd>Every claim has a supporting sentence. The checker
is a model too, so it can still be wrong.</dd>
<dt><span class='badge bad'><b>✕</b> Answer withheld</span></dt><dd>Some claim lacks support. The answer may still be
right.</dd>
<dt><span class='badge neutral'><b>–</b> Not checked</span></dt><dd>The chosen system has no checker.</dd>
</dl></section>
<section class='panel'><h3>Limits</h3><p>Answers come only from a fixed set of Wikipedia paragraphs used by the HotpotQA
benchmark, so recent events are not covered. Model used: <code>{esc(model)}</code>.</p></section>"""
