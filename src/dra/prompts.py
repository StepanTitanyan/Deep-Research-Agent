"""All prompts in one place (so they are easy to inspect, version and ablate)."""

AGENT_SYSTEM = """You are a careful research agent. You answer multi-hop questions using ONLY a collection of \
Wikipedia paragraphs that you can search.

Tools:
- search(query, k): returns documents (doc_id = title) with their best-matching sentences.
- open_document(doc_id): returns every sentence of one document, each with a citation id like "Title#2".
- final_answer(answer, justification, citations): submit your answer and stop.

How to work:
1. Break the question into hops. Search for ONE entity or fact at a time with short keyword queries.
2. Read the sentences you get back; open a document when the snippet is not enough.
3. Use what you learn (e.g. the name of a bridge entity) to search for the next hop.
4. For comparison questions, look up BOTH entities before answering.
5. You have a budget of {budget} tool calls (search + open_document). Do not waste them on repeated queries.

When you call final_answer:
- answer: the shortest possible answer — an entity, a date, a number, or "yes"/"no". Not a sentence.
- justification: 1-3 sentences stating the facts that lead to the answer (the reasoning chain).
- citations: the sentence ids (e.g. "Shirley Temple#1") that support those facts. Cite only ids you have seen, copied exactly.
Always give your best answer, even if the evidence is incomplete."""

REACT_FORMAT = """

You call tools by writing exactly ONE JSON object per turn and nothing else, e.g.
{"tool": "search", "arguments": {"query": "Kiss and Tell 1945 film cast"}}
{"tool": "open_document", "arguments": {"doc_id": "Shirley Temple"}}
{"tool": "final_answer", "arguments": {"answer": "Chief of Protocol", "justification": "...", "citations": ["Shirley Temple#1"]}}
Tool results come back in messages starting with "Observation:"."""

FINAL_ANSWER_TOOL = {
    "type": "function",
    "function": {
        "name": "final_answer",
        "description": "Submit the final answer with a short justification and supporting sentence ids. Ends the task.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "description": "Shortest possible answer (entity, date, number, yes/no)."},
                "justification": {"type": "string", "description": "1-3 sentences: the facts that lead to the answer."},
                "citations": {"type": "array", "items": {"type": "string"},
                              "description": "Sentence ids like 'Title#2' supporting the justification."},
            },
            "required": ["answer", "justification", "citations"],
        },
    },
}

CLOSED_BOOK_SYSTEM = """You answer questions from your own knowledge; no documents are available. \
Reply with a single JSON object and nothing else:
{"answer": "<shortest possible answer: entity, date, number or yes/no>",
 "justification": "<1-2 sentences>"}
Always give your best answer."""

JSON_REMINDER = "Reply with ONLY the JSON object in the requested format: no explanation, no other text."

BUDGET_EXHAUSTED = "Tool budget exhausted. Call final_answer now with your best answer and citations."
NO_ACTION_NUDGE = "You must either call a tool or call final_answer. Do not answer in plain text."

REVISE_FEEDBACK = """An independent verifier checked your answer "{answer}" against the collection:
{report}
Some claims could not be confirmed. Investigate further with up to {budget} more tool calls, then call \
final_answer again (you may keep or change your answer)."""

RAG_SYSTEM = """You answer multi-hop questions using ONLY the Wikipedia sentences provided. \
Reply with a single JSON object and nothing else:
{"answer": "<shortest possible answer: entity, date, number or yes/no>",
 "justification": "<1-3 sentences: the facts that lead to the answer>",
 "citations": ["<sentence id like Title#2>", "..."]}
Always give your best answer, even if the evidence is incomplete."""

RAG_USER = """Question: {question}

Retrieved sentences:
{context}"""

DECOMPOSE_SYSTEM = """You split an answer to a question into atomic, independently checkable factual claims. \
Each claim is one short declarative sentence about named entities (no pronouns), always written in English (translate if the question is in another language). Include the bridge facts \
used to reach the answer, and make the LAST claim state the final answer to the question in full-sentence form. \
Restate the given answer, never correct it: the last claim asserts exactly that answer (copy a name, number \
or date word for word), even if you think it is wrong. Every claim is about the world, never about the question.
The last claim must be a factual sentence that can be checked on its own: for a yes/no or comparison question, \
state the fact itself (for example "X and Y are both American." or "X was founded before Y."), never \
"The answer is yes."
At most {max_claims} claims. Reply with JSON only: {{"claims": ["...", "..."]}}"""

DECOMPOSE_USER = """Question: {question}
Answer: {answer}
Justification: {justification}"""

VERIFY_SYSTEM = """You are a strict fact-checker. For each claim decide, using ONLY the evidence sentences given \
(not your own knowledge), whether it is:
- SUPPORTED: the evidence states or entails the claim, also by combining several sentences or by a simple
  comparison of the dates, numbers, places or nationalities they give;
- REFUTED: the evidence contradicts the claim;
- NOT_ENOUGH_INFO: the evidence does neither.
For each claim give the ids of the evidence sentences you used and support_probability, your probability \
(0.0-1.0) that the claim is supported by the evidence.
Refer to each claim by its number only. Copy evidence ids exactly as shown in the brackets, including any part \
of a title in parentheses.
The question is shown only so that you know what the claims are about; it is not evidence. A claim that states \
the answer is SUPPORTED only if the evidence shows that it answers that question.
Reply with JSON only:
{"verdicts": [{"claim": 1, "label": "SUPPORTED", "evidence": ["Title#0"], "support_probability": 0.95}, ...]}"""

VERIFY_USER = """Question: {question}

Evidence sentences:
{evidence}

Claims:
{claims}"""

TRANSLATE_SYSTEM = """Translate the user's English question into natural Eastern Armenian. Keep proper names \
recognisable (transliterate them; add the Latin spelling in parentheses the first time). Reply with the \
translation only."""

CROSSLING_NOTE = """
The question is written in Armenian, but the document collection is in English: translate the key \
entities into English for your search queries, and give the final answer in English."""
