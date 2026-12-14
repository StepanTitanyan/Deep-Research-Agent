"""Unit tests for the hotpot_verified scorer and verify() (run inside a NeMo Gym 0.7.0 env)."""
from unittest.mock import MagicMock

import pytest

from nemo_gym.openai_utils import (NeMoGymResponse, NeMoGymResponseFunctionToolCall,
                                   NeMoGymResponseOutputMessage, NeMoGymResponseOutputText)
from nemo_gym.server_utils import ServerClient

from app import (HotpotVerifiedConfig, HotpotVerifiedResourcesServer, HotpotVerifiedVerifyRequest,
                 score_output)

SF = [["Kiss and Tell (1945 film)", 0], ["Shirley Temple", 1]]


def _response(text, n_calls=2):
    out = [NeMoGymResponseFunctionToolCall(arguments='{"query": "x"}', call_id=f"c{i}", name="search")
           for i in range(n_calls)]
    out.append(NeMoGymResponseOutputMessage(id="m", role="assistant", status="completed", type="message",
               content=[NeMoGymResponseOutputText(annotations=[], text=text, type="output_text")]))
    return NeMoGymResponse(id="r", created_at=0.0, model="m", object="response", output=out,
                           parallel_tool_calls=False, tool_choice="auto", tools=[])


def test_score_correct_with_citations():
    s = score_output('{"answer": "Chief of Protocol", "citations": ["Shirley Temple#1", "Foo#0"]}', 3,
                     "Chief of Protocol", SF)
    assert s["is_correct_strict"] == 1.0 and s["citation_precision"] == 0.5 and s["citation_recall"] == 0.5


def test_score_wrong_and_missing():
    assert score_output('{"answer": "Ambassador"}', 0, "Chief of Protocol", SF)["reward"] == 0.0
    assert score_output("no json here", 0, "yes", SF)["extracted_answer"] is None


def test_citation_weight():
    s = score_output('{"answer": "Chief of Protocol", "citations": ["Foo#0"]}', 1, "Chief of Protocol", SF, w=0.5)
    assert s["reward"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_verify_endpoint():
    server = HotpotVerifiedResourcesServer(
        config=HotpotVerifiedConfig(host="0.0.0.0", port=8080, entrypoint="", name=""),
        server_client=MagicMock(spec=ServerClient))
    body = HotpotVerifiedVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "q"}]},
        response=_response('{"answer": "Chief of Protocol", "citations": ["Shirley Temple#1"]}'),
        expected_answer="Chief of Protocol", supporting_facts=SF)
    r = await server.verify(body)
    assert r.reward == 1.0 and r.n_tool_calls == 2 and r.citation_precision == 1.0
