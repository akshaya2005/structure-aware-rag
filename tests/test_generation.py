"""Generation contract, provenance, context budget, and HTTP integration checks."""
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag.benchmark import EvalQuestion
from rag.chunking import Chunk
from rag.generation import (ChatClient, GenerationConfig, GenerationError,
    answer_question, generate_answer, prepare_context, validate_answer)


def chunk(cid="c1", text="The dataset contains 100 examples."):
    return Chunk("paper", cid, "paragraph", "Data", ("u1",), text, len(text.split()))


def response(answer="100", citations=None, unanswerable=False):
    return json.dumps({"answer": answer, "unanswerable": unanswerable,
                       "citations": ["c1"] if citations is None else citations})


@pytest.mark.parametrize("provider", ["ollama", "vllm"])
def test_real_http_contract_and_source_provenance(provider):
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is False
        assert "SECRET_GOLD_LABEL" not in json.dumps(body)
        if provider == "ollama":
            assert request.url.path == "/api/chat"
            assert body["format"]["properties"]["citations"]["items"]["enum"] == ["c1"]
            return httpx.Response(200, json={"done": True, "message": {"content": response()}, "eval_count": 12})
        assert request.url.path == "/v1/chat/completions"
        assert body["response_format"]["type"] == "json_schema"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": response()}}],
                                        "usage": {"completion_tokens": 12}})
    class Retriever:
        def retrieve_batch(self, questions, k):
            return [[chunk()]]
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = ChatClient(GenerationConfig("test", provider=provider,
                            base_url="http://localhost" + ("/v1" if provider == "vllm" else "")), http)
        q = EvalQuestion("paper", "q", "How many examples?", frozenset({"SECRET_GOLD_LABEL"}), "unknown", "text")
        result = answer_question(q, Retriever(), client, 5)
    assert result["answer"] == "100" and result["status"] == "ok"
    assert result["sources"][0]["text"] == chunk().text
    assert result["sources"][0]["paper_id"] == "paper"
    assert result["end_to_end_seconds"] >= result["retrieval_seconds"]


@pytest.mark.parametrize("raw", [
    response(citations=["invented"]), response(citations=[]),
    response(answer="unanswerable"), response(answer="unanswerable", unanswerable=True),
    '{"answer":"100","unanswerable":"false","citations":["c1"]}', "not JSON",
])
def test_invalid_or_fabricated_citations_are_rejected(raw):
    with pytest.raises(GenerationError):
        validate_answer(raw, [chunk()])


def test_valid_abstention_and_duplicate_citation_handling():
    result = validate_answer(response("unanswerable", [], True), [chunk()])
    assert result["unanswerable"] and result["sources"] == []
    result = validate_answer(response(citations=["c1", "c1"]), [chunk()])
    assert result["citations"] == ["c1"]
    assert len(result["sources"]) == 1


def test_budget_keeps_whole_ranked_chunks_and_empty_context_skips_server():
    config = GenerationConfig("test", context_window=2048, max_tokens=64)
    chosen, size = prepare_context("Question?", [chunk(), chunk("huge", "x" * 5000), chunk("small")], config)
    assert [c.chunk_id for c in chosen] == ["c1"]
    assert size <= config.context_window - config.max_tokens - 512
    def unexpected(request):
        pytest.fail("empty context should not contact the LLM")
    with httpx.Client(transport=httpx.MockTransport(unexpected)) as http:
        result = generate_answer("Question?", [], ChatClient(config, http))
    assert result["status"] == "no_context" and result["answer"] == "unanswerable"
    with pytest.raises(ValueError, match="budget"):
        prepare_context("x" * 5000, [], config)


def test_omitted_chunk_cannot_be_cited():
    def handler(request):
        return httpx.Response(200, json={"done": True, "message": {"content": response(citations=["huge"])}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = ChatClient(GenerationConfig("test", context_window=2048, max_tokens=64), http)
        with pytest.raises(GenerationError, match="not provided"):
            generate_answer("Question?", [chunk(), chunk("huge", "x" * 5000)], client)


def test_server_errors_are_not_reported_as_unanswerable():
    class Retriever:
        def retrieve_batch(self, questions, k):
            return [[chunk()]]
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(503))) as http:
        result = answer_question(EvalQuestion("paper", "q", "question", frozenset(), "unknown", "text"),
                                 Retriever(), ChatClient(GenerationConfig("test"), http), 5)
    assert result["status"] == "error"
    assert result["answer"] == "" and result["unanswerable"] is None


def test_truncated_generation_is_rejected():
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
        "done": True, "done_reason": "length", "message": {"content": response()}}))) as http:
        with pytest.raises(GenerationError, match="truncated"):
            generate_answer("Question?", [chunk()], ChatClient(GenerationConfig("test"), http))


def test_hotpot_cli_records_article_provenance_and_scores_answers(tmp_path, monkeypatch):
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_qa
    from rag.chunking import RegexTokenizer
    data = [{"_id": "hotpot-question", "question": "How many training examples are in Atlas?", "answer": "128",
             "context": [["Atlas article", ["Atlas has 128 training examples."]]],
             "supporting_facts": [["Atlas article", 0]]}]
    gold, out = tmp_path / "gold.json", tmp_path / "answers.json"
    gold.write_text(json.dumps(data))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None, __version__="test"))
    monkeypatch.setattr(run_qa, "HFTokenizer", RegexTokenizer)
    monkeypatch.setattr(sys, "argv", ["run_qa.py", "--dataset", "hotpot", "--json", str(gold),
                                     "--retrievers", "bm25", "--limit", "1", "--output", str(out)])
    def handler(request):
        return httpx.Response(200, json={"done": True, "message": {"content": response(
            answer="128", citations=["hotpot-question::chunk::0"])}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        monkeypatch.setattr(run_qa, "ChatClient", lambda config: ChatClient(config, http))
        run_qa.main()
    report = json.loads(out.read_text())
    prediction = report["systems"]["bm25"]["predictions"]["hotpot-question"]
    assert prediction["sources"][0]["document_id"] == "Atlas article"
    assert prediction["sources"][0]["text"] == "Atlas has 128 training examples."
    assert report["systems"]["bm25"]["summary"]["answer_f1"] == 1
