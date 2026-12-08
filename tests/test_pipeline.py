import httpx

from rag_kit.pipeline import NO_ANSWER, build_prompt
from rag_kit.providers import FakeEmbedder, OpenAICompatible, tokens
from rag_kit.store import MemoryStore


def test_tokens_drop_stopwords_and_plurals():
    assert tokens("What are the Plans for teams?") == ["plan", "team"]


def test_fake_embeddings_are_normalised_and_deterministic():
    a, b = FakeEmbedder().embed(["refund policy", "refund policy"])
    assert a == b
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9


def test_memory_store_ranks_by_similarity():
    store = MemoryStore()
    store.add("a", ["x", "y"], [[1.0, 0.0], [0.0, 1.0]])
    hits = store.search([0.9, 0.1], k=2)
    assert [h.chunk.content for h in hits] == ["x", "y"]
    assert store.count() == 2
    store.clear()
    assert store.count() == 0


def test_answer_cites_the_right_source(loaded):
    answer = loaded.ask("How much does the Team plan cost per user?")
    assert "8 euros" in answer.text
    assert answer.citations[0].source == "pricing.md"
    assert answer.text.endswith("[1]")


def test_unknown_question_returns_no_answer(pipeline):
    pipeline.ingest("pricing.md", "The Team plan costs 8 euros.")
    answer = pipeline.ask("zebra migration patterns")
    assert answer.text == NO_ANSWER
    assert answer.citations == []


def test_prompt_numbers_sources(loaded):
    hits = loaded.retrieve("refund yearly plan")
    prompt = build_prompt("refund?", hits)
    assert prompt.startswith("Sources:")
    assert "[1] source: refund-policy.md" in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_openai_compatible_client_parses_responses():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                },
            )
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": " Hi [1] "}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url="https://api.example.com/v1", transport=transport)
    client = OpenAICompatible(
        base_url="", api_key="k", chat_model="m", embed_model="e", dim=2, client=http
    )
    assert client.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    result = client.complete("system", "user")
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("Hi [1]", 12, 3)
