import pytest
import respx
import httpx
from datetime import datetime, timezone

from agents.schemas import PaperData
from config.settings import get_settings


def _make_paper() -> PaperData:
    return PaperData(
        source="arxiv",
        source_id="2401.00001",
        title="Test",
        abstract="A test abstract about agentic AI.",
        url_abs="http://arxiv.org/abs/2401.00001",
        published_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
    )


@respx.mock
def test_embed_query_returns_vector():
    from agents.embedder import EmbedderAgent

    s = get_settings()
    respx.post(f"{s.ollama_base_url}/api/embeddings").mock(
        return_value=httpx.Response(200, json={"embedding": [0.1] * s.ollama_embed_dim})
    )

    agent = EmbedderAgent(s)
    result = agent.embed_query("test query about multi-agent systems")

    assert isinstance(result, list)
    assert len(result) == s.ollama_embed_dim
    assert result[0] == pytest.approx(0.1)


@respx.mock
def test_embed_papers_attaches_embedding():
    from agents.embedder import EmbedderAgent

    s = get_settings()
    respx.post(f"{s.ollama_base_url}/api/embeddings").mock(
        return_value=httpx.Response(200, json={"embedding": [0.5] * s.ollama_embed_dim})
    )

    paper = _make_paper()
    agent = EmbedderAgent(s)
    result = agent.embed_papers([paper])

    assert result[0].embedding is not None
    assert len(result[0].embedding) == s.ollama_embed_dim


@respx.mock
def test_embed_raises_on_connection_error():
    from agents.embedder import EmbedderAgent

    s = get_settings()
    respx.post(f"{s.ollama_base_url}/api/embeddings").mock(
        side_effect=httpx.ConnectError("connection refused")
    )

    agent = EmbedderAgent(s)
    with pytest.raises(ConnectionError, match="Cannot reach Ollama"):
        agent.embed_query("test")
