from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import pytest

from agents.schemas import PaperData


def _make_arxiv_result(entry_id="http://arxiv.org/abs/2401.12345v1"):
    import arxiv
    result = MagicMock(spec=arxiv.Result)
    result.entry_id = entry_id
    result.get_short_id.return_value = entry_id.split("/abs/")[-1]
    result.title = "Test Paper on Agentic AI"
    result.summary = "This paper studies agentic AI systems in depth."
    result.authors = [MagicMock(__str__=lambda self: "Jane Doe")]
    result.categories = ["cs.AI", "cs.LG"]
    result.pdf_url = "http://arxiv.org/pdf/2401.12345v1"
    result.published = datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc)
    return result


def test_fetch_returns_paper_data_list():
    from agents.fetcher import FetcherAgent

    with patch("agents.fetcher.arxiv.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.results.return_value = iter([_make_arxiv_result()])

        agent = FetcherAgent()
        papers = agent.fetch()

    assert isinstance(papers, list)
    assert len(papers) >= 1
    p = papers[0]
    assert isinstance(p, PaperData)
    assert p.source == "arxiv"
    assert p.source_id == "2401.12345v1"
    assert p.title == "Test Paper on Agentic AI"
    assert p.abstract == "This paper studies agentic AI systems in depth."
    assert p.url_abs == "http://arxiv.org/abs/2401.12345v1"
    assert p.published_at.tzinfo is not None


def test_fetch_deduplicates_within_run():
    from agents.fetcher import FetcherAgent

    duplicate = _make_arxiv_result("http://arxiv.org/abs/2401.12345v1")

    with patch("agents.fetcher.arxiv.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        # Return same paper twice (simulating category + keyword overlap)
        mock_client.results.return_value = iter([duplicate])

        agent = FetcherAgent()
        agent._fetch_keywords = MagicMock(return_value=[
            PaperData(
                source="arxiv",
                source_id="2401.12345v1",
                title="Test Paper on Agentic AI",
                abstract="Abstract.",
                url_abs="http://arxiv.org/abs/2401.12345v1",
                published_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
            )
        ])
        papers = agent.fetch()

    ids = [p.source_id for p in papers]
    assert len(ids) == len(set(ids)), "Duplicate source_ids found"


def test_fetch_returns_empty_on_api_failure():
    from agents.fetcher import FetcherAgent

    with patch("agents.fetcher.arxiv.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.results.side_effect = Exception("arXiv API down")

        agent = FetcherAgent()
        papers = agent.fetch()

    assert papers == []
