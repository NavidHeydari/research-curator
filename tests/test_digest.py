from datetime import datetime, timezone
from unittest.mock import MagicMock


def test_generate_returns_markdown_string(mocker):
    from agents.digest import DigestAgent
    from db.models import Paper

    mock_paper = MagicMock(spec=Paper)
    mock_paper.title = "Agentic Systems Survey"
    mock_paper.abstract = "A comprehensive survey of agentic systems."
    mock_paper.url_abs = "http://arxiv.org/abs/2401.00001"

    mock_session = MagicMock()
    mock_session.query.return_value.filter.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = [
        mock_paper
    ]

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_session)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mocker.patch("agents.digest.get_session", return_value=mock_ctx)

    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(
        __str__=lambda self: "## Digest\n1. Agentic Systems Survey — Link: http://arxiv.org/abs/2401.00001"
    )
    mocker.patch("agents.digest.Ollama", return_value=mock_llm)

    agent = DigestAgent()
    result = agent.generate(
        start_date=datetime(2026, 7, 1, tzinfo=timezone.utc),
        end_date=datetime(2026, 7, 2, tzinfo=timezone.utc),
    )

    assert isinstance(result, str)
    assert len(result) > 0


def test_generate_returns_no_papers_message(mocker):
    from agents.digest import DigestAgent

    mock_session = MagicMock()
    mock_session.query.return_value.filter.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = []

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_session)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mocker.patch("agents.digest.get_session", return_value=mock_ctx)
    mocker.patch("agents.digest.Ollama")

    agent = DigestAgent()
    result = agent.generate(
        start_date=datetime(2026, 7, 1, tzinfo=timezone.utc),
        end_date=datetime(2026, 7, 2, tzinfo=timezone.utc),
    )

    assert "No papers found" in result
