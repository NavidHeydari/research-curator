import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch


def test_chat_returns_string_answer(mocker):
    from agents.chat import ChatAgent

    mocker.patch("agents.chat.EmbedderAgent").return_value.embed_query.return_value = [0.1] * 768

    mock_paper = MagicMock()
    mock_paper.title = "Multi-Agent Planning"
    mock_paper.abstract = "We study multi-agent planning strategies."
    mock_paper.url_abs = "http://arxiv.org/abs/2401.00002"

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=MagicMock(
        query=MagicMock(return_value=MagicMock(
            order_by=MagicMock(return_value=MagicMock(
                limit=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[mock_paper])))
            ))
        ))
    ))
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mocker.patch("agents.chat.get_session", return_value=mock_ctx)

    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(
        __str__=lambda self: "Multi-agent planning involves coordinating multiple agents."
    )
    mocker.patch("agents.chat.Ollama", return_value=mock_llm)

    agent = ChatAgent()
    answer = agent.chat("What is multi-agent planning?")

    assert isinstance(answer, str)
    assert len(answer) > 0
    mock_llm.complete.assert_called_once()


def test_chat_includes_context_in_prompt(mocker):
    from agents.chat import ChatAgent

    mocker.patch("agents.chat.EmbedderAgent").return_value.embed_query.return_value = [0.1] * 768

    mock_paper = MagicMock()
    mock_paper.title = "Agentic Workflows"
    mock_paper.abstract = "Abstract about agentic workflows."
    mock_paper.url_abs = "http://arxiv.org/abs/2401.00003"

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=MagicMock(
        query=MagicMock(return_value=MagicMock(
            order_by=MagicMock(return_value=MagicMock(
                limit=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[mock_paper])))
            ))
        ))
    ))
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mocker.patch("agents.chat.get_session", return_value=mock_ctx)

    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(__str__=lambda self: "Answer.")
    mocker.patch("agents.chat.Ollama", return_value=mock_llm)

    agent = ChatAgent()
    agent.chat("Tell me about agentic workflows")

    call_args = mock_llm.complete.call_args[0][0]
    assert "Agentic Workflows" in call_args
    assert "Abstract about agentic workflows" in call_args
