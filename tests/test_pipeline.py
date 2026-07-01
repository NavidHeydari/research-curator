import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone

from agents.schemas import PaperData


def _make_paper(source_id="2401.00001") -> PaperData:
    return PaperData(
        source="arxiv",
        source_id=source_id,
        title="Pipeline Test Paper",
        abstract="Abstract.",
        url_abs=f"http://arxiv.org/abs/{source_id}",
        published_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        embedding=[0.1] * 768,
    )


def test_pipeline_calls_agents_in_order():
    with (
        patch("pipeline.FetcherAgent") as mock_fetcher_cls,
        patch("pipeline.EmbedderAgent") as mock_embedder_cls,
        patch("pipeline.IndexerAgent") as mock_indexer_cls,
    ):
        paper = _make_paper()
        mock_fetcher = MagicMock()
        mock_fetcher.fetch.return_value = [paper]
        mock_fetcher_cls.return_value = mock_fetcher

        mock_embedder = MagicMock()
        mock_embedder.embed_papers.return_value = [paper]
        mock_embedder_cls.return_value = mock_embedder

        mock_indexer = MagicMock()
        mock_indexer.index.return_value = {"ingested": 1, "skipped": 0, "failed": 0}
        mock_indexer_cls.return_value = mock_indexer

        from pipeline import run
        run()

        mock_fetcher.fetch.assert_called_once()
        mock_embedder.embed_papers.assert_called_once_with([paper])
        mock_indexer.index.assert_called_once_with([paper])


def test_pipeline_exits_on_connection_error():
    import sys
    with (
        patch("pipeline.FetcherAgent") as mock_fetcher_cls,
        patch("pipeline.EmbedderAgent") as mock_embedder_cls,
        patch("pipeline.IndexerAgent"),
    ):
        mock_fetcher = MagicMock()
        mock_fetcher.fetch.return_value = [_make_paper()]
        mock_fetcher_cls.return_value = mock_fetcher

        mock_embedder = MagicMock()
        mock_embedder.embed_papers.side_effect = ConnectionError("Ollama unreachable")
        mock_embedder_cls.return_value = mock_embedder

        with pytest.raises(SystemExit) as exc_info:
            from pipeline import run
            run()

        assert exc_info.value.code == 1


def test_pipeline_handles_empty_fetch():
    with (
        patch("pipeline.FetcherAgent") as mock_fetcher_cls,
        patch("pipeline.EmbedderAgent") as mock_embedder_cls,
        patch("pipeline.IndexerAgent") as mock_indexer_cls,
    ):
        mock_fetcher = MagicMock()
        mock_fetcher.fetch.return_value = []
        mock_fetcher_cls.return_value = mock_fetcher

        from pipeline import run
        run()

        mock_embedder_cls.return_value.embed_papers.assert_not_called()
        mock_indexer_cls.return_value.index.assert_not_called()
