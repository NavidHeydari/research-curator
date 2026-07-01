import logging
import sys

from config.settings import get_settings
from agents.fetcher import FetcherAgent
from agents.embedder import EmbedderAgent
from agents.indexer import IndexerAgent

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


def run() -> None:
    logger.info("Starting ingestion pipeline")
    s = get_settings()

    fetcher = FetcherAgent(s)
    embedder = EmbedderAgent(s)
    indexer = IndexerAgent()

    try:
        papers = fetcher.fetch()
        if not papers:
            logger.info("No new papers found — pipeline complete")
            return

        logger.info("Embedding %d papers", len(papers))
        papers = embedder.embed_papers(papers)

        stats = indexer.index(papers)
        logger.info(
            "Pipeline complete — ingested: %d, skipped: %d, failed: %d",
            stats["ingested"], stats["skipped"], stats["failed"],
        )
    except ConnectionError as exc:
        logger.error("Connection failed: %s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.error("Pipeline failed unexpectedly: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    run()
