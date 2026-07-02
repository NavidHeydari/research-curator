import logging
from sqlalchemy import Engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import sessionmaker

from agents.schemas import PaperData
from db.connection import get_engine
from db.models import Paper

logger = logging.getLogger(__name__)


class IndexerAgent:
    def __init__(self, engine: Engine = None):
        self._engine = engine or get_engine()

    def index(self, papers: list[PaperData]) -> dict:
        stats = {"ingested": 0, "skipped": 0, "failed": 0}
        session_factory = sessionmaker(bind=self._engine)

        with session_factory() as session:
            for paper in papers:
                try:
                    with session.begin_nested():
                        inserted = self._upsert(session, paper)
                    if inserted:
                        stats["ingested"] += 1
                    else:
                        stats["skipped"] += 1
                except Exception as exc:
                    logger.error(
                        "Failed to index %s/%s: %s",
                        paper.source, paper.source_id, exc,
                    )
                    stats["failed"] += 1
            session.commit()

        logger.info(
            "Indexing complete — ingested: %d, skipped: %d, failed: %d",
            stats["ingested"], stats["skipped"], stats["failed"],
        )
        return stats

    def _upsert(self, session, paper: PaperData) -> bool:
        stmt = (
            insert(Paper)
            .values(
                source=paper.source,
                source_id=paper.source_id,
                title=paper.title,
                abstract=paper.abstract,
                url_abs=paper.url_abs,
                url_pdf=paper.url_pdf,
                authors=paper.authors,
                categories=paper.categories,
                published_at=paper.published_at,
                embedding=paper.embedding,
            )
            .on_conflict_do_nothing(constraint="uq_papers_source_source_id")
        )
        result = session.execute(stmt)
        return result.rowcount > 0
