import pytest
from datetime import datetime, timezone
from sqlalchemy.orm import sessionmaker

from agents.schemas import PaperData
from db.models import Paper

pytestmark = pytest.mark.usefixtures("test_engine")


def _make_paper(source_id="2401.99999") -> PaperData:
    return PaperData(
        source="arxiv",
        source_id=source_id,
        title=f"Test Paper {source_id}",
        abstract="Abstract text for testing.",
        url_abs=f"http://arxiv.org/abs/{source_id}",
        url_pdf=f"http://arxiv.org/pdf/{source_id}",
        authors=["Author One"],
        categories=["cs.AI"],
        published_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        embedding=[0.1] * 768,
    )


@pytest.fixture(autouse=True)
def clean_papers(db_session):
    db_session.query(Paper).filter(Paper.source_id.in_(["2401.99999", "2401.99998"])).delete(
        synchronize_session=False
    )
    db_session.commit()
    yield
    db_session.query(Paper).filter(Paper.source_id.in_(["2401.99999", "2401.99998"])).delete(
        synchronize_session=False
    )
    db_session.commit()


def test_index_inserts_new_paper(test_engine):
    from agents.indexer import IndexerAgent

    agent = IndexerAgent(engine=test_engine)
    stats = agent.index([_make_paper("2401.99999")])

    assert stats["ingested"] == 1
    assert stats["skipped"] == 0
    assert stats["failed"] == 0

    Session = sessionmaker(bind=test_engine)
    with Session() as session:
        row = session.query(Paper).filter_by(source_id="2401.99999").first()
    assert row is not None
    assert row.title == "Test Paper 2401.99999"


def test_index_skips_duplicate(test_engine):
    from agents.indexer import IndexerAgent

    agent = IndexerAgent(engine=test_engine)
    paper = _make_paper("2401.99998")

    first = agent.index([paper])
    second = agent.index([paper])

    assert first["ingested"] == 1
    assert second["ingested"] == 0
    assert second["skipped"] == 1


def test_index_returns_stats_with_multiple_papers(test_engine):
    from agents.indexer import IndexerAgent

    agent = IndexerAgent(engine=test_engine)
    stats = agent.index([_make_paper("2401.99999"), _make_paper("2401.99998")])

    assert stats["ingested"] == 2
    assert stats["skipped"] == 0
    assert stats["failed"] == 0
