import pytest
from sqlalchemy import text, inspect

pytestmark = pytest.mark.usefixtures("test_engine")


def test_papers_table_exists(test_engine):
    inspector = inspect(test_engine)
    assert "papers" in inspector.get_table_names()


def test_papers_table_has_required_columns(test_engine):
    inspector = inspect(test_engine)
    columns = {col["name"] for col in inspector.get_columns("papers")}
    assert {"id", "source", "source_id", "title", "abstract", "url_abs",
            "published_at", "embedding"}.issubset(columns)


def test_unique_constraint_exists(test_engine):
    inspector = inspect(test_engine)
    unique_constraints = inspector.get_unique_constraints("papers")
    names = {uc["name"] for uc in unique_constraints}
    assert "uq_papers_source_source_id" in names
