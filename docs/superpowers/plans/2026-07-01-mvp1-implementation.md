# Research Curator MVP1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a locally-runnable Python application that fetches AI papers from arXiv, embeds them via Ollama, stores everything in PostgreSQL+pgvector, and exposes a Gradio UI with semantic search, digest generation, and a RAG chatbot.

**Architecture:** Service-layer pattern — each concern is an isolated agent class (`FetcherAgent`, `EmbedderAgent`, `IndexerAgent`, `DigestAgent`, `ChatAgent`). A thin `pipeline.py` orchestrates ingestion. Gradio UI calls agents directly. LlamaIndex provides the Ollama LLM wrapper for DigestAgent and ChatAgent; all vector search is done directly via pgvector+SQLAlchemy to avoid a dual-store problem.

**Tech Stack:** Python 3.11+, arxiv, httpx, SQLAlchemy 2.0, pgvector, Alembic, llama-index-core, llama-index-llms-ollama, Gradio 4+, pydantic-settings, pytest, respx, pytest-mock

## Global Constraints

- Python >= 3.11
- PostgreSQL + pgvector extension must be installed on the VLAN server before running migrations
- Ollama server must have `llama3.2` and `nomic-embed-text` (or configured model) pulled before running pipeline or UI
- All connection strings and model names via `.env` — never hardcoded
- No n8n
- No scheduling in MVP1 — ingestion is `python pipeline.py` (manual)
- `config/settings.py` is the **only** place `os.environ` is read; all other modules import from `get_settings()`
- LlamaIndex used for Ollama LLM wrapper (DigestAgent, ChatAgent); vector search done directly via pgvector SQLAlchemy
- Integration tests require `TEST_POSTGRES_DB` on the VLAN; they are auto-skipped if the DB is unreachable
- Unit tests mock all HTTP (arXiv, Ollama) and require only a `.env` with minimal values

---

## File Map

```
research-curator/
├── config/
│   └── settings.py
├── db/
│   ├── __init__.py
│   ├── models.py
│   ├── connection.py
│   └── migrations/
│       ├── __init__.py
│       ├── env.py
│       ├── script.py.mako
│       └── versions/
│           ├── __init__.py
│           └── 001_initial.py
├── agents/
│   ├── __init__.py
│   ├── schemas.py
│   ├── fetcher.py
│   ├── embedder.py
│   ├── indexer.py
│   ├── digest.py
│   └── chat.py
├── ui/
│   ├── __init__.py
│   └── app.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_fetcher.py
│   ├── test_embedder.py
│   ├── test_indexer.py
│   ├── test_pipeline.py
│   ├── test_digest.py
│   └── test_chat.py
├── pipeline.py
├── alembic.ini
├── requirements.txt
├── .env.example
└── README.md
```

---

## Task 1: Project Scaffold, Configuration, and Shared Schema

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `config/settings.py`
- Create: `agents/schemas.py`
- Create: `tests/__init__.py`, `tests/conftest.py`
- Create: `agents/__init__.py`, `db/__init__.py`, `ui/__init__.py`

**Interfaces:**
- Produces: `get_settings() -> Settings`, `PaperData` dataclass — used by every subsequent task

---

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p config agents db/migrations/versions ui tests
touch config/__init__.py agents/__init__.py db/__init__.py db/migrations/__init__.py db/migrations/versions/__init__.py ui/__init__.py tests/__init__.py
```

- [ ] **Step 2: Write `requirements.txt`**

```
# Data fetching
arxiv>=2.1.0
httpx>=0.27.0

# Database
sqlalchemy>=2.0
alembic>=1.13
psycopg2-binary>=2.9
pgvector>=0.3.0

# LlamaIndex (LLM orchestration)
llama-index-core>=0.10.0
llama-index-llms-ollama>=0.1.2

# UI
gradio>=4.0

# Config
pydantic-settings>=2.0
python-dotenv>=1.0

# Testing
pytest>=8.0
pytest-mock>=3.14
respx>=0.21
```

- [ ] **Step 3: Write `.env.example`**

```ini
# --- Database (VLAN) ---
POSTGRES_HOST=192.168.x.x
POSTGRES_PORT=5432
POSTGRES_DB=research_curator
POSTGRES_USER=curator
POSTGRES_PASSWORD=secret

# --- Ollama (VLAN) ---
OLLAMA_BASE_URL=http://192.168.x.x:11434
OLLAMA_LLM_MODEL=llama3.2
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_EMBED_DIM=768

# --- arXiv Ingestion ---
ARXIV_CATEGORIES=cs.AI,cs.LG
ARXIV_KEYWORDS=agentic,multi-agent,LLM agent,autonomous agents
ARXIV_MAX_RESULTS=100
ARXIV_LOOKBACK_DAYS=1

# --- RAG / UI ---
RAG_TOP_K=5
DIGEST_MAX_PAPERS=20
GRADIO_PORT=7860

# --- Logging ---
LOG_LEVEL=INFO

# --- Test DB ---
TEST_POSTGRES_DB=research_curator_test
```

- [ ] **Step 4: Write failing test for settings**

Create `tests/conftest.py`:

```python
import os
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Minimal env vars for unit tests — integration tests read real .env
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "research_curator")
os.environ.setdefault("POSTGRES_USER", "curator")
os.environ.setdefault("POSTGRES_PASSWORD", "secret")
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")

from config.settings import get_settings
from db.models import Base


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def test_engine(settings):
    url = (
        f"postgresql+psycopg2://{settings.postgres_user}:{settings.postgres_password}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{settings.test_postgres_db}"
    )
    try:
        engine = create_engine(url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Test database not reachable — set POSTGRES_* vars in .env")

    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()

    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def db_session(test_engine):
    Session = sessionmaker(bind=test_engine)
    session = Session()
    yield session
    session.rollback()
    session.close()
```

Create `tests/test_settings.py` (temporary, used only in this task):

```python
from config.settings import get_settings


def test_settings_load():
    s = get_settings()
    assert s.postgres_host is not None
    assert s.ollama_base_url.startswith("http")
    assert s.ollama_embed_dim == 768
    assert "cs.AI" in s.arxiv_categories_list
    assert "agentic" in s.arxiv_keywords_list


def test_database_url_format():
    s = get_settings()
    assert "postgresql+psycopg2://" in s.database_url
    assert s.postgres_host in s.database_url
```

- [ ] **Step 5: Run test — expect FAIL (module not found)**

```bash
pytest tests/test_settings.py -v
```

Expected: `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 6: Write `config/settings.py`**

```python
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Database
    postgres_host: str
    postgres_port: int = 5432
    postgres_db: str = "research_curator"
    postgres_user: str
    postgres_password: str
    test_postgres_db: str = "research_curator_test"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_embed_dim: int = 768

    # arXiv
    arxiv_categories: str = "cs.AI,cs.LG"
    arxiv_keywords: str = "agentic,multi-agent,LLM agent,autonomous agents"
    arxiv_max_results: int = 100
    arxiv_lookback_days: int = 1

    # RAG / UI
    rag_top_k: int = 5
    digest_max_papers: int = 20
    gradio_port: int = 7860

    # Logging
    log_level: str = "INFO"

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def arxiv_categories_list(self) -> list[str]:
        return [c.strip() for c in self.arxiv_categories.split(",")]

    @property
    def arxiv_keywords_list(self) -> list[str]:
        return [k.strip() for k in self.arxiv_keywords.split(",")]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 7: Write `agents/schemas.py`**

```python
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class PaperData:
    source: str
    source_id: str
    title: str
    abstract: str
    url_abs: str
    published_at: datetime
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    url_pdf: Optional[str] = None
    embedding: Optional[list[float]] = None
```

- [ ] **Step 8: Run test — expect PASS**

```bash
pip install -r requirements.txt
pytest tests/test_settings.py -v
```

Expected: `2 passed`

- [ ] **Step 9: Commit**

```bash
git add config/ agents/schemas.py agents/__init__.py db/__init__.py ui/__init__.py tests/ requirements.txt .env.example alembic.ini
git commit -m "feat: project scaffold, settings layer, and shared PaperData schema"
```

---

## Task 2: Database Layer (Models, Connection, Alembic Migration)

**Files:**
- Create: `db/models.py`
- Create: `db/connection.py`
- Create: `alembic.ini`
- Create: `db/migrations/env.py`
- Create: `db/migrations/script.py.mako`
- Create: `db/migrations/versions/001_initial.py`

**Interfaces:**
- Consumes: `get_settings()` from `config.settings`
- Produces: `Paper` ORM model, `get_session()` context manager — used by `IndexerAgent`, `DigestAgent`, `ChatAgent`

---

- [ ] **Step 1: Write failing integration test**

Create `tests/test_db.py`:

```python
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
```

- [ ] **Step 2: Run test — expect SKIP (no test DB)**

```bash
pytest tests/test_db.py -v
```

Expected: `SKIPPED` (DB not reachable) or `FAILED` (table not yet created)

- [ ] **Step 3: Write `db/models.py`**

```python
import uuid
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, String, Text, ARRAY, TIMESTAMP, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase
from config.settings import get_settings


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"
    __table_args__ = (
        UniqueConstraint("source", "source_id", name="uq_papers_source_source_id"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source = Column(String(50), nullable=False)
    source_id = Column(String(100), nullable=False)
    title = Column(Text, nullable=False)
    authors = Column(ARRAY(Text))
    abstract = Column(Text, nullable=False)
    url_abs = Column(Text, nullable=False)
    url_pdf = Column(Text)
    categories = Column(ARRAY(Text))
    published_at = Column(TIMESTAMP(timezone=True), nullable=False)
    ingested_at = Column(TIMESTAMP(timezone=True), server_default="NOW()")
    embedding = Column(Vector(get_settings().ollama_embed_dim))
```

- [ ] **Step 4: Write `db/connection.py`**

```python
from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from config.settings import get_settings


def get_engine():
    return create_engine(get_settings().database_url)


@contextmanager
def get_session() -> Session:
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        engine.dispose()
```

- [ ] **Step 5: Write `alembic.ini`**

```ini
[alembic]
script_location = db/migrations
prepend_sys_path = .

[loggers]
keys = root,sqlalchemy,alembic

[handlers]
keys = console

[formatters]
keys = generic

[logger_root]
level = WARN
handlers = console
qualname =

[logger_sqlalchemy]
level = WARN
handlers =
qualname = sqlalchemy.engine

[logger_alembic]
level = INFO
handlers =
qualname = alembic

[handler_console]
class = StreamHandler
args = (sys.stderr,)
level = NOTSET
formatter = generic

[formatter_generic]
format = %(levelname)-5.5s [%(name)s] %(message)s
datefmt = %H:%M:%S
```

- [ ] **Step 6: Write `db/migrations/env.py`**

```python
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from logging.config import fileConfig
from sqlalchemy import engine_from_config, pool
from alembic import context
from config.settings import get_settings
from db.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

settings = get_settings()
config.set_main_option("sqlalchemy.url", settings.database_url)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
```

- [ ] **Step 7: Write `db/migrations/script.py.mako`**

```mako
"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
${imports if imports else ""}

revision: str = ${repr(up_revision)}
down_revision: Union[str, None] = ${repr(down_revision)}
branch_labels: Union[str, Sequence[str], None] = ${repr(branch_labels)}
depends_on: Union[str, Sequence[str], None] = ${repr(depends_on)}


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    ${downgrades if downgrades else "pass"}
```

- [ ] **Step 8: Write `db/migrations/versions/001_initial.py`**

```python
"""Initial schema: papers table with pgvector

Revision ID: 001
Revises:
Create Date: 2026-07-01
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from config.settings import get_settings

revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    settings = get_settings()
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "papers",
        sa.Column(
            "id",
            sa.UUID(),
            server_default=sa.text("gen_random_uuid()"),
            primary_key=True,
        ),
        sa.Column("source", sa.String(50), nullable=False),
        sa.Column("source_id", sa.String(100), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("authors", sa.ARRAY(sa.Text())),
        sa.Column("abstract", sa.Text(), nullable=False),
        sa.Column("url_abs", sa.Text(), nullable=False),
        sa.Column("url_pdf", sa.Text()),
        sa.Column("categories", sa.ARRAY(sa.Text())),
        sa.Column("published_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column(
            "ingested_at",
            sa.TIMESTAMP(timezone=True),
            server_default=sa.text("NOW()"),
        ),
        sa.Column("embedding", Vector(settings.ollama_embed_dim)),
        sa.UniqueConstraint("source", "source_id", name="uq_papers_source_source_id"),
    )

    op.create_index(
        "ix_papers_embedding_hnsw",
        "papers",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index("ix_papers_published_at", "papers", ["published_at"])


def downgrade() -> None:
    op.drop_table("papers")
    op.execute("DROP EXTENSION IF EXISTS vector")
```

- [ ] **Step 9: Run migration against VLAN DB**

Ensure your `.env` is populated with real VLAN credentials, then:

```bash
alembic upgrade head
```

Expected output:
```
INFO  [alembic.runtime.migration] Running upgrade  -> 001, Initial schema: papers table with pgvector
```

- [ ] **Step 10: Run tests — expect PASS**

```bash
pytest tests/test_db.py -v
```

Expected: `3 passed` (or `3 skipped` if VLAN not reachable)

- [ ] **Step 11: Commit**

```bash
git add db/ alembic.ini
git commit -m "feat: database layer — Paper model, session factory, and initial Alembic migration"
```

---

## Task 3: FetcherAgent

**Files:**
- Create: `agents/fetcher.py`
- Create: `tests/test_fetcher.py`

**Interfaces:**
- Consumes: `Settings` from `config.settings`, `PaperData` from `agents.schemas`
- Produces: `FetcherAgent.fetch() -> list[PaperData]` — consumed by `pipeline.py`

---

- [ ] **Step 1: Write failing unit test**

Create `tests/test_fetcher.py`:

```python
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
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_fetcher.py -v
```

Expected: `ModuleNotFoundError: No module named 'agents.fetcher'`

- [ ] **Step 3: Write `agents/fetcher.py`**

```python
import logging
import time
from datetime import datetime, timedelta, timezone

import arxiv

from agents.schemas import PaperData
from config.settings import get_settings

logger = logging.getLogger(__name__)


class FetcherAgent:
    SOURCE = "arxiv"

    def __init__(self, settings=None):
        self._settings = settings or get_settings()

    def fetch(self) -> list[PaperData]:
        s = self._settings
        cutoff = datetime.now(timezone.utc) - timedelta(days=s.arxiv_lookback_days)

        results: list[PaperData] = []
        for category in s.arxiv_categories_list:
            results.extend(self._fetch_category(category, cutoff))
        results.extend(self._fetch_keywords(s.arxiv_keywords_list, cutoff))

        seen: set[str] = set()
        deduped = []
        for p in results:
            if p.source_id not in seen:
                seen.add(p.source_id)
                deduped.append(p)

        logger.info("Fetched %d unique papers from arXiv", len(deduped))
        return deduped

    def _fetch_category(self, category: str, cutoff: datetime) -> list[PaperData]:
        return self._search(f"cat:{category}", cutoff)

    def _fetch_keywords(self, keywords: list[str], cutoff: datetime) -> list[PaperData]:
        query = " OR ".join(f'abs:"{kw}"' for kw in keywords)
        return self._search(query, cutoff)

    def _search(self, query: str, cutoff: datetime, max_retries: int = 3) -> list[PaperData]:
        s = self._settings
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=s.arxiv_max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        for attempt in range(max_retries):
            try:
                papers = []
                for result in client.results(search):
                    published = result.published
                    if published.tzinfo is None:
                        published = published.replace(tzinfo=timezone.utc)
                    if published < cutoff:
                        break
                    papers.append(self._to_paper_data(result))
                return papers
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.error(
                        "arXiv search failed after %d attempts for query '%s': %s",
                        max_retries, query, exc,
                    )
                    return []
                wait = 2 ** attempt
                logger.warning(
                    "arXiv attempt %d failed, retrying in %ds: %s", attempt + 1, wait, exc
                )
                time.sleep(wait)

        return []

    def _to_paper_data(self, result: arxiv.Result) -> PaperData:
        published = result.published
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        return PaperData(
            source=self.SOURCE,
            source_id=result.get_short_id(),
            title=result.title.strip(),
            abstract=result.summary.strip(),
            url_abs=result.entry_id,
            url_pdf=result.pdf_url,
            authors=[str(a) for a in result.authors],
            categories=list(result.categories),
            published_at=published,
        )
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_fetcher.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/fetcher.py tests/test_fetcher.py
git commit -m "feat: FetcherAgent — arXiv ingestion with retry and in-run deduplication"
```

---

## Task 4: EmbedderAgent

**Files:**
- Create: `agents/embedder.py`
- Create: `tests/test_embedder.py`

**Interfaces:**
- Consumes: `PaperData` from `agents.schemas`, `Settings`
- Produces:
  - `EmbedderAgent.embed_papers(papers: list[PaperData]) -> list[PaperData]` — mutates `embedding` field in place, consumed by `pipeline.py`
  - `EmbedderAgent.embed_query(text: str) -> list[float]` — consumed by `ui/app.py` and `ChatAgent`

---

- [ ] **Step 1: Write failing unit test**

Create `tests/test_embedder.py`:

```python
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
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_embedder.py -v
```

Expected: `ModuleNotFoundError: No module named 'agents.embedder'`

- [ ] **Step 3: Write `agents/embedder.py`**

```python
import logging

import httpx

from agents.schemas import PaperData
from config.settings import get_settings

logger = logging.getLogger(__name__)


class EmbedderAgent:
    def __init__(self, settings=None):
        self._settings = settings or get_settings()

    def embed_papers(self, papers: list[PaperData]) -> list[PaperData]:
        for paper in papers:
            paper.embedding = self._embed_text(paper.abstract)
        return papers

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        s = self._settings
        url = f"{s.ollama_base_url}/api/embeddings"
        try:
            response = httpx.post(
                url,
                json={"model": s.ollama_embed_model, "prompt": text},
                timeout=30.0,
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot reach Ollama at {s.ollama_base_url}. "
                f"Check OLLAMA_BASE_URL in your .env. Original error: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Embedding failed for text starting with '{text[:50]}': {exc}"
            ) from exc
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_embedder.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/embedder.py tests/test_embedder.py
git commit -m "feat: EmbedderAgent — abstract and query embedding via Ollama"
```

---

## Task 5: IndexerAgent

**Files:**
- Create: `agents/indexer.py`
- Create: `tests/test_indexer.py`

**Interfaces:**
- Consumes: `list[PaperData]` (with `embedding` populated), `get_session()` from `db.connection`, `Paper` from `db.models`
- Produces: `IndexerAgent.index(papers: list[PaperData]) -> dict` — returns `{"ingested": N, "skipped": N, "failed": N}`

---

- [ ] **Step 1: Write failing integration test**

Create `tests/test_indexer.py`:

```python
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
```

- [ ] **Step 2: Run test — expect SKIP or FAIL**

```bash
pytest tests/test_indexer.py -v
```

Expected: `SKIPPED` (no DB) or `ModuleNotFoundError`

- [ ] **Step 3: Write `agents/indexer.py`**

```python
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
        Session = sessionmaker(bind=self._engine)

        with Session() as session:
            for paper in papers:
                try:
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
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_indexer.py -v
```

Expected: `3 passed` (or `3 skipped` if VLAN not reachable)

- [ ] **Step 5: Commit**

```bash
git add agents/indexer.py tests/test_indexer.py
git commit -m "feat: IndexerAgent — upsert papers to PostgreSQL with conflict deduplication"
```

---

## Task 6: Pipeline Orchestrator

**Files:**
- Create: `pipeline.py`
- Create: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `FetcherAgent`, `EmbedderAgent`, `IndexerAgent`
- Produces: `run()` — called as `python pipeline.py`

---

- [ ] **Step 1: Write failing test**

Create `tests/test_pipeline.py`:

```python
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
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_pipeline.py -v
```

Expected: `ModuleNotFoundError: No module named 'pipeline'`

- [ ] **Step 3: Write `pipeline.py`**

```python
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
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_pipeline.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_pipeline.py
git commit -m "feat: pipeline orchestrator — fetch → embed → index with error handling"
```

---

## Task 7: DigestAgent

**Files:**
- Create: `agents/digest.py`
- Create: `tests/test_digest.py`

**Interfaces:**
- Consumes: `get_session()`, `Paper` ORM, `Settings`, LlamaIndex `Ollama` LLM
- Produces: `DigestAgent.generate(start_date, end_date, max_papers) -> str` — consumed by `ui/app.py`

---

- [ ] **Step 1: Write failing unit test**

Create `tests/test_digest.py`:

```python
import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch


def test_generate_returns_markdown_string(mocker):
    from agents.digest import DigestAgent
    from db.models import Paper

    mock_paper = MagicMock(spec=Paper)
    mock_paper.title = "Agentic Systems Survey"
    mock_paper.abstract = "A comprehensive survey of agentic systems."
    mock_paper.url_abs = "http://arxiv.org/abs/2401.00001"

    mocker.patch("agents.digest.get_session").__enter__ = MagicMock(return_value=MagicMock(
        query=MagicMock(return_value=MagicMock(
            filter=MagicMock(return_value=MagicMock(
                filter=MagicMock(return_value=MagicMock(
                    order_by=MagicMock(return_value=MagicMock(
                        limit=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[mock_paper])))
                    ))
                ))
            ))
        ))
    ))

    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(__str__=lambda self: "## Digest\n1. Agentic Systems Survey — Link: http://arxiv.org/abs/2401.00001")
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

    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=MagicMock(
        query=MagicMock(return_value=MagicMock(
            filter=MagicMock(return_value=MagicMock(
                filter=MagicMock(return_value=MagicMock(
                    order_by=MagicMock(return_value=MagicMock(
                        limit=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[])))
                    ))
                ))
            ))
        ))
    ))
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mocker.patch("agents.digest.get_session", return_value=mock_ctx)
    mocker.patch("agents.digest.Ollama")

    agent = DigestAgent()
    result = agent.generate(
        start_date=datetime(2026, 7, 1, tzinfo=timezone.utc),
        end_date=datetime(2026, 7, 2, tzinfo=timezone.utc),
    )

    assert "No papers found" in result
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_digest.py -v
```

Expected: `ModuleNotFoundError: No module named 'agents.digest'`

- [ ] **Step 3: Write `agents/digest.py`**

```python
import logging
from datetime import datetime

from llama_index.llms.ollama import Ollama

from config.settings import get_settings
from db.connection import get_session
from db.models import Paper

logger = logging.getLogger(__name__)


class DigestAgent:
    def __init__(self, settings=None):
        self._settings = settings or get_settings()
        self._llm = Ollama(
            model=self._settings.ollama_llm_model,
            base_url=self._settings.ollama_base_url,
        )

    def generate(
        self,
        start_date: datetime,
        end_date: datetime,
        max_papers: int | None = None,
    ) -> str:
        if max_papers is None:
            max_papers = self._settings.digest_max_papers

        papers = self._fetch_papers(start_date, end_date, max_papers)
        if not papers:
            return "No papers found in the selected date range."

        return self._summarize(papers)

    def _fetch_papers(
        self, start_date: datetime, end_date: datetime, max_papers: int
    ) -> list[Paper]:
        with get_session() as session:
            return (
                session.query(Paper)
                .filter(Paper.published_at >= start_date)
                .filter(Paper.published_at <= end_date)
                .order_by(Paper.published_at.desc())
                .limit(max_papers)
                .all()
            )

    def _summarize(self, papers: list[Paper]) -> str:
        context = "\n\n".join(
            f"Title: {p.title}\nAbstract: {p.abstract}\nLink: {p.url_abs}"
            for p in papers
        )
        prompt = (
            f"You are a research curator. Summarize the following {len(papers)} papers "
            "into a concise digest. For each paper write: title, one-sentence summary, and link.\n\n"
            f"{context}"
        )
        response = self._llm.complete(prompt)
        return str(response)
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_digest.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/digest.py tests/test_digest.py
git commit -m "feat: DigestAgent — LLM-powered paper digest via Ollama"
```

---

## Task 8: ChatAgent

**Files:**
- Create: `agents/chat.py`
- Create: `tests/test_chat.py`

**Interfaces:**
- Consumes: `EmbedderAgent.embed_query()`, `get_session()`, `Paper` ORM, LlamaIndex `Ollama` LLM
- Produces: `ChatAgent.chat(question: str) -> str` — consumed by `ui/app.py`

---

- [ ] **Step 1: Write failing unit test**

Create `tests/test_chat.py`:

```python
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
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_chat.py -v
```

Expected: `ModuleNotFoundError: No module named 'agents.chat'`

- [ ] **Step 3: Write `agents/chat.py`**

```python
import logging

from llama_index.llms.ollama import Ollama

from agents.embedder import EmbedderAgent
from config.settings import get_settings
from db.connection import get_session
from db.models import Paper

logger = logging.getLogger(__name__)


class ChatAgent:
    def __init__(self, settings=None):
        self._settings = settings or get_settings()
        self._embedder = EmbedderAgent(self._settings)
        self._llm = Ollama(
            model=self._settings.ollama_llm_model,
            base_url=self._settings.ollama_base_url,
        )

    def chat(self, question: str) -> str:
        s = self._settings
        query_vector = self._embedder.embed_query(question)
        papers = self._retrieve(query_vector, s.rag_top_k)

        if papers:
            context = "\n\n".join(
                f"Title: {p.title}\nAbstract: {p.abstract}\nLink: {p.url_abs}"
                for p in papers
            )
        else:
            context = "No relevant papers found in the knowledge base."

        prompt = (
            "You are a research assistant with access to a curated database of AI papers.\n\n"
            f"Context papers:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer based on the provided context. If the context is insufficient, say so."
        )

        try:
            response = self._llm.complete(prompt)
            return str(response)
        except Exception as exc:
            logger.error("Chat query failed: %s", exc)
            raise

    def _retrieve(self, query_vector: list[float], top_k: int) -> list[Paper]:
        with get_session() as session:
            return (
                session.query(Paper)
                .order_by(Paper.embedding.cosine_distance(query_vector))
                .limit(top_k)
                .all()
            )
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_chat.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/chat.py tests/test_chat.py
git commit -m "feat: ChatAgent — RAG chatbot with pgvector retrieval and Ollama LLM"
```

---

## Task 9: Gradio UI

**Files:**
- Create: `ui/app.py`

**Interfaces:**
- Consumes: `EmbedderAgent`, `DigestAgent`, `ChatAgent`, `get_session()`, `Paper`, `Settings`
- Produces: Gradio web app at `http://localhost:{GRADIO_PORT}` with three tabs

---

- [ ] **Step 1: Write `ui/app.py`**

```python
import logging
from datetime import datetime, timedelta, timezone

import gradio as gr

from agents.chat import ChatAgent
from agents.digest import DigestAgent
from agents.embedder import EmbedderAgent
from config.settings import get_settings
from db.connection import get_session
from db.models import Paper

logger = logging.getLogger(__name__)
settings = get_settings()

embedder = EmbedderAgent(settings)
digest_agent = DigestAgent(settings)
chat_agent = ChatAgent(settings)


def search(query: str, top_k: int) -> str:
    if not query.strip():
        return "Please enter a search query."
    try:
        vector = embedder.embed_query(query)
        with get_session() as session:
            results = (
                session.query(Paper)
                .order_by(Paper.embedding.cosine_distance(vector))
                .limit(int(top_k))
                .all()
            )
        if not results:
            return "No results found. Run the ingestion pipeline first."

        lines = []
        for i, p in enumerate(results, 1):
            cats = ", ".join(p.categories or [])
            lines.append(
                f"**{i}. {p.title}**\n"
                f"Published: {p.published_at.date()} | Categories: {cats}\n\n"
                f"{p.abstract[:400]}...\n\n"
                f"[Abstract]({p.url_abs})"
                + (f" | [PDF]({p.url_pdf})" if p.url_pdf else "")
            )
        return "\n\n---\n\n".join(lines)
    except Exception as exc:
        logger.error("Search error: %s", exc)
        return f"Search error: {exc}"


def generate_digest(start_date: str, end_date: str, max_papers: int) -> str:
    try:
        start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
        return digest_agent.generate(start, end, int(max_papers))
    except ValueError as exc:
        return f"Invalid date format (use YYYY-MM-DD): {exc}"
    except Exception as exc:
        logger.error("Digest error: %s", exc)
        return f"Digest error: {exc}"


def chat(question: str, history: list[list[str]]) -> tuple[str, list[list[str]]]:
    if not question.strip():
        return "", history
    try:
        answer = chat_agent.chat(question)
        history.append([question, answer])
        return "", history
    except Exception as exc:
        logger.error("Chat error: %s", exc)
        history.append([question, f"Error: {exc}"])
        return "", history


today = datetime.now(timezone.utc).date()
default_start = str(today - timedelta(days=7))
default_end = str(today)

with gr.Blocks(title="Research Curator") as demo:
    gr.Markdown("# Research Curator\nAI & Agentic Research Paper Knowledge Base")

    with gr.Tab("Search"):
        gr.Markdown("Semantic search over stored paper abstracts.")
        query_input = gr.Textbox(
            label="Search query",
            placeholder="e.g. multi-agent planning with LLMs",
        )
        top_k_slider = gr.Slider(1, 20, value=settings.rag_top_k, step=1, label="Top K results")
        search_btn = gr.Button("Search", variant="primary")
        search_output = gr.Markdown()
        search_btn.click(search, [query_input, top_k_slider], search_output)
        query_input.submit(search, [query_input, top_k_slider], search_output)

    with gr.Tab("Digest"):
        gr.Markdown("Generate a summarized digest of recent papers using the LLM.")
        start_input = gr.Textbox(label="Start date (YYYY-MM-DD)", value=default_start)
        end_input = gr.Textbox(label="End date (YYYY-MM-DD)", value=default_end)
        max_papers_slider = gr.Slider(5, 50, value=settings.digest_max_papers, step=5, label="Max papers")
        digest_btn = gr.Button("Generate Digest", variant="primary")
        digest_output = gr.Markdown()
        digest_btn.click(generate_digest, [start_input, end_input, max_papers_slider], digest_output)

    with gr.Tab("Chat"):
        gr.Markdown("Ask questions answered via RAG over your stored papers.")
        chatbot = gr.Chatbot(height=400)
        chat_input = gr.Textbox(
            label="Ask a question",
            placeholder="e.g. What are the latest advances in agentic workflows?",
        )
        chat_btn = gr.Button("Ask", variant="primary")
        chat_btn.click(chat, [chat_input, chatbot], [chat_input, chatbot])
        chat_input.submit(chat, [chat_input, chatbot], [chat_input, chatbot])


if __name__ == "__main__":
    logging.basicConfig(level=settings.log_level)
    demo.launch(server_port=settings.gradio_port, show_error=True)
```

- [ ] **Step 2: Launch the UI and verify manually**

```bash
python ui/app.py
```

Expected: Gradio app starts at `http://127.0.0.1:7860`

Verify each tab:
- **Search tab:** Enter "agentic AI", click Search — returns papers or "No results" message (not an error)
- **Digest tab:** Keep default dates, click Generate Digest — returns text or "No papers found" message
- **Chat tab:** Ask "What is multi-agent planning?" — returns an answer or a graceful error if Ollama is unreachable

- [ ] **Step 3: Commit**

```bash
git add ui/app.py ui/__init__.py
git commit -m "feat: Gradio UI — search, digest, and RAG chat tabs"
```

---

## Task 10: README and Final Validation

**Files:**
- Create: `README.md`

---

- [ ] **Step 1: Write `README.md`**

```markdown
# Research Curator — MVP1

Fetches recent AI/agentic research papers from arXiv, stores them in PostgreSQL+pgvector,
and provides semantic search, digest generation, and a RAG chatbot via a Gradio UI.

## Prerequisites

- Python 3.11+
- PostgreSQL with the `vector` extension installed on your VLAN server
- Ollama running on your VLAN server with models pulled:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your VLAN IP, DB credentials, and Ollama URL
   ```

3. **Run database migration**
   ```bash
   alembic upgrade head
   ```

## Usage

**Ingest papers (run manually as needed):**
```bash
python pipeline.py
```

**Launch the UI:**
```bash
python ui/app.py
# Opens at http://localhost:7860
```

## Running Tests

```bash
# Unit tests only (no VLAN required)
pytest tests/ -v -k "not integration"

# All tests including integration (requires VLAN DB)
pytest tests/ -v
```

## Configuration Reference

See `.env.example` for all available settings. Key variables:

| Variable | Default | Description |
|---|---|---|
| `POSTGRES_HOST` | — | VLAN PostgreSQL IP |
| `OLLAMA_BASE_URL` | — | VLAN Ollama server URL |
| `OLLAMA_LLM_MODEL` | `llama3.2` | LLM for digest and chat |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `ARXIV_CATEGORIES` | `cs.AI,cs.LG` | Comma-separated arXiv categories |
| `ARXIV_KEYWORDS` | `agentic,...` | Comma-separated search keywords |
| `ARXIV_LOOKBACK_DAYS` | `1` | How many days back to fetch |
```

- [ ] **Step 2: Run the full test suite**

```bash
pytest tests/ -v
```

Expected: All unit tests pass. Integration tests pass or skip cleanly.

- [ ] **Step 3: Run a full end-to-end ingestion**

```bash
python pipeline.py
```

Expected output (example):
```
INFO pipeline Starting ingestion pipeline
INFO agents.fetcher Fetched 47 unique papers from arXiv
INFO agents.indexer Indexing complete — ingested: 45, skipped: 2, failed: 0
INFO pipeline Pipeline complete — ingested: 45, skipped: 2, failed: 0
```

- [ ] **Step 4: Verify UI with real data**

```bash
python ui/app.py
```

- Search "multi-agent" — returns real papers from DB
- Generate digest for last 7 days — LLM returns summary
- Chat "What are the latest trends in agentic AI?" — RAG answer with paper context

- [ ] **Step 5: Final commit**

```bash
git add README.md
git commit -m "feat: README and end-to-end validation for MVP1"
```
```

---

## Self-Review

**Spec coverage check:**
- Data sources (arXiv) → Task 3 FetcherAgent ✓
- Embedding via Ollama (configurable) → Task 4 EmbedderAgent ✓
- PostgreSQL + pgvector storage → Task 2 DB layer + Task 5 IndexerAgent ✓
- Manual trigger → Task 6 pipeline.py ✓
- Configurable Ollama URL + models → Task 1 settings.py ✓
- Narrow arXiv defaults, configurable → Task 1 settings.py ✓
- Gradio Search tab → Task 9 ✓
- Gradio Digest tab → Task 7 + Task 9 ✓
- Gradio RAG Chat tab → Task 8 + Task 9 ✓
- Error handling per-layer → Tasks 3–9 ✓
- LlamaIndex for LLM → Tasks 7, 8 ✓
- Integration tests skip when DB unreachable → conftest.py ✓
- Unit tests mock HTTP → Tasks 3, 4, 7, 8 ✓

**All spec requirements covered. No placeholders in plan.**
