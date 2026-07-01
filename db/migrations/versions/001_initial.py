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
