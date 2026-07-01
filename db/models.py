import uuid
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, String, Text, ARRAY, TIMESTAMP, UniqueConstraint, text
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
    ingested_at = Column(TIMESTAMP(timezone=True), server_default=text("NOW()"))
    embedding = Column(Vector(get_settings().ollama_embed_dim))
