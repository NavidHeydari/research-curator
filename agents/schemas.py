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
