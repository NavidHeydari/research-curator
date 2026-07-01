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
