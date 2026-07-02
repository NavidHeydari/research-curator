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
        try:
            response = self._llm.complete(prompt)
            return str(response)
        except Exception as exc:
            logger.error("Digest LLM call failed: %s", exc)
            raise
