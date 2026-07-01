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
