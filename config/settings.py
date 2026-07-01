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
