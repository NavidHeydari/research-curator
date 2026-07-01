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
