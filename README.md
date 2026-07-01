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
