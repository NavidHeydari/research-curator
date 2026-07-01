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
