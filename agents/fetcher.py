import logging
import time
from datetime import datetime, timedelta, timezone

import arxiv

from agents.schemas import PaperData
from config.settings import get_settings

logger = logging.getLogger(__name__)


class FetcherAgent:
    SOURCE = "arxiv"

    def __init__(self, settings=None):
        self._settings = settings or get_settings()

    def fetch(self) -> list[PaperData]:
        s = self._settings
        cutoff = datetime.now(timezone.utc) - timedelta(days=s.arxiv_lookback_days)

        results: list[PaperData] = []
        for category in s.arxiv_categories_list:
            results.extend(self._fetch_category(category, cutoff))
        results.extend(self._fetch_keywords(s.arxiv_keywords_list, cutoff))

        seen: set[str] = set()
        deduped = []
        for p in results:
            if p.source_id not in seen:
                seen.add(p.source_id)
                deduped.append(p)

        logger.info("Fetched %d unique papers from arXiv", len(deduped))
        return deduped

    def _fetch_category(self, category: str, cutoff: datetime) -> list[PaperData]:
        return self._search(f"cat:{category}", cutoff)

    def _fetch_keywords(self, keywords: list[str], cutoff: datetime) -> list[PaperData]:
        query = " OR ".join(f'abs:"{kw}"' for kw in keywords)
        return self._search(query, cutoff)

    def _search(self, query: str, cutoff: datetime, max_retries: int = 3) -> list[PaperData]:
        s = self._settings
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=s.arxiv_max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        for attempt in range(max_retries):
            try:
                papers = []
                for result in client.results(search):
                    published = result.published
                    if published.tzinfo is None:
                        published = published.replace(tzinfo=timezone.utc)
                    if published < cutoff:
                        break
                    papers.append(self._to_paper_data(result))
                return papers
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.error(
                        "arXiv search failed after %d attempts for query '%s': %s",
                        max_retries, query, exc,
                    )
                    return []
                wait = 2 ** attempt
                logger.warning(
                    "arXiv attempt %d failed, retrying in %ds: %s", attempt + 1, wait, exc
                )
                time.sleep(wait)

        return []

    def _to_paper_data(self, result: arxiv.Result) -> PaperData:
        published = result.published
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        return PaperData(
            source=self.SOURCE,
            source_id=result.get_short_id(),
            title=result.title.strip(),
            abstract=result.summary.strip(),
            url_abs=result.entry_id,
            url_pdf=result.pdf_url,
            authors=[str(a) for a in result.authors],
            categories=list(result.categories),
            published_at=published,
        )
