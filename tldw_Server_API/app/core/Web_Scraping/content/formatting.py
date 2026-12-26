from collections.abc import Callable

from bs4 import BeautifulSoup
from loguru import logger as logging


def convert_html_to_markdown(html: str) -> str:
    """Convert raw HTML to Markdown-friendly plain text."""
    logging.info("Converting HTML to Markdown")
    soup = BeautifulSoup(html, "html.parser")
    for para in soup.find_all("p"):
        para.append("\n")
    return soup.get_text(separator="\n\n")


def convert_extracted_html(article: dict[str, object], convert: Callable[[str], str]) -> None:
    """Convert explicitly declared HTML once. Extractors otherwise return ready-to-use text."""
    if not article.get("extraction_successful") or not article.get("content"):
        return
    media_type = str(article.get("content_type", "")).partition(";")[0].strip().lower()
    if media_type in {"text/html", "application/xhtml+xml", "html"}:
        article["content"] = convert(str(article["content"]))
        article["content_type"] = "text/plain"
