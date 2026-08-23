"""
Web page extractor using requests + BeautifulSoup.

Fetches HTML from a URL, strips navigation/footer/sidebar elements,
keeps main content, and extracts the title from <title> or <h1>.
Handles unreachable URLs gracefully.
"""

from datetime import datetime, timezone
from typing import Optional

import requests
from bs4 import BeautifulSoup
from loguru import logger

from src.ingestion.extractors.base import BaseExtractor
from src.models import Document, SourceType

STRIP_TAGS = ["nav", "footer", "sidebar", "header", "aside", "script", "style"]


class WebExtractor(BaseExtractor):
    """Extracts main text content from web pages."""

    def extract(self, source_path: str) -> Document:
        """Fetch a URL and extract the main text content.

        Args:
            source_path: The URL to fetch.

        Returns:
            Document with cleaned web page text.

        Raises:
            ValueError: If the URL is unreachable or returns no content.
        """
        response = self._fetch_page(source_path)
        soup = BeautifulSoup(response.text, "html.parser")
        self._strip_non_content(soup)
        raw_content = self._extract_main_content(soup)

        if not raw_content.strip():
            logger.warning("No content extracted from URL: {}", source_path)
            raise ValueError(f"No content extracted from URL: '{source_path}'")

        title = self._extract_title(soup, source_path)
        last_modified = self._parse_last_modified(response)

        return Document(
            source_type=SourceType.WEB,
            source_path=source_path,
            title=title,
            raw_content=raw_content,
            last_modified=last_modified,
            metadata={"content_type": response.headers.get("Content-Type", "")},
        )

    def _fetch_page(self, url: str) -> requests.Response:
        """Fetch the URL with a timeout and raise on HTTP errors.

        Raises:
            ValueError: If the URL is unreachable or returns an error.
        """
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response
        except requests.ConnectionError as e:
            logger.error("Cannot reach URL {}: {}", url, e)
            raise ValueError(f"Cannot reach URL '{url}': {e}") from e
        except requests.Timeout as e:
            logger.error("Timeout fetching URL {}: {}", url, e)
            raise ValueError(f"Timeout fetching URL '{url}'") from e
        except requests.HTTPError as e:
            logger.error("HTTP error for URL {}: {}", url, e)
            raise ValueError(f"HTTP error for URL '{url}': {e}") from e

    def _strip_non_content(self, soup: BeautifulSoup) -> None:
        """Remove nav, footer, sidebar, and other non-content tags in place."""
        for tag_name in STRIP_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """Extract text from <main> or <article>, falling back to <body>."""
        main = soup.find("main") or soup.find("article") or soup.find("body")
        if not main:
            return soup.get_text(separator="\n", strip=True)
        return main.get_text(separator="\n", strip=True)

    def _extract_title(self, soup: BeautifulSoup, url: str) -> str:
        """Get the page title from <title>, then <h1>, then the URL."""
        title_tag = soup.find("title")
        if title_tag and title_tag.string and title_tag.string.strip():
            return title_tag.string.strip()
        h1_tag = soup.find("h1")
        if h1_tag and h1_tag.get_text(strip=True):
            return h1_tag.get_text(strip=True)
        return url

    def _parse_last_modified(self, response: requests.Response) -> datetime:
        """Parse the Last-Modified HTTP header into a datetime."""
        last_mod = response.headers.get("Last-Modified")
        if last_mod:
            return self._parse_http_date(last_mod)
        return datetime.now(tz=timezone.utc)

    def _parse_http_date(self, date_str: str) -> datetime:
        """Parse an HTTP-date string (RFC 7231 format) to datetime."""
        from email.utils import parsedate_to_datetime
        try:
            return parsedate_to_datetime(date_str)
        except (ValueError, TypeError):
            return datetime.now(tz=timezone.utc)
