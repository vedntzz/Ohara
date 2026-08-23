"""
Citation parser for LLM-generated answers.

Extracts [SOURCE: chunk_id] markers from generated text, maps them
to retrieved chunks, and builds Citation objects with provenance info.
"""

import re
from typing import Dict, List, Tuple

from loguru import logger

from src.models import Citation, RetrievalResult

CITATION_PATTERN = re.compile(r'\[SOURCE:\s*([^\]]+)\]')


def parse_citations(
    raw_text: str,
    chunks: List[RetrievalResult],
) -> Tuple[str, List[Citation]]:
    """Parse citation markers from generated text and build Citation objects.

    Args:
        raw_text: LLM output containing [SOURCE: chunk_id] markers.
        chunks: Retrieved chunks used as context for generation.

    Returns:
        Tuple of (cleaned_text, citations) where cleaned_text has
        markers stripped and citations maps claims to source chunks.
    """
    if not raw_text:
        return "", []

    chunk_map = _build_chunk_map(chunks)
    citations: List[Citation] = []

    for match in CITATION_PATTERN.finditer(raw_text):
        chunk_id = match.group(1).strip()
        if chunk_id not in chunk_map:
            logger.warning("Orphan citation dropped: {}", chunk_id)
            continue

        claim = _extract_claim(raw_text, match.start())
        result = chunk_map[chunk_id]
        citations.append(
            Citation(
                claim_text=claim,
                chunk_id=chunk_id,
                source_path=result.chunk.metadata.source_path,
                section_hierarchy=result.chunk.metadata.section_hierarchy,
            )
        )

    cleaned = CITATION_PATTERN.sub("", raw_text).strip()
    cleaned = re.sub(r'  +', ' ', cleaned)

    logger.info(
        "Parsed {} citations ({} orphans dropped)",
        len(citations),
        len(CITATION_PATTERN.findall(raw_text)) - len(citations),
    )
    return cleaned, citations


def _build_chunk_map(
    chunks: List[RetrievalResult],
) -> Dict[str, RetrievalResult]:
    """Build a mapping from chunk_id to RetrievalResult."""
    return {r.chunk.chunk_id: r for r in chunks}


def _extract_claim(text: str, marker_pos: int) -> str:
    """Extract the sentence preceding a citation marker.

    Args:
        text: Full text containing the marker.
        marker_pos: Character position of the marker start.

    Returns:
        The sentence or clause immediately before the marker.
    """
    preceding = text[:marker_pos].rstrip()
    if not preceding:
        return ""

    # Find the last sentence boundary
    for delimiter in [". ", ".\n", "\n\n", "\n"]:
        last_idx = preceding.rfind(delimiter)
        if last_idx != -1:
            return preceding[last_idx + len(delimiter):].strip()

    return preceding.strip()
