"""
Staleness detection for retrieved chunks.

Compares chunk last_modified dates against a configurable threshold
and returns a warning string if any sources are stale.
"""

from datetime import datetime, timedelta
from typing import List, Optional

from loguru import logger

from src import config
from src.models import RetrievalResult


def check_staleness(chunks: List[RetrievalResult]) -> Optional[str]:
    """Check if any retrieved chunks are older than the staleness threshold.

    Args:
        chunks: Retrieved results with chunk metadata.

    Returns:
        Warning string listing stale source paths, or None if all fresh.
    """
    if not chunks:
        return None

    threshold = timedelta(days=config.STALENESS_WARNING_DAYS)
    now = datetime.now()
    stale_paths: List[str] = []

    for result in chunks:
        last_mod = result.chunk.metadata.last_modified
        # Strip tzinfo for consistent comparison
        if last_mod.tzinfo is not None:
            last_mod = last_mod.replace(tzinfo=None)
        if now - last_mod > threshold:
            path = result.chunk.metadata.source_path
            if path not in stale_paths:
                stale_paths.append(path)

    if not stale_paths:
        return None

    paths_str = ", ".join(stale_paths)
    logger.warning("Stale sources detected: {}", paths_str)
    return (
        f"Warning: {len(stale_paths)} source(s) may be outdated "
        f"(older than {config.STALENESS_WARNING_DAYS} days): {paths_str}"
    )
