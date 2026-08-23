"""
LLM answer generation via Claude API.

Builds a system prompt enforcing source-grounded answers with
citation markers, sends context + query to Claude, and returns
the raw generated text. Includes retry logic with exponential backoff.
"""

import time
from typing import List

from loguru import logger

from src import config
from src.models import RetrievalResult

_client = None


def _get_client():
    """Create and cache the Anthropic client as a singleton."""
    global _client
    if _client is None:
        import anthropic
        api_key = config.ANTHROPIC_API_KEY
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        _client = anthropic.Anthropic(api_key=api_key)
        logger.info("Anthropic client initialized")
    return _client


def reset_client() -> None:
    """Reset the cached client (useful for testing)."""
    global _client
    _client = None


def generate(query: str, chunks: List[RetrievalResult]) -> str:
    """Generate an answer to the query using retrieved chunks as context.

    Retries up to API_RETRY_ATTEMPTS times with exponential backoff
    on transient API errors.

    Args:
        query: The user's question.
        chunks: Retrieved and reranked source chunks.

    Returns:
        Raw generated text with [SOURCE: chunk_id] citation markers.
    """
    import anthropic

    try:
        client = _get_client()
    except RuntimeError as e:
        logger.error("Client init failed: {}", e)
        return f"Error: {e}"

    system = _build_system_prompt()
    context = _build_context_block(chunks)
    attempts = config.API_RETRY_ATTEMPTS
    backoff = config.API_RETRY_BACKOFF

    for attempt in range(1, attempts + 1):
        try:
            response = client.messages.create(
                model=config.ANTHROPIC_MODEL,
                max_tokens=1024,
                system=system,
                messages=[
                    {"role": "user", "content": f"{context}\n\nQuestion: {query}"}
                ],
            )
            return response.content[0].text

        except anthropic.AuthenticationError as e:
            logger.error("Authentication failed: {}", e)
            return "Error: Unable to authenticate with the LLM service."

        except anthropic.APIError as e:
            if attempt < attempts:
                wait = backoff * (2 ** (attempt - 1))
                logger.warning(
                    "API error (attempt {}/{}), retrying in {:.1f}s: {}",
                    attempt, attempts, wait, e,
                )
                time.sleep(wait)
            else:
                logger.error("API error after {} attempts: {}", attempts, e)
                return "Error: The LLM service encountered an error."

        except Exception as e:
            logger.error("Unexpected error during generation: {}", e)
            return "Error: An unexpected error occurred during generation."

    return "Error: Generation failed after all retry attempts."


def _build_system_prompt() -> str:
    """Build the system prompt instructing citation behavior."""
    return (
        "You are a documentation assistant. Answer the user's question "
        "using ONLY the provided context. Do not use prior knowledge.\n\n"
        "Rules:\n"
        "1. Cite every factual claim with [SOURCE: chunk_id] using the "
        "chunk ID from the context.\n"
        "2. If the context does not contain enough information, say "
        "\"I couldn't find enough information in the available "
        "documentation to answer this question.\"\n"
        "3. Be concise and direct."
    )


def _build_context_block(chunks: List[RetrievalResult]) -> str:
    """Format retrieved chunks into a context block for the LLM.

    Args:
        chunks: Retrieved results to include as context.

    Returns:
        Formatted string with chunk IDs, source paths, and content.
    """
    lines: List[str] = ["Context:"]
    for result in chunks:
        chunk = result.chunk
        meta = chunk.metadata
        section = " > ".join(meta.section_hierarchy) if meta.section_hierarchy else ""
        header = f"[{chunk.chunk_id}] Source: {meta.source_path}"
        if section:
            header += f" | Section: {section}"
        lines.append(f"\n{header}")
        lines.append(chunk.content)
    return "\n".join(lines)
