# Multi-provider LLM generation client supporting DeepSeek, Kimi, Claude, and OpenAI.
import time
from typing import Any, Dict, List, Optional
from loguru import logger
from src import config
from src.models import RetrievalResult

_client = None

# Return default API base URL for a given provider name.
def _resolve_base_url(provider: str, custom_url: str) -> Optional[str]:
    if custom_url:
        return custom_url
    urls = {
        "deepseek": "https://api.deepseek.com",
        "kimi": "https://api.moonshot.cn/v1",
        "moonshot": "https://api.moonshot.cn/v1",
        "openai": "https://api.openai.com/v1",
    }
    return urls.get(provider.lower())

# Instantiate and cache the LLM client singleton.
def _get_client():
    global _client
    if _client is not None:
        return _client
    provider = config.LLM_PROVIDER.lower()
    api_key = config.LLM_API_KEY
    if not api_key:
        raise RuntimeError(f"LLM_API_KEY for provider '{provider}' is not set")
    if provider == "anthropic":
        import anthropic
        _client = anthropic.Anthropic(api_key=api_key)
    else:
        import openai
        base_url = _resolve_base_url(provider, config.LLM_BASE_URL)
        _client = openai.OpenAI(api_key=api_key, base_url=base_url)
    logger.info("Initialized {} client", provider)
    return _client

# Reset cached client singleton for testing.
def reset_client() -> None:
    global _client
    _client = None

# Execute raw completion call depending on client provider.
def _call_llm_api(client: Any, system: str, prompt: str, model: str) -> str:
    if config.LLM_PROVIDER.lower() != "anthropic" and hasattr(client, "chat"):
        try:
            resp = client.chat.completions.create(
                model=model or config.LLM_MODEL, temperature=config.LLM_TEMPERATURE,
                max_tokens=1024, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            )
            if hasattr(resp, "choices") and resp.choices and hasattr(resp.choices[0], "message"):
                val = resp.choices[0].message.content
                if isinstance(val, str):
                    return val
        except (AttributeError, TypeError):
            pass
    if hasattr(client, "messages"):
        resp = client.messages.create(
            model=model or config.ANTHROPIC_MODEL, max_tokens=1024,
            system=system, messages=[{"role": "user", "content": prompt}],
        )
        if hasattr(resp, "content") and resp.content and hasattr(resp.content[0], "text"):
            val = resp.content[0].text
            return val if isinstance(val, str) else str(val)
    return ""

# Generate answer with retries and exponential backoff.
def generate(query: str, chunks: List[RetrievalResult], model: Optional[str] = None) -> str:
    try:
        client = _get_client()
    except RuntimeError as e:
        logger.error("Client init failed: {}", e)
        return f"Error: {e}"
    system = _build_system_prompt()
    prompt = f"{_build_context_block(chunks)}\n\nQuestion: {query}"
    return _execute_with_retry(client, system, prompt, model or config.LLM_MODEL)

# Retry wrapper handling API and network errors.
def _execute_with_retry(client: Any, system: str, prompt: str, model: str) -> str:
    attempts, backoff = config.API_RETRY_ATTEMPTS, config.API_RETRY_BACKOFF
    for attempt in range(1, attempts + 1):
        try:
            return _call_llm_api(client, system, prompt, model)
        except Exception as e:
            err_name = type(e).__name__.lower()
            err_msg = str(e).lower()
            if "auth" in err_name or "auth" in err_msg or "unauthorized" in err_msg or "401" in err_msg:
                logger.error("Authentication failed: {}", e)
                return "Error: Unable to authenticate with the LLM service."
            if attempt < attempts:
                wait = backoff * (2 ** (attempt - 1))
                logger.warning("API error (attempt {}/{}), retrying in {:.1f}s: {}", attempt, attempts, wait, e)
                time.sleep(wait)
            else:
                logger.error("API error after {} attempts: {}", attempts, e)
                return "Error: The LLM service encountered an error."
    return "Error: Generation failed after all retry attempts."

# Build system prompt enforcing source citations.
def _build_system_prompt() -> str:
    return (
        "You are a documentation assistant. Answer the user's question using ONLY the provided context. "
        "Do not use prior knowledge.\n\nRules:\n"
        "1. Cite every factual claim with [SOURCE: chunk_id] using the chunk ID from context.\n"
        "2. If context lacks enough information, say: \"I couldn't find enough information in the available documentation to answer this question.\"\n"
        "3. Be concise and direct."
    )

# Format retrieved chunks into structured context.
def _build_context_block(chunks: List[RetrievalResult]) -> str:
    lines = ["Context:"]
    for result in chunks:
        chunk = result.chunk
        meta = chunk.metadata
        sec = " > ".join(meta.section_hierarchy) if meta.section_hierarchy else ""
        header = f"[{chunk.chunk_id}] Source: {meta.source_path}" + (f" | Section: {sec}" if sec else "")
        lines.extend([f"\n{header}", chunk.content])
    return "\n".join(lines)
