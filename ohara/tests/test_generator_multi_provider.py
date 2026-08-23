# Unit tests for multi-provider generator (DeepSeek, Kimi, Claude, OpenAI).
from unittest.mock import MagicMock, patch
import pytest
from src.generation import generator
from src.models import Chunk, ChunkMetadata, RetrievalResult, SourceType

# Helper to create a dummy retrieval result.
def _make_result(chunk_id="c1", text="Sample context"):
    meta = ChunkMetadata(source_type=SourceType.TEXT, source_path="doc.txt", title="Doc", chunk_index=0, last_modified="2026-08-23T00:00:00")
    chunk = Chunk(chunk_id=chunk_id, content=text, token_count=10, source_document_id="d1", chunk_index=0, chunking_strategy="fixed", metadata=meta)
    return RetrievalResult(chunk=chunk, score=0.9, retrieval_method="hybrid")

class TestMultiProviderGenerator:
    # Set up clean state before each test.
    def setup_method(self):
        generator.reset_client()

    # Clean up state after each test.
    def teardown_method(self):
        generator.reset_client()

    # Test base URL resolution for known providers.
    def test_resolve_base_url(self):
        assert generator._resolve_base_url("deepseek", "") == "https://api.deepseek.com"
        assert generator._resolve_base_url("kimi", "") == "https://api.moonshot.cn/v1"
        assert generator._resolve_base_url("openai", "") == "https://api.openai.com/v1"
        assert generator._resolve_base_url("custom", "http://localhost:11434/v1") == "http://localhost:11434/v1"

    # Test OpenAI-compatible generation flow with DeepSeek.
    @patch("src.config.LLM_PROVIDER", "deepseek")
    @patch("src.config.LLM_API_KEY", "sk-fake-key")
    @patch("openai.OpenAI")
    def test_deepseek_generation(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "DeepSeek grounded answer [SOURCE: c1]."
        mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
        mock_openai_cls.return_value = mock_client
        answer = generator.generate("What is X?", [_make_result()])
        assert "DeepSeek grounded answer" in answer
        mock_client.chat.completions.create.assert_called_once()

    # Test Anthropic generation flow.
    @patch("src.config.LLM_PROVIDER", "anthropic")
    @patch("src.config.LLM_API_KEY", "sk-ant-fake-key")
    @patch("anthropic.Anthropic")
    def test_anthropic_generation(self, mock_anthropic_cls):
        mock_client = MagicMock()
        del mock_client.chat
        mock_client.messages.create.return_value = MagicMock(content=[MagicMock(text="Claude answer [SOURCE: c1]")])
        mock_anthropic_cls.return_value = mock_client
        answer = generator.generate("What is X?", [_make_result()])
        assert "Claude answer" in answer
        mock_client.messages.create.assert_called_once()
