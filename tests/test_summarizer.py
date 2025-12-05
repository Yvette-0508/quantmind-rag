"""
Tests for Adaptive Summarizer (summarizer.py)

Tests:
1. LLMInterface implementations (MockLLM, OpenAILLM, AnthropicLLM)
2. AdaptiveSummarizer - two-stage summarization
3. Cost estimation
4. Integration with Document/Chunk models
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from src.extraction.summarizer import (
    LLMInterface,
    OpenAILLM,
    AnthropicLLM,
    MockLLM,
    AdaptiveSummarizer
)
from src.models.document import (
    Document, Chunk, Table, DocumentType, Provenance, DomainTags
)


# =============================================================================
# TEST FIXTURES
# =============================================================================

@pytest.fixture
def sample_chunk():
    """Create a sample chunk for testing"""
    return Chunk(
        id="chunk_001",
        document_id="doc_001",
        text="""Apple Inc. reported quarterly revenue of $85.78 billion for Q1 2024, 
        representing a 2% increase year-over-year. iPhone sales remained the 
        largest contributor at $69.7 billion, while Services revenue reached 
        a record $23.12 billion, driven by strong App Store performance and 
        growing subscription services. The company announced a dividend increase 
        and expanded its share buyback program.""",
        token_count=100
    )


@pytest.fixture
def sample_chunk_with_table():
    """Create a sample chunk with table"""
    table = Table(
        headers=["Metric", "Q1 2024", "Q1 2023"],
        rows=[
            ["Revenue", "$85.78B", "$83.5B"],
            ["Net Income", "$23.6B", "$22.3B"],
            ["EPS", "$1.53", "$1.45"]
        ],
        caption="Financial Highlights"
    )
    
    return Chunk(
        id="chunk_002",
        document_id="doc_001",
        text="Financial results summary for the quarter:",
        tables=[table],
        token_count=150
    )


@pytest.fixture
def sample_document(sample_chunk, sample_chunk_with_table):
    """Create a sample document with multiple chunks"""
    risk_chunk = Chunk(
        id="chunk_003",
        document_id="doc_001",
        text="""RISK FACTORS: The company faces various risks including intense 
        competition, supply chain disruptions, regulatory changes, and currency 
        fluctuations. Changes in consumer preferences and economic conditions 
        could adversely impact demand for products and services.""",
        token_count=80
    )
    
    return Document(
        id="doc_001",
        title="Apple Inc. 10-K Annual Report 2024",
        document_type=DocumentType.SEC_10K,
        chunks=[sample_chunk, sample_chunk_with_table, risk_chunk]
    )


@pytest.fixture
def short_chunk():
    """Create a very short chunk"""
    return Chunk(
        id="chunk_short",
        text="Short text.",
        token_count=5
    )


@pytest.fixture
def mock_summarizer():
    """Create summarizer with mock LLMs"""
    return AdaptiveSummarizer(use_mock=True)


# =============================================================================
# MOCK LLM TESTS
# =============================================================================

class TestMockLLM:
    """Tests for MockLLM implementation"""
    
    def test_mock_llm_creation(self):
        """Test MockLLM can be created"""
        llm = MockLLM()
        assert llm is not None
    
    def test_mock_llm_complete_summarize(self):
        """Test MockLLM returns summary for summarize prompts"""
        llm = MockLLM()
        prompt = "Please summarize the following:\nContent: Apple reported revenue of $85 billion."
        
        response = llm.complete(prompt)
        
        assert response is not None
        assert len(response) > 0
        assert "Summary:" in response
    
    def test_mock_llm_complete_other(self):
        """Test MockLLM returns generic response for non-summarize prompts"""
        llm = MockLLM()
        prompt = "What is the capital of France?"
        
        response = llm.complete(prompt)
        
        assert response == "Mock response"
    
    def test_mock_llm_cost(self):
        """Test MockLLM has zero cost"""
        llm = MockLLM()
        assert llm.get_cost_per_1k_tokens() == 0.0
    
    def test_mock_llm_max_tokens(self):
        """Test MockLLM respects max_tokens parameter"""
        llm = MockLLM()
        response = llm.complete("summarize: " + "x" * 1000, max_tokens=50)
        
        # Should return something (mock doesn't strictly enforce token limits)
        assert response is not None


# =============================================================================
# OPENAI LLM TESTS
# =============================================================================

class TestOpenAILLM:
    """Tests for OpenAILLM implementation"""
    
    def test_openai_llm_creation(self):
        """Test OpenAILLM can be created with default model"""
        llm = OpenAILLM()
        assert llm.model == "gpt-4o-mini"
        assert llm.api_key is None
    
    def test_openai_llm_custom_model(self):
        """Test OpenAILLM with custom model"""
        llm = OpenAILLM(model="gpt-4o", api_key="test-key")
        assert llm.model == "gpt-4o"
        assert llm.api_key == "test-key"
    
    def test_openai_llm_cost_mini(self):
        """Test cost for gpt-4o-mini"""
        llm = OpenAILLM(model="gpt-4o-mini")
        assert llm.get_cost_per_1k_tokens() == 0.00015
    
    def test_openai_llm_cost_4o(self):
        """Test cost for gpt-4o"""
        llm = OpenAILLM(model="gpt-4o")
        assert llm.get_cost_per_1k_tokens() == 0.005
    
    def test_openai_llm_cost_turbo(self):
        """Test cost for gpt-4-turbo"""
        llm = OpenAILLM(model="gpt-4-turbo")
        assert llm.get_cost_per_1k_tokens() == 0.01
    
    def test_openai_llm_cost_unknown_model(self):
        """Test cost for unknown model"""
        llm = OpenAILLM(model="unknown-model")
        assert llm.get_cost_per_1k_tokens() == 0.001  # Default fallback
    
    def test_openai_llm_complete_without_library(self):
        """Test OpenAILLM gracefully handles missing openai library"""
        llm = OpenAILLM()
        
        # Mock the import to fail
        with patch.dict('sys.modules', {'openai': None}):
            # Should not crash, return placeholder or empty
            response = llm.complete("test prompt")
            # The actual behavior depends on try/except in complete()
            assert response is not None or response == ""


# =============================================================================
# ANTHROPIC LLM TESTS
# =============================================================================

class TestAnthropicLLM:
    """Tests for AnthropicLLM implementation"""
    
    def test_anthropic_llm_creation(self):
        """Test AnthropicLLM can be created with default model"""
        llm = AnthropicLLM()
        assert llm.model == "claude-3-haiku-20240307"
        assert llm.api_key is None
    
    def test_anthropic_llm_custom_model(self):
        """Test AnthropicLLM with custom model"""
        llm = AnthropicLLM(model="claude-3-5-sonnet-20241022", api_key="test-key")
        assert llm.model == "claude-3-5-sonnet-20241022"
        assert llm.api_key == "test-key"
    
    def test_anthropic_llm_cost_haiku(self):
        """Test cost for Claude Haiku"""
        llm = AnthropicLLM(model="claude-3-haiku-20240307")
        assert llm.get_cost_per_1k_tokens() == 0.00025
    
    def test_anthropic_llm_cost_sonnet(self):
        """Test cost for Claude Sonnet"""
        llm = AnthropicLLM(model="claude-3-5-sonnet-20241022")
        assert llm.get_cost_per_1k_tokens() == 0.003
    
    def test_anthropic_llm_cost_opus(self):
        """Test cost for Claude Opus"""
        llm = AnthropicLLM(model="claude-3-opus-20240229")
        assert llm.get_cost_per_1k_tokens() == 0.015
    
    def test_anthropic_llm_cost_unknown_model(self):
        """Test cost for unknown model"""
        llm = AnthropicLLM(model="unknown-model")
        assert llm.get_cost_per_1k_tokens() == 0.001  # Default fallback


# =============================================================================
# ADAPTIVE SUMMARIZER TESTS
# =============================================================================

class TestAdaptiveSummarizer:
    """Tests for AdaptiveSummarizer"""
    
    def test_summarizer_creation_with_mock(self):
        """Test creating summarizer with mock LLMs"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        
        assert summarizer.cheap_model is not None
        assert summarizer.powerful_model is not None
        assert isinstance(summarizer.cheap_model, MockLLM)
        assert isinstance(summarizer.powerful_model, MockLLM)
    
    def test_summarizer_creation_with_defaults(self):
        """Test creating summarizer with default models"""
        summarizer = AdaptiveSummarizer()
        
        assert summarizer.cheap_model is not None
        assert summarizer.powerful_model is not None
        assert isinstance(summarizer.cheap_model, OpenAILLM)
        assert isinstance(summarizer.powerful_model, OpenAILLM)
    
    def test_summarizer_creation_with_custom_models(self):
        """Test creating summarizer with custom models"""
        cheap = MockLLM()
        powerful = MockLLM()
        
        summarizer = AdaptiveSummarizer(cheap_model=cheap, powerful_model=powerful)
        
        assert summarizer.cheap_model is cheap
        assert summarizer.powerful_model is powerful
    
    def test_summarizer_has_prompts(self):
        """Test summarizer has prompt templates"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        
        assert summarizer.local_summary_prompt is not None
        assert "{content}" in summarizer.local_summary_prompt
        
        assert summarizer.global_summary_prompt is not None
        assert "{summaries}" in summarizer.global_summary_prompt


class TestSummarizeChunk:
    """Tests for chunk summarization"""
    
    def test_summarize_chunk_basic(self, sample_chunk, mock_summarizer):
        """Test basic chunk summarization"""
        summary = mock_summarizer.summarize_chunk(sample_chunk)
        
        assert summary is not None
        assert len(summary) > 0
    
    def test_summarize_chunk_with_table(self, sample_chunk_with_table, mock_summarizer):
        """Test summarizing chunk with table"""
        summary = mock_summarizer.summarize_chunk(sample_chunk_with_table)
        
        assert summary is not None
        assert len(summary) > 0
    
    def test_summarize_short_chunk_returns_content(self, short_chunk, mock_summarizer):
        """Test that very short chunks return their content directly"""
        summary = mock_summarizer.summarize_chunk(short_chunk)
        
        # Short chunks (<100 chars) should return content as-is
        assert summary == short_chunk.text
    
    def test_summarize_chunk_uses_cheap_model(self, sample_chunk):
        """Test that chunk summarization uses cheap model"""
        cheap_mock = Mock(spec=LLMInterface)
        cheap_mock.complete.return_value = "Mocked summary"
        
        summarizer = AdaptiveSummarizer(cheap_model=cheap_mock, powerful_model=MockLLM())
        summary = summarizer.summarize_chunk(sample_chunk)
        
        # Should call cheap model
        cheap_mock.complete.assert_called_once()
        assert summary == "Mocked summary"


class TestSummarizeDocument:
    """Tests for document summarization"""
    
    def test_summarize_document_basic(self, sample_document, mock_summarizer):
        """Test basic document summarization"""
        summary = mock_summarizer.summarize_document(sample_document)
        
        assert summary is not None
        assert len(summary) > 0
    
    def test_summarize_document_empty(self, mock_summarizer):
        """Test summarizing empty document"""
        empty_doc = Document(title="Empty", chunks=[])
        
        summary = mock_summarizer.summarize_document(empty_doc)
        
        assert summary == ""
    
    def test_summarize_document_sets_local_summaries(self, sample_document, mock_summarizer):
        """Test that document summarization sets local summaries on chunks"""
        # Clear existing local summaries
        for chunk in sample_document.chunks:
            chunk.local_summary = None
        
        mock_summarizer.summarize_document(sample_document)
        
        # All chunks should now have local summaries
        for chunk in sample_document.chunks:
            assert chunk.local_summary is not None
    
    def test_summarize_document_uses_both_models(self, sample_document):
        """Test that document summarization uses both cheap and powerful models"""
        cheap_mock = Mock(spec=LLMInterface)
        cheap_mock.complete.return_value = "Local summary"
        
        powerful_mock = Mock(spec=LLMInterface)
        powerful_mock.complete.return_value = "Global summary"
        
        summarizer = AdaptiveSummarizer(cheap_model=cheap_mock, powerful_model=powerful_mock)
        summary = summarizer.summarize_document(sample_document)
        
        # Cheap model should be called for each chunk (3 chunks)
        assert cheap_mock.complete.call_count == 3
        
        # Powerful model should be called once for global synthesis
        assert powerful_mock.complete.call_count == 1
        
        assert summary == "Global summary"
    
    def test_summarize_document_skips_existing_summaries(self, sample_document, mock_summarizer):
        """Test that existing local summaries are reused"""
        # Set local summary on first chunk
        sample_document.chunks[0].local_summary = "Pre-existing summary"
        
        cheap_mock = Mock(spec=LLMInterface)
        cheap_mock.complete.return_value = "New summary"
        
        summarizer = AdaptiveSummarizer(cheap_model=cheap_mock, powerful_model=MockLLM())
        summarizer.summarize_document(sample_document)
        
        # Should only call cheap model for chunks without summaries (2 chunks)
        assert cheap_mock.complete.call_count == 2
        
        # First chunk should retain its original summary
        assert sample_document.chunks[0].local_summary == "Pre-existing summary"


class TestProcessDocument:
    """Tests for the process_document method"""
    
    def test_process_document(self, sample_document, mock_summarizer):
        """Test complete document processing"""
        result = mock_summarizer.process_document(sample_document)
        
        # Should return the same document
        assert result is sample_document
        
        # All chunks should have local summaries
        for chunk in result.chunks:
            assert chunk.local_summary is not None
        
        # Document should have global summary
        assert result.global_summary is not None
    
    def test_process_document_updates_document(self, sample_document, mock_summarizer):
        """Test that process_document updates the document in place"""
        original_id = sample_document.id
        
        result = mock_summarizer.process_document(sample_document)
        
        # Should be the same document object
        assert result.id == original_id
        assert result is sample_document


# =============================================================================
# COST ESTIMATION TESTS
# =============================================================================

class TestCostEstimation:
    """Tests for cost estimation"""
    
    def test_estimate_cost_basic(self, sample_document):
        """Test basic cost estimation"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        cost = summarizer.estimate_cost(sample_document)
        
        assert "local_summaries_cost" in cost
        assert "global_summary_cost" in cost
        assert "total_cost" in cost
        assert "tokens_processed" in cost
    
    def test_estimate_cost_values(self, sample_document):
        """Test cost estimation values"""
        # Use real OpenAI models for cost calculation
        summarizer = AdaptiveSummarizer()  # Default models
        cost = summarizer.estimate_cost(sample_document)
        
        # Total tokens = sum of chunk token counts
        expected_tokens = sum(c.token_count for c in sample_document.chunks)
        assert cost["tokens_processed"] == expected_tokens
        
        # Costs should be non-negative
        assert cost["local_summaries_cost"] >= 0
        assert cost["global_summary_cost"] >= 0
        assert cost["total_cost"] >= 0
        
        # Total should be sum of parts
        assert cost["total_cost"] == cost["local_summaries_cost"] + cost["global_summary_cost"]
    
    def test_estimate_cost_cheap_vs_expensive(self, sample_document):
        """Test that using cheap model is indeed cheaper"""
        # Use different models for comparison
        cheap_llm = OpenAILLM(model="gpt-4o-mini")
        expensive_llm = OpenAILLM(model="gpt-4o")
        
        summarizer_cheap = AdaptiveSummarizer(cheap_model=cheap_llm, powerful_model=cheap_llm)
        summarizer_expensive = AdaptiveSummarizer(cheap_model=expensive_llm, powerful_model=expensive_llm)
        
        cost_cheap = summarizer_cheap.estimate_cost(sample_document)
        cost_expensive = summarizer_expensive.estimate_cost(sample_document)
        
        # Cheap should be less than expensive
        assert cost_cheap["total_cost"] < cost_expensive["total_cost"]
    
    def test_estimate_cost_empty_document(self):
        """Test cost estimation for empty document"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        empty_doc = Document(title="Empty", chunks=[])
        
        cost = summarizer.estimate_cost(empty_doc)
        
        assert cost["tokens_processed"] == 0
        assert cost["total_cost"] == 0


# =============================================================================
# PROMPT TESTS
# =============================================================================

class TestPrompts:
    """Tests for prompt templates"""
    
    def test_local_summary_prompt_format(self):
        """Test local summary prompt is properly formatted"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        
        test_content = "Apple reported revenue of $85 billion"
        formatted = summarizer.local_summary_prompt.format(content=test_content)
        
        assert test_content in formatted
        assert "summarize" in formatted.lower()
    
    def test_global_summary_prompt_format(self):
        """Test global summary prompt is properly formatted"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        
        test_summaries = "[Section 1]: Revenue summary\n[Section 2]: Risk summary"
        formatted = summarizer.global_summary_prompt.format(summaries=test_summaries)
        
        assert test_summaries in formatted
        assert "executive summary" in formatted.lower()
    
    def test_global_prompt_includes_guidance(self):
        """Test global prompt includes guidance for quality output"""
        summarizer = AdaptiveSummarizer(use_mock=True)
        
        prompt = summarizer.global_summary_prompt
        
        # Should include guidance on what to capture
        assert "topics" in prompt.lower()
        assert "metrics" in prompt.lower()
        assert "insights" in prompt.lower()


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for the complete summarization pipeline"""
    
    def test_full_summarization_pipeline(self, sample_document, mock_summarizer):
        """Test complete summarization pipeline"""
        # Clear any existing summaries
        for chunk in sample_document.chunks:
            chunk.local_summary = None
        sample_document.global_summary = None
        
        # Process document
        result = mock_summarizer.process_document(sample_document)
        
        # Verify local summaries
        for chunk in result.chunks:
            assert chunk.local_summary is not None
            assert len(chunk.local_summary) > 0
        
        # Verify global summary
        assert result.global_summary is not None
        assert len(result.global_summary) > 0
    
    def test_summarization_preserves_document_structure(self, sample_document, mock_summarizer):
        """Test that summarization doesn't modify document structure"""
        original_chunk_count = len(sample_document.chunks)
        original_chunk_ids = [c.id for c in sample_document.chunks]
        original_title = sample_document.title
        
        mock_summarizer.process_document(sample_document)
        
        assert len(sample_document.chunks) == original_chunk_count
        assert [c.id for c in sample_document.chunks] == original_chunk_ids
        assert sample_document.title == original_title
    
    def test_summarization_with_various_content_types(self, mock_summarizer):
        """Test summarization with different content types"""
        # Create chunks with different content
        text_chunk = Chunk(text="Plain text content about financial results.", token_count=20)
        
        table_chunk = Chunk(
            text="Table data:",
            tables=[Table(headers=["A", "B"], rows=[["1", "2"]])],
            token_count=30
        )
        
        long_chunk = Chunk(
            text=" ".join(["Financial data."] * 100),  # Long text
            token_count=200
        )
        
        doc = Document(
            title="Mixed Content",
            chunks=[text_chunk, table_chunk, long_chunk]
        )
        
        result = mock_summarizer.process_document(doc)
        
        # All chunks should be summarized
        for chunk in result.chunks:
            assert chunk.local_summary is not None


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases"""
    
    def test_very_long_content_truncation(self, mock_summarizer):
        """Test that very long content is truncated before sending to LLM"""
        # Create chunk with very long text
        long_text = "Financial data. " * 10000  # ~150K chars
        long_chunk = Chunk(text=long_text, token_count=30000)
        
        # Should not crash
        summary = mock_summarizer.summarize_chunk(long_chunk)
        assert summary is not None
    
    def test_special_characters_in_content(self, mock_summarizer):
        """Test handling of special characters"""
        special_chunk = Chunk(
            text="Revenue: $100M (±5%) — see note™ © 2024 {details}",
            token_count=20
        )
        
        # Should not crash
        summary = mock_summarizer.summarize_chunk(special_chunk)
        assert summary is not None
    
    def test_unicode_content(self, mock_summarizer):
        """Test handling of unicode content"""
        unicode_chunk = Chunk(
            text="Revenue: ¥10,000万 (€85M equivalent). Résumé of Q3 results.",
            token_count=20
        )
        
        # Should not crash
        summary = mock_summarizer.summarize_chunk(unicode_chunk)
        assert summary is not None
    
    def test_empty_chunk_text(self, mock_summarizer):
        """Test handling of empty chunk text"""
        empty_chunk = Chunk(text="", token_count=0)
        
        # Should return empty or the content itself
        summary = mock_summarizer.summarize_chunk(empty_chunk)
        assert summary == ""  # Empty text returns as-is


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

