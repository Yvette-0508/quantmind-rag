"""
Adaptive Summarizer for QuantMind RAG System

Based on QuantMind's cost-optimized summarization:
- Local summaries: si = M_cheap(ci)
- Global summary: S_final = M_powerful(s1 ⊕ ... ⊕ sn)

Cost_total = n × Cost(M_cheap) + Cost(M_powerful) << n × Cost(M_powerful)
"""

import logging
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod

from ..models.document import Document, Chunk

logger = logging.getLogger(__name__)


# =============================================================================
# LLM INTERFACE
# =============================================================================

class LLMInterface(ABC):
    """Abstract interface for LLM calls"""
    
    @abstractmethod
    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        pass
    
    @abstractmethod
    def get_cost_per_1k_tokens(self) -> float:
        pass


class OpenAILLM(LLMInterface):
    """OpenAI API interface"""
    
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key
        
        # Cost per 1K tokens (input + output average)
        self.costs = {
            "gpt-4o-mini": 0.00015,
            "gpt-4o": 0.005,
            "gpt-4-turbo": 0.01,
        }
    
    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.3
            )
            return response.choices[0].message.content
        except ImportError:
            logger.warning("OpenAI not installed, returning placeholder")
            return "[Summary placeholder - OpenAI not available]"
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return ""
    
    def get_cost_per_1k_tokens(self) -> float:
        return self.costs.get(self.model, 0.001)


class AnthropicLLM(LLMInterface):
    """Anthropic Claude API interface"""
    
    def __init__(self, model: str = "claude-3-haiku-20240307", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key
        
        self.costs = {
            "claude-3-haiku-20240307": 0.00025,
            "claude-3-5-sonnet-20241022": 0.003,
            "claude-3-opus-20240229": 0.015,
        }
    
    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self.api_key)
            
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        except ImportError:
            logger.warning("Anthropic not installed, returning placeholder")
            return "[Summary placeholder - Anthropic not available]"
        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            return ""
    
    def get_cost_per_1k_tokens(self) -> float:
        return self.costs.get(self.model, 0.001)


class MockLLM(LLMInterface):
    """Mock LLM for testing"""
    
    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        # Return first 200 chars as mock summary
        if "summarize" in prompt.lower():
            content_start = prompt.find("Content:") + 8
            content = prompt[content_start:content_start + 300]
            return f"Summary: {content[:200]}..."
        return "Mock response"
    
    def get_cost_per_1k_tokens(self) -> float:
        return 0.0


# =============================================================================
# ADAPTIVE SUMMARIZER
# =============================================================================

class AdaptiveSummarizer:
    """
    Implements QuantMind's two-stage adaptive summarization.
    
    Stage 1: Local summaries with cheap model (M_cheap)
    Stage 2: Global synthesis with powerful model (M_powerful)
    """
    
    def __init__(
        self,
        cheap_model: Optional[LLMInterface] = None,
        powerful_model: Optional[LLMInterface] = None,
        use_mock: bool = False
    ):
        if use_mock:
            self.cheap_model = MockLLM()
            self.powerful_model = MockLLM()
        else:
            self.cheap_model = cheap_model or OpenAILLM("gpt-4o-mini")
            self.powerful_model = powerful_model or OpenAILLM("gpt-4o")
        
        # Prompts
        self.local_summary_prompt = """Summarize the following financial document section concisely.
Focus on key facts, numbers, and insights. Keep it under 100 words.

Content:
{content}

Summary:"""

        self.global_summary_prompt = """You are synthesizing summaries from a financial document.
Create a coherent executive summary that captures:
1. Main topics covered
2. Key financial metrics mentioned
3. Important insights or conclusions
4. Temporal scope (dates/periods discussed)

Keep the summary under 200 words and maintain factual accuracy.

Section Summaries:
{summaries}

Executive Summary:"""

    def summarize_chunk(self, chunk: Chunk) -> str:
        """
        Generate local summary for a single chunk using cheap model.
        si = M_cheap(ci)
        """
        content = chunk.get_full_content()
        
        # Skip very short chunks
        if len(content) < 100:
            return content
        
        prompt = self.local_summary_prompt.format(content=content[:2000])
        summary = self.cheap_model.complete(prompt, max_tokens=150)
        
        return summary.strip()
    
    def summarize_document(self, document: Document) -> str:
        """
        Generate global summary using two-stage approach.
        S_final = M_powerful(s1 ⊕ s2 ⊕ ... ⊕ sn)
        """
        if not document.chunks:
            return ""
        
        # Stage 1: Generate local summaries for each chunk
        local_summaries = []
        for i, chunk in enumerate(document.chunks):
            if not chunk.local_summary:
                chunk.local_summary = self.summarize_chunk(chunk)
            local_summaries.append(f"[Section {i+1}]: {chunk.local_summary}")
        
        # Stage 2: Synthesize global summary
        combined = "\n\n".join(local_summaries)
        
        # Truncate if too long
        if len(combined) > 8000:
            combined = combined[:8000] + "..."
        
        prompt = self.global_summary_prompt.format(summaries=combined)
        global_summary = self.powerful_model.complete(prompt, max_tokens=300)
        
        return global_summary.strip()
    
    def process_document(self, document: Document) -> Document:
        """
        Process entire document with adaptive summarization.
        Updates chunks with local summaries and document with global summary.
        """
        logger.info(f"Summarizing document: {document.title}")
        
        # Generate local summaries
        for chunk in document.chunks:
            if not chunk.local_summary:
                chunk.local_summary = self.summarize_chunk(chunk)
                logger.debug(f"Generated local summary for chunk {chunk.id}")
        
        # Generate global summary
        document.global_summary = self.summarize_document(document)
        logger.info(f"Generated global summary for document {document.id}")
        
        return document
    
    def estimate_cost(self, document: Document) -> Dict[str, float]:
        """Estimate summarization cost"""
        total_tokens = sum(c.token_count for c in document.chunks)
        
        # Local summaries
        local_cost = (total_tokens / 1000) * self.cheap_model.get_cost_per_1k_tokens()
        
        # Global summary (summaries are ~100 tokens each)
        global_input_tokens = len(document.chunks) * 100
        global_cost = (global_input_tokens / 1000) * self.powerful_model.get_cost_per_1k_tokens()
        
        return {
            "local_summaries_cost": local_cost,
            "global_summary_cost": global_cost,
            "total_cost": local_cost + global_cost,
            "tokens_processed": total_tokens,
        }
