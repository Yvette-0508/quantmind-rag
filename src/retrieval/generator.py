"""
Knowledge-Aware Generator for QuantMind RAG System

Based on QuantMind's generation approach:
- Q_enhanced = M_gen(q ⊕ R_context)
- Ans = M_ans(Q_enhanced, q ⊕ R_context)

Generates answers with citations and provenance.
"""

import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from ..models.document import KnowledgeUnit
from ..models.query import (
    QueryRequest, ParsedQuery, QueryResponse, Citation,
    RetrievalResult, ContextPack, VerificationResult
)
from ..extraction.summarizer import LLMInterface, OpenAILLM, MockLLM

logger = logging.getLogger(__name__)


# =============================================================================
# PROMPT TEMPLATES
# =============================================================================

SYSTEM_PROMPT = """You are a financial research assistant with expertise in analyzing company filings, earnings calls, and financial reports.

Your responsibilities:
1. Answer questions accurately based ONLY on the provided context
2. Cite sources for every claim using [Source N] format
3. If information is not in the context, say "I don't have enough information"
4. Be precise with numbers and dates
5. Highlight any uncertainties or conflicting information

Format your response with:
- Clear, direct answer to the question
- Supporting evidence with citations
- Any caveats or limitations"""

GENERATION_PROMPT = """Context from financial documents:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the provided context
- Use [Source N] citations for each claim
- If you cannot answer from the context, say so clearly
- Be precise with financial figures

Answer:"""

CITATION_EXTRACTION_PROMPT = """Given this response and source documents, extract all claims that need citations.

Response:
{response}

Sources:
{sources}

For each claim in the response, identify:
1. The exact claim text
2. Which source(s) support it
3. The supporting quote from the source

Format as JSON list:
[{{"claim": "...", "source_index": N, "supporting_quote": "..."}}]"""


# =============================================================================
# GENERATOR
# =============================================================================

class KnowledgeAwareGenerator:
    """
    Generate answers with knowledge-aware context integration.
    
    Based on QuantMind:
    - Enriched questions: Q_enhanced = M_gen(q ⊕ R_context)
    - Grounded answers: Ans = M_ans(Q_enhanced, q ⊕ R_context)
    """
    
    def __init__(
        self,
        llm: Optional[LLMInterface] = None,
        use_mock: bool = False
    ):
        if use_mock:
            self.llm = MockLLM()
        else:
            self.llm = llm or OpenAILLM("gpt-4o")
    
    def generate(
        self,
        request: QueryRequest,
        context_pack: ContextPack,
        parsed_query: Optional[ParsedQuery] = None
    ) -> QueryResponse:
        """
        Generate knowledge-aware response.
        """
        import time
        start = time.time()
        
        # Format context for prompt
        formatted_context = context_pack.format_for_llm()
        
        # Use enhanced query if available
        question = parsed_query.enhanced_query if parsed_query else request.query
        
        # Generate response
        prompt = GENERATION_PROMPT.format(
            context=formatted_context,
            question=question
        )
        
        # Add system prompt if supported
        full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
        
        raw_response = self.llm.complete(full_prompt, max_tokens=1000)
        
        # Extract citations
        citations = self._extract_citations(
            raw_response,
            context_pack.knowledge_units
        )
        
        # Build source summary
        sources_used = self._summarize_sources(context_pack.knowledge_units)
        
        # Generate follow-up questions
        follow_ups = self._generate_follow_ups(request.query, raw_response)
        
        elapsed_ms = int((time.time() - start) * 1000)
        
        return QueryResponse(
            query_id=request.id,
            answer=raw_response,
            citations=citations,
            confidence_score=self._calculate_confidence(citations, context_pack),
            sources_used=sources_used,
            follow_up_questions=follow_ups,
            parsed_query=parsed_query,
            processing_time_ms=elapsed_ms
        )
    
    def _extract_citations(
        self,
        response: str,
        knowledge_units: List[KnowledgeUnit]
    ) -> List[Citation]:
        """Extract and validate citations from response"""
        citations = []
        
        # Find [Source N] patterns
        import re
        source_refs = re.findall(r'\[Source\s*(\d+)\]', response)
        
        for ref in set(source_refs):
            idx = int(ref) - 1
            if 0 <= idx < len(knowledge_units):
                unit = knowledge_units[idx]
                
                # Find the claim that references this source
                claim_text = self._find_claim_for_source(response, ref)
                
                citations.append(Citation(
                    claim_text=claim_text,
                    chunk_id=unit.chunk_id,
                    document_id=unit.document_id,
                    source_url=unit.provenance.source_url,
                    source_title=self._get_source_title(unit),
                    page_number=unit.provenance.page_number,
                    section=unit.provenance.section,
                    supporting_quote=unit.text[:200] + "...",
                    source_tier=unit.provenance.source_tier,
                    is_verified=True
                ))
        
        return citations
    
    def _find_claim_for_source(self, response: str, source_ref: str) -> str:
        """Find the sentence containing a source reference"""
        sentences = response.split('.')
        pattern = f'[Source {source_ref}]'
        
        for sentence in sentences:
            if pattern in sentence:
                return sentence.strip() + '.'
        
        return f"Reference to Source {source_ref}"
    
    def _get_source_title(self, unit: KnowledgeUnit) -> str:
        """Get a readable title for the source"""
        if unit.provenance.source_url:
            # Extract domain or filename
            from urllib.parse import urlparse
            parsed = urlparse(unit.provenance.source_url)
            return parsed.path.split('/')[-1] or parsed.netloc
        return f"Document {unit.document_id[:8]}"
    
    def _summarize_sources(self, units: List[KnowledgeUnit]) -> List[Dict[str, Any]]:
        """Create summary of sources used"""
        sources = []
        seen_docs = set()
        
        for unit in units:
            if unit.document_id not in seen_docs:
                sources.append({
                    "document_id": unit.document_id,
                    "url": unit.provenance.source_url,
                    "tier": unit.provenance.source_tier.value,
                    "section": unit.provenance.section,
                })
                seen_docs.add(unit.document_id)
        
        return sources
    
    def _generate_follow_ups(self, query: str, response: str) -> List[str]:
        """Generate relevant follow-up questions"""
        # Simple rule-based follow-ups
        follow_ups = []
        
        query_lower = query.lower()
        
        if 'revenue' in query_lower:
            follow_ups.append("How does this compare to previous quarters?")
        if 'risk' in query_lower:
            follow_ups.append("What mitigation strategies are in place?")
        if any(word in query_lower for word in ['growth', 'increase', 'decrease']):
            follow_ups.append("What factors drove this change?")
        
        # Add generic follow-up if none generated
        if not follow_ups:
            follow_ups.append("Would you like more details on any specific aspect?")
        
        return follow_ups[:3]
    
    def _calculate_confidence(
        self,
        citations: List[Citation],
        context_pack: ContextPack
    ) -> float:
        """Calculate confidence score for response"""
        if not context_pack.knowledge_units:
            return 0.0
        
        # Base score from citation coverage
        citation_coverage = len(citations) / max(len(context_pack.knowledge_units), 1)
        
        # Boost from source tier quality
        avg_tier = sum(
            unit.provenance.source_tier.value 
            for unit in context_pack.knowledge_units
        ) / len(context_pack.knowledge_units)
        tier_score = (5 - avg_tier) / 4  # Normalize to 0-1
        
        # Combine scores
        confidence = (citation_coverage * 0.6) + (tier_score * 0.4)
        
        return min(max(confidence, 0.0), 1.0)


# =============================================================================
# RESPONSE FORMATTER
# =============================================================================

class ResponseFormatter:
    """Format response for different output formats"""
    
    @staticmethod
    def to_markdown(response: QueryResponse) -> str:
        """Format response as markdown"""
        parts = [
            f"## Answer\n\n{response.answer}",
            "\n\n## Sources\n"
        ]
        
        for i, source in enumerate(response.sources_used, 1):
            parts.append(f"{i}. [{source.get('url', 'Unknown')}]({source.get('url', '#')})")
        
        if response.follow_up_questions:
            parts.append("\n\n## Follow-up Questions\n")
            for q in response.follow_up_questions:
                parts.append(f"- {q}")
        
        parts.append(f"\n\n*Confidence: {response.confidence_score:.0%}*")
        
        return "\n".join(parts)
    
    @staticmethod
    def to_json(response: QueryResponse) -> Dict[str, Any]:
        """Format response as JSON-serializable dict"""
        return response.to_dict()
