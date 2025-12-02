"""
Query and Response Models for QuantMind RAG System

Based on QuantMind's Intelligent Retrieval stage:
- Adaptive retrieval strategies (simple vs DeepResearch)
- Multi-hop reasoning support
- Knowledge-aware generation with citations
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum
from datetime import datetime
import uuid

from .document import KnowledgeUnit, Entity, SourceTier


# =============================================================================
# ENUMS
# =============================================================================

class QueryType(Enum):
    """
    Query classification for adaptive retrieval.
    Based on QuantMind's strategy selection.
    """
    SIMPLE = "simple"           # Single-shot RAG
    COMPARATIVE = "comparative" # Compare entities/metrics
    TEMPORAL = "temporal"       # Time-based analysis
    CAUSAL = "causal"          # Why/how questions
    AGGREGATIVE = "aggregative" # Summary across sources
    MULTI_HOP = "multi_hop"    # Requires reasoning chains


class RetrievalStrategy(Enum):
    """Retrieval strategies based on query type"""
    SINGLE_SHOT = "single_shot"     # R = Retrieve(q, K)
    ITERATIVE = "iterative"          # Rt = Retrieve(q ⊕ Rt-1, K)
    GRAPH_TRAVERSAL = "graph"        # Follow KG relationships
    HYBRID = "hybrid"                # Combine multiple strategies


class VerificationLevel(Enum):
    """How strictly to verify the response"""
    NONE = "none"
    BASIC = "basic"      # Check citations exist
    STANDARD = "standard" # Verify claims against sources
    STRICT = "strict"    # Full claim-level verification


# =============================================================================
# QUERY MODELS
# =============================================================================

@dataclass
class QueryFilters:
    """Filters to apply during retrieval"""
    date_range: Optional[tuple] = None  # (start_date, end_date)
    companies: List[str] = field(default_factory=list)
    document_types: List[str] = field(default_factory=list)
    source_tiers: List[int] = field(default_factory=list)  # Minimum trust levels
    topics: List[str] = field(default_factory=list)
    exclude_document_ids: List[str] = field(default_factory=list)


@dataclass
class QuerySettings:
    """Settings for query processing"""
    max_chunks: int = 10
    max_tokens: int = 4000
    include_tables: bool = True
    include_summaries: bool = True
    verification_level: VerificationLevel = VerificationLevel.STANDARD
    enable_multi_hop: bool = True
    max_hops: int = 3
    rerank: bool = True
    

@dataclass
class QueryRequest:
    """
    Incoming query request.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    query: str = ""
    
    # Optional context
    conversation_id: Optional[str] = None
    previous_queries: List[str] = field(default_factory=list)
    
    # Filters and settings
    filters: QueryFilters = field(default_factory=QueryFilters)
    settings: QuerySettings = field(default_factory=QuerySettings)
    
    # Metadata
    timestamp: datetime = field(default_factory=datetime.now)
    user_id: Optional[str] = None


@dataclass
class ParsedQuery:
    """
    Query after parsing and analysis.
    Used to determine retrieval strategy.
    """
    original_query: str = ""
    
    # Classification
    query_type: QueryType = QueryType.SIMPLE
    recommended_strategy: RetrievalStrategy = RetrievalStrategy.SINGLE_SHOT
    
    # Extracted elements
    entities: List[Entity] = field(default_factory=list)
    temporal_references: List[str] = field(default_factory=list)  # "Q3 2024", "last year"
    metrics_requested: List[str] = field(default_factory=list)    # "revenue", "EPS"
    comparison_targets: List[str] = field(default_factory=list)   # For comparative queries
    
    # Enhanced query (Q_enhanced in QuantMind)
    enhanced_query: str = ""
    
    # Search keywords
    search_keywords: List[str] = field(default_factory=list)
    
    # Confidence in classification
    classification_confidence: float = 0.0


# =============================================================================
# RETRIEVAL MODELS
# =============================================================================

@dataclass
class RetrievalHop:
    """Single hop in multi-hop retrieval"""
    hop_number: int = 0
    query_used: str = ""
    chunks_retrieved: List[KnowledgeUnit] = field(default_factory=list)
    entities_discovered: List[Entity] = field(default_factory=list)
    reasoning: str = ""  # Why this hop was needed


@dataclass
class RetrievalResult:
    """
    Result of the retrieval stage.
    """
    # Retrieved knowledge units
    knowledge_units: List[KnowledgeUnit] = field(default_factory=list)
    
    # Multi-hop trace
    hops: List[RetrievalHop] = field(default_factory=list)
    
    # Strategy used
    strategy_used: RetrievalStrategy = RetrievalStrategy.SINGLE_SHOT
    
    # Scoring
    relevance_scores: Dict[str, float] = field(default_factory=dict)  # chunk_id -> score
    
    # Token budget
    total_tokens: int = 0
    
    # Metadata
    retrieval_time_ms: int = 0


# =============================================================================
# RESPONSE MODELS
# =============================================================================

@dataclass
class Citation:
    """
    Citation linking a claim to its source.
    Critical for provenance and verification.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # What is being cited
    claim_text: str = ""
    
    # Source information
    chunk_id: str = ""
    document_id: str = ""
    source_url: str = ""
    source_title: str = ""
    
    # Location in source
    page_number: Optional[int] = None
    section: Optional[str] = None
    
    # The actual supporting text
    supporting_quote: str = ""
    
    # Trust
    source_tier: SourceTier = SourceTier.TIER_3_SECONDARY
    
    # Verification
    is_verified: bool = False
    verification_score: float = 0.0


@dataclass
class VerificationResult:
    """Result of response verification"""
    is_verified: bool = True
    overall_confidence: float = 1.0
    
    # Per-claim verification
    claims_total: int = 0
    claims_verified: int = 0
    claims_unverified: int = 0
    claims_contradicted: int = 0
    
    # Issues found
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    
    # Detailed claim-level results
    claim_results: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class QueryResponse:
    """
    Complete response to a query.
    Includes answer, citations, and verification.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    query_id: str = ""
    
    # The answer
    answer: str = ""
    
    # Citations (provenance chain)
    citations: List[Citation] = field(default_factory=list)
    
    # Confidence and verification
    confidence_score: float = 0.0
    verification: VerificationResult = field(default_factory=VerificationResult)
    
    # Sources used (summary)
    sources_used: List[Dict[str, Any]] = field(default_factory=list)
    
    # For conversation continuity
    follow_up_questions: List[str] = field(default_factory=list)
    
    # Retrieval details (for debugging/audit)
    retrieval_result: Optional[RetrievalResult] = None
    
    # Query understanding
    parsed_query: Optional[ParsedQuery] = None
    
    # Metadata
    processing_time_ms: int = 0
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response"""
        return {
            "id": self.id,
            "answer": self.answer,
            "confidence": self.confidence_score,
            "verified": self.verification.is_verified,
            "citations": [
                {
                    "claim": c.claim_text,
                    "source": c.source_title,
                    "url": c.source_url,
                    "page": c.page_number,
                }
                for c in self.citations
            ],
            "sources_count": len(self.sources_used),
            "follow_up_questions": self.follow_up_questions,
        }


# =============================================================================
# CONTEXT PACK (For LLM Input)
# =============================================================================

@dataclass
class ContextPack:
    """
    Assembled context pack for LLM generation.
    Token-budget aware assembly of knowledge units.
    """
    # Knowledge units in priority order
    knowledge_units: List[KnowledgeUnit] = field(default_factory=list)
    
    # Formatted context string
    formatted_context: str = ""
    
    # Token tracking
    total_tokens: int = 0
    budget_tokens: int = 4000
    
    # What was included/excluded
    included_chunk_ids: List[str] = field(default_factory=list)
    excluded_chunk_ids: List[str] = field(default_factory=list)
    exclusion_reasons: Dict[str, str] = field(default_factory=dict)
    
    def add_unit(self, unit: KnowledgeUnit, tokens: int) -> bool:
        """Add a knowledge unit if within budget"""
        if self.total_tokens + tokens <= self.budget_tokens:
            self.knowledge_units.append(unit)
            self.included_chunk_ids.append(unit.chunk_id)
            self.total_tokens += tokens
            return True
        else:
            self.excluded_chunk_ids.append(unit.chunk_id)
            self.exclusion_reasons[unit.chunk_id] = "token_budget_exceeded"
            return False
    
    def format_for_llm(self) -> str:
        """Format context for LLM prompt"""
        parts = []
        for i, unit in enumerate(self.knowledge_units, 1):
            source_info = f"[Source {i}: {unit.provenance.source_url or 'Unknown'}]"
            if unit.provenance.page_number:
                source_info += f" (Page {unit.provenance.page_number})"
            
            content = unit.text
            if unit.local_summary:
                content = f"Summary: {unit.local_summary}\n\nDetails: {unit.text}"
            
            # Include tables if present
            for table in unit.tables:
                content += f"\n\n{table.to_markdown()}"
            
            parts.append(f"{source_info}\n{content}")
        
        self.formatted_context = "\n\n---\n\n".join(parts)
        return self.formatted_context
