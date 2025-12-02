"""
Data Models for QuantMind RAG System

Based on QuantMind architecture:
- KnowledgeUnit: Core unit with multi-modal content
- Provenance tracking for every piece of information
- Domain-specialized tagging with confidence scores
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Union
from enum import Enum
from datetime import datetime
import hashlib
import uuid


# =============================================================================
# ENUMS
# =============================================================================

class DocumentType(Enum):
    """Financial document types"""
    SEC_10K = "10-K"
    SEC_10Q = "10-Q"
    SEC_8K = "8-K"
    EARNINGS_CALL = "earnings_call"
    RESEARCH_NOTE = "research_note"
    NEWS_ARTICLE = "news"
    WEB_PAGE = "web"
    PDF = "pdf"
    CSV = "csv"
    UNKNOWN = "unknown"


class SourceTier(Enum):
    """
    Source authority tiers for hallucination mitigation.
    Based on FinReflectKG source attribution patterns.
    """
    TIER_1_AUTHORITATIVE = 1    # SEC, gov, company IR
    TIER_2_VERIFIED = 2         # Reuters, Bloomberg, WSJ
    TIER_3_SECONDARY = 3        # Wikipedia, industry blogs
    TIER_4_UNVERIFIED = 4       # Forums, unknown sources
    TIER_5_BLACKLISTED = 5      # Known unreliable


class ContentFreshness(Enum):
    """Temporal validity of content"""
    REALTIME = "realtime"       # < 1 hour
    FRESH = "fresh"             # < 24 hours
    RECENT = "recent"           # < 7 days
    DATED = "dated"             # < 30 days
    STALE = "stale"             # < 1 year
    ARCHIVED = "archived"       # > 1 year


class EntityType(Enum):
    """Types of entities extracted from documents"""
    COMPANY = "company"
    PERSON = "person"
    METRIC = "metric"
    DATE = "date"
    MONEY = "money"
    PERCENTAGE = "percentage"
    LOCATION = "location"
    PRODUCT = "product"
    EVENT = "event"
    REGULATION = "regulation"


# =============================================================================
# CORE DATA MODELS
# =============================================================================

@dataclass
class Entity:
    """
    Named entity extracted from documents.
    Used for knowledge graph construction.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    type: EntityType = EntityType.COMPANY
    normalized_name: str = ""  # Canonical form (e.g., "Apple Inc." -> "AAPL")
    aliases: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source_chunk_ids: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.normalized_name:
            self.normalized_name = self.name.lower().strip()


@dataclass
class Relationship:
    """
    Relationship between two entities.
    Forms edges in the knowledge graph.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_entity_id: str = ""
    target_entity_id: str = ""
    relation_type: str = ""  # e.g., "CEO_OF", "REPORTED_REVENUE", "ACQUIRED"
    properties: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source_chunk_id: str = ""
    temporal_scope: Optional[str] = None  # e.g., "FY2024", "Q3 2024"


@dataclass
class Table:
    """Structured table extracted from document"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    headers: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    caption: Optional[str] = None
    page_number: Optional[int] = None
    
    def to_markdown(self) -> str:
        """Convert table to markdown format"""
        if not self.headers:
            return ""
        
        lines = []
        lines.append("| " + " | ".join(self.headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(self.headers)) + " |")
        for row in self.rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)


@dataclass
class Formula:
    """Mathematical formula extracted from document"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    latex: str = ""
    plain_text: str = ""
    description: Optional[str] = None
    variables: Dict[str, str] = field(default_factory=dict)


@dataclass 
class Hyperlink:
    """Hyperlink extracted from web content"""
    url: str = ""
    anchor_text: str = ""
    surrounding_context: str = ""  # ±50 chars around link
    link_type: str = "reference"  # citation, reference, navigation, ad
    is_verified: bool = False
    target_accessible: bool = True


@dataclass
class DomainTags:
    """
    Domain-specialized tags for fine-grained indexing.
    Based on QuantMind tagging scheme.
    """
    primary_topic: str = ""
    secondary_topics: List[str] = field(default_factory=list)
    companies: List[str] = field(default_factory=list)
    time_period: Optional[str] = None  # e.g., "FY2024", "Q3 2024"
    metrics: List[str] = field(default_factory=list)  # Revenue, EPS, etc.
    document_sections: List[str] = field(default_factory=list)  # Risk Factors, MD&A
    
    # Confidence scores for each tag category
    confidences: Dict[str, float] = field(default_factory=dict)


@dataclass
class Provenance:
    """
    Complete provenance chain for traceability.
    Critical for hallucination mitigation.
    """
    source_url: str = ""
    source_domain: str = ""
    source_tier: SourceTier = SourceTier.TIER_3_SECONDARY
    
    # Temporal tracking
    content_date: Optional[datetime] = None
    crawl_date: datetime = field(default_factory=datetime.now)
    freshness: ContentFreshness = ContentFreshness.RECENT
    
    # Document location
    document_id: str = ""
    page_number: Optional[int] = None
    section: Optional[str] = None
    
    # For verification
    content_hash: str = ""
    archive_url: Optional[str] = None  # Wayback Machine
    
    def calculate_hash(self, content: str) -> str:
        """Calculate content hash for change detection"""
        self.content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        return self.content_hash


@dataclass
class Chunk:
    """
    Text chunk - the basic retrieval unit.
    Contains multi-modal content following QuantMind's P(D) = {T, F, M, S}
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = ""
    
    # Text content (T)
    text: str = ""
    
    # Summaries (Adaptive summarization)
    local_summary: Optional[str] = None   # M_cheap output
    
    # Multi-modal content (F, M)
    tables: List[Table] = field(default_factory=list)
    formulas: List[Formula] = field(default_factory=list)
    figures: List[str] = field(default_factory=list)  # Figure descriptions
    
    # Structure (S)
    section_hierarchy: List[str] = field(default_factory=list)  # ["MD&A", "Results", "Revenue"]
    position: Dict[str, Any] = field(default_factory=dict)  # page, paragraph, etc.
    
    # Extracted entities and relationships
    entities: List[Entity] = field(default_factory=list)
    relationships: List[Relationship] = field(default_factory=list)
    
    # Web-specific
    hyperlinks: List[Hyperlink] = field(default_factory=list)
    
    # Domain tags
    tags: DomainTags = field(default_factory=DomainTags)
    
    # Embedding (for vector search)
    embedding: Optional[List[float]] = None
    
    # Provenance
    provenance: Provenance = field(default_factory=Provenance)
    
    # Retrieval metadata
    token_count: int = 0
    
    def get_full_content(self) -> str:
        """Get complete content including tables"""
        parts = [self.text]
        for table in self.tables:
            parts.append(f"\n[Table: {table.caption or 'Untitled'}]\n{table.to_markdown()}")
        return "\n".join(parts)


@dataclass
class Document:
    """
    Complete document with all extracted knowledge.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Basic metadata
    title: str = ""
    source_url: str = ""
    document_type: DocumentType = DocumentType.UNKNOWN
    source_tier: SourceTier = SourceTier.TIER_3_SECONDARY
    
    # Content
    raw_content: Optional[str] = None
    chunks: List[Chunk] = field(default_factory=list)
    
    # Document-level summary (M_powerful output)
    global_summary: Optional[str] = None
    
    # Document-level tags
    tags: DomainTags = field(default_factory=DomainTags)
    
    # All entities in document (deduplicated)
    entities: List[Entity] = field(default_factory=list)
    
    # Provenance
    provenance: Provenance = field(default_factory=Provenance)
    
    # Processing metadata
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    processing_status: str = "pending"  # pending, processing, completed, failed
    
    def get_chunk_count(self) -> int:
        return len(self.chunks)
    
    def get_entity_count(self) -> int:
        return len(self.entities)


# =============================================================================
# KNOWLEDGE UNIT (QuantMind Core Structure)
# =============================================================================

@dataclass
class KnowledgeUnit:
    """
    The core knowledge unit in QuantMind architecture.
    Combines chunk content with full provenance and retrieval readiness.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Source identification
    document_id: str = ""
    chunk_id: str = ""
    source_url: str = ""
    document_type: DocumentType = DocumentType.UNKNOWN
    
    # Content (Multi-Modal: T, F, M, S)
    text: str = ""
    tables: List[Table] = field(default_factory=list)
    formulas: List[Formula] = field(default_factory=list)
    figures: List[str] = field(default_factory=list)
    structure: List[str] = field(default_factory=list)  # Section hierarchy
    
    # Summarization (Adaptive)
    local_summary: str = ""
    global_context: str = ""  # From document-level summary
    
    # Tagging (Domain-Specialized)
    tags: DomainTags = field(default_factory=DomainTags)
    
    # Entities and Relationships (for KG)
    entities: List[Entity] = field(default_factory=list)
    relationships: List[Relationship] = field(default_factory=list)
    
    # Retrieval-Ready
    embedding: Optional[List[float]] = None
    
    # Provenance (Critical for verification)
    provenance: Provenance = field(default_factory=Provenance)
    
    # Verification status
    is_verified: bool = False
    verification_score: float = 0.0
    
    @classmethod
    def from_chunk(cls, chunk: Chunk, document: Document) -> 'KnowledgeUnit':
        """Create KnowledgeUnit from Chunk and Document"""
        return cls(
            document_id=document.id,
            chunk_id=chunk.id,
            source_url=document.source_url,
            document_type=document.document_type,
            text=chunk.text,
            tables=chunk.tables,
            formulas=chunk.formulas,
            figures=chunk.figures,
            structure=chunk.section_hierarchy,
            local_summary=chunk.local_summary or "",
            global_context=document.global_summary or "",
            tags=chunk.tags,
            entities=chunk.entities,
            relationships=chunk.relationships,
            embedding=chunk.embedding,
            provenance=chunk.provenance,
        )
