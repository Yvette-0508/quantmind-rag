"""
Domain-Specialized Tagger for QuantMind RAG System

Based on QuantMind's high-dimensional tagging scheme:
- Primary research area
- Secondary topics
- Methodological orientation
- Application domain
- Confidence scores for each tag

Each tag ti has confidence score ci = f(C, ti, M_tag) ∈ [0, 1]
"""

import re
import logging
from typing import List, Dict, Optional, Any, Tuple
from collections import defaultdict

from ..models.document import (
    Document, Chunk, Entity, EntityType, DomainTags, Relationship
)

logger = logging.getLogger(__name__)


# =============================================================================
# ENTITY EXTRACTOR
# =============================================================================

class EntityExtractor:
    """
    Extract named entities from financial text.
    Uses rule-based + optional NER model.
    """
    
    def __init__(self, use_spacy: bool = False):
        self.use_spacy = use_spacy
        self._nlp = None
        
        # Company name patterns
        self.company_suffixes = [
            'Inc', 'Corp', 'Corporation', 'Ltd', 'LLC', 'LP', 'PLC',
            'Co', 'Company', 'Group', 'Holdings', 'Partners'
        ]
        
        # Common ticker patterns
        self.ticker_pattern = re.compile(r'\b([A-Z]{1,5})\b')
        
        # Financial metric patterns
        self.metric_patterns = {
            'revenue': re.compile(r'(?:total\s+)?revenue|net\s+sales|sales', re.I),
            'net_income': re.compile(r'net\s+(?:income|earnings|profit)', re.I),
            'eps': re.compile(r'(?:earnings|EPS)\s+per\s+share|EPS', re.I),
            'gross_margin': re.compile(r'gross\s+(?:margin|profit)', re.I),
            'operating_income': re.compile(r'operating\s+(?:income|profit)', re.I),
            'ebitda': re.compile(r'EBITDA', re.I),
            'free_cash_flow': re.compile(r'free\s+cash\s+flow|FCF', re.I),
        }
        
        # Money pattern
        self.money_pattern = re.compile(
            r'\$[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|trillion|M|B|T))?',
            re.I
        )
        
        # Percentage pattern
        self.percentage_pattern = re.compile(r'[\d.]+\s*%')
        
        # Date patterns
        self.date_patterns = [
            re.compile(r'(?:Q[1-4]|FY)\s*\d{4}', re.I),  # Q1 2024, FY2024
            re.compile(r'(?:fiscal\s+)?(?:year|quarter)\s+\d{4}', re.I),
            re.compile(r'\d{4}'),  # Just year
        ]
    
    @property
    def nlp(self):
        """Lazy load spaCy model"""
        if self._nlp is None and self.use_spacy:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except (ImportError, OSError):
                logger.warning("spaCy not available, using rule-based extraction only")
                self.use_spacy = False
        return self._nlp
    
    def extract_entities(self, text: str, chunk_id: str = "") -> List[Entity]:
        """Extract all entities from text"""
        entities = []
        
        # Extract companies
        entities.extend(self._extract_companies(text, chunk_id))
        
        # Extract metrics
        entities.extend(self._extract_metrics(text, chunk_id))
        
        # Extract money values
        entities.extend(self._extract_money(text, chunk_id))
        
        # Extract percentages
        entities.extend(self._extract_percentages(text, chunk_id))
        
        # Extract dates
        entities.extend(self._extract_dates(text, chunk_id))
        
        # Use spaCy if available for additional entities
        if self.use_spacy and self.nlp:
            entities.extend(self._spacy_extract(text, chunk_id))
        
        return self._deduplicate_entities(entities)
    
    def _extract_companies(self, text: str, chunk_id: str) -> List[Entity]:
        """Extract company names"""
        entities = []
        
        # Pattern: Word(s) + Company suffix
        for suffix in self.company_suffixes:
            pattern = re.compile(
                rf'\b([A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*)\s+{suffix}\b'
            )
            for match in pattern.finditer(text):
                name = f"{match.group(1)} {suffix}"
                entities.append(Entity(
                    name=name,
                    type=EntityType.COMPANY,
                    source_chunk_ids=[chunk_id] if chunk_id else [],
                    confidence=0.85
                ))
        
        return entities
    
    def _extract_metrics(self, text: str, chunk_id: str) -> List[Entity]:
        """Extract financial metrics"""
        entities = []
        
        for metric_name, pattern in self.metric_patterns.items():
            if pattern.search(text):
                entities.append(Entity(
                    name=metric_name,
                    type=EntityType.METRIC,
                    source_chunk_ids=[chunk_id] if chunk_id else [],
                    confidence=0.9
                ))
        
        return entities
    
    def _extract_money(self, text: str, chunk_id: str) -> List[Entity]:
        """Extract monetary values"""
        entities = []
        
        for match in self.money_pattern.finditer(text):
            entities.append(Entity(
                name=match.group(),
                type=EntityType.MONEY,
                source_chunk_ids=[chunk_id] if chunk_id else [],
                confidence=0.95
            ))
        
        return entities
    
    def _extract_percentages(self, text: str, chunk_id: str) -> List[Entity]:
        """Extract percentage values"""
        entities = []
        
        for match in self.percentage_pattern.finditer(text):
            entities.append(Entity(
                name=match.group(),
                type=EntityType.PERCENTAGE,
                source_chunk_ids=[chunk_id] if chunk_id else [],
                confidence=0.95
            ))
        
        return entities
    
    def _extract_dates(self, text: str, chunk_id: str) -> List[Entity]:
        """Extract date/period references"""
        entities = []
        
        for pattern in self.date_patterns:
            for match in pattern.finditer(text):
                entities.append(Entity(
                    name=match.group(),
                    type=EntityType.DATE,
                    source_chunk_ids=[chunk_id] if chunk_id else [],
                    confidence=0.9
                ))
        
        return entities
    
    def _spacy_extract(self, text: str, chunk_id: str) -> List[Entity]:
        """Extract entities using spaCy NER"""
        entities = []
        
        doc = self.nlp(text[:10000])  # Limit text length
        
        type_mapping = {
            'ORG': EntityType.COMPANY,
            'PERSON': EntityType.PERSON,
            'GPE': EntityType.LOCATION,
            'LOC': EntityType.LOCATION,
            'MONEY': EntityType.MONEY,
            'PERCENT': EntityType.PERCENTAGE,
            'DATE': EntityType.DATE,
        }
        
        for ent in doc.ents:
            if ent.label_ in type_mapping:
                entities.append(Entity(
                    name=ent.text,
                    type=type_mapping[ent.label_],
                    source_chunk_ids=[chunk_id] if chunk_id else [],
                    confidence=0.8
                ))
        
        return entities
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """Remove duplicate entities"""
        seen = {}
        for entity in entities:
            key = (entity.name.lower(), entity.type)
            if key not in seen:
                seen[key] = entity
            else:
                # Merge chunk IDs
                seen[key].source_chunk_ids.extend(entity.source_chunk_ids)
        
        return list(seen.values())


# =============================================================================
# TOPIC CLASSIFIER
# =============================================================================

class TopicClassifier:
    """
    Classify document/chunk topics.
    Uses keyword-based classification with confidence scores.
    """
    
    def __init__(self):
        # Topic keywords with weights
        self.topic_keywords = {
            'risk_factors': {
                'keywords': ['risk', 'uncertainty', 'exposure', 'volatile', 'threat'],
                'weight': 1.0
            },
            'financial_performance': {
                'keywords': ['revenue', 'income', 'profit', 'margin', 'earnings', 'growth'],
                'weight': 1.0
            },
            'strategy': {
                'keywords': ['strategy', 'initiative', 'plan', 'goal', 'objective', 'vision'],
                'weight': 0.9
            },
            'operations': {
                'keywords': ['operations', 'production', 'manufacturing', 'supply chain'],
                'weight': 0.9
            },
            'market_analysis': {
                'keywords': ['market', 'competition', 'industry', 'sector', 'trends'],
                'weight': 0.9
            },
            'regulatory': {
                'keywords': ['regulation', 'compliance', 'SEC', 'legal', 'law'],
                'weight': 0.85
            },
            'technology': {
                'keywords': ['technology', 'digital', 'AI', 'innovation', 'R&D'],
                'weight': 0.85
            },
            'sustainability': {
                'keywords': ['ESG', 'sustainability', 'environmental', 'climate', 'carbon'],
                'weight': 0.8
            },
        }
    
    def classify(self, text: str) -> Tuple[str, List[str], Dict[str, float]]:
        """
        Classify text into primary and secondary topics.
        
        Returns:
            (primary_topic, secondary_topics, confidence_scores)
        """
        text_lower = text.lower()
        scores = {}
        
        for topic, config in self.topic_keywords.items():
            count = sum(1 for kw in config['keywords'] if kw in text_lower)
            if count > 0:
                # Normalize by number of keywords and apply weight
                score = (count / len(config['keywords'])) * config['weight']
                scores[topic] = min(score, 1.0)
        
        if not scores:
            return 'general', [], {}
        
        # Sort by score
        sorted_topics = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        primary = sorted_topics[0][0]
        secondary = [t[0] for t in sorted_topics[1:4] if t[1] > 0.2]
        
        return primary, secondary, scores


# =============================================================================
# DOMAIN TAGGER
# =============================================================================

class DomainTagger:
    """
    Main tagger that combines entity extraction and topic classification.
    Implements QuantMind's domain-specialized tagging scheme.
    """
    
    def __init__(self, use_spacy: bool = False):
        self.entity_extractor = EntityExtractor(use_spacy=use_spacy)
        self.topic_classifier = TopicClassifier()
    
    def tag_chunk(self, chunk: Chunk) -> Chunk:
        """Tag a single chunk with entities and topics"""
        text = chunk.get_full_content()
        
        # Extract entities
        chunk.entities = self.entity_extractor.extract_entities(text, chunk.id)
        
        # Classify topics
        primary, secondary, confidences = self.topic_classifier.classify(text)
        
        # Build domain tags
        chunk.tags = DomainTags(
            primary_topic=primary,
            secondary_topics=secondary,
            companies=[e.name for e in chunk.entities if e.type == EntityType.COMPANY],
            time_period=self._extract_time_period(chunk.entities),
            metrics=[e.name for e in chunk.entities if e.type == EntityType.METRIC],
            confidences=confidences
        )
        
        return chunk
    
    def tag_document(self, document: Document) -> Document:
        """Tag entire document"""
        logger.info(f"Tagging document: {document.title}")
        
        # Tag each chunk
        all_entities = []
        topic_counts = defaultdict(int)
        
        for chunk in document.chunks:
            self.tag_chunk(chunk)
            all_entities.extend(chunk.entities)
            topic_counts[chunk.tags.primary_topic] += 1
        
        # Aggregate document-level tags
        document.entities = self._deduplicate_entities(all_entities)
        
        # Most common primary topic becomes document primary
        if topic_counts:
            primary = max(topic_counts.items(), key=lambda x: x[1])[0]
            secondary = [t for t, _ in sorted(topic_counts.items(), key=lambda x: -x[1])[1:4]]
        else:
            primary = 'general'
            secondary = []
        
        document.tags = DomainTags(
            primary_topic=primary,
            secondary_topics=secondary,
            companies=list(set(e.name for e in document.entities if e.type == EntityType.COMPANY)),
            time_period=self._extract_time_period(document.entities),
            metrics=list(set(e.name for e in document.entities if e.type == EntityType.METRIC)),
        )
        
        logger.info(f"Tagged document with {len(document.entities)} entities, primary topic: {primary}")
        return document
    
    def _extract_time_period(self, entities: List[Entity]) -> Optional[str]:
        """Extract most relevant time period from date entities"""
        date_entities = [e for e in entities if e.type == EntityType.DATE]
        if not date_entities:
            return None
        
        # Prefer fiscal periods over years
        for entity in date_entities:
            if 'Q' in entity.name.upper() or 'FY' in entity.name.upper():
                return entity.name
        
        # Return first date found
        return date_entities[0].name
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """Deduplicate entities across chunks"""
        seen = {}
        for entity in entities:
            key = (entity.name.lower(), entity.type)
            if key not in seen:
                seen[key] = entity
            else:
                seen[key].source_chunk_ids.extend(entity.source_chunk_ids)
                seen[key].source_chunk_ids = list(set(seen[key].source_chunk_ids))
        
        return list(seen.values())
    
    def extract_relationships(self, chunk: Chunk) -> List[Relationship]:
        """
        Extract relationships between entities in a chunk.
        Used for knowledge graph construction.
        """
        relationships = []
        
        companies = [e for e in chunk.entities if e.type == EntityType.COMPANY]
        metrics = [e for e in chunk.entities if e.type == EntityType.METRIC]
        money = [e for e in chunk.entities if e.type == EntityType.MONEY]
        dates = [e for e in chunk.entities if e.type == EntityType.DATE]
        
        # Company -> reported -> Metric relationships
        for company in companies:
            for metric in metrics:
                relationships.append(Relationship(
                    source_entity_id=company.id,
                    target_entity_id=metric.id,
                    relation_type="REPORTED",
                    source_chunk_id=chunk.id,
                    temporal_scope=dates[0].name if dates else None
                ))
        
        # Company -> Metric -> Money value relationships
        for metric in metrics:
            for value in money:
                relationships.append(Relationship(
                    source_entity_id=metric.id,
                    target_entity_id=value.id,
                    relation_type="HAS_VALUE",
                    source_chunk_id=chunk.id,
                    temporal_scope=dates[0].name if dates else None
                ))
        
        return relationships
