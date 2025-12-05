"""
Tests for Domain-Specialized Tagger (tagger.py)

Tests:
1. EntityExtractor - Named entity extraction (companies, metrics, money, etc.)
2. TopicClassifier - Topic classification with confidence scores
3. DomainTagger - Combined tagging and relationship extraction
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from src.extraction.tagger import (
    EntityExtractor,
    TopicClassifier,
    DomainTagger
)
from src.models.document import (
    Document, Chunk, Entity, EntityType, DomainTags,
    DocumentType, Relationship, Table, Provenance
)


# =============================================================================
# TEST FIXTURES
# =============================================================================

@pytest.fixture
def sample_financial_text():
    """Sample financial text for testing"""
    return """
    Apple Inc. reported quarterly revenue of $85.78 billion for Q3 2024, 
    representing a 12% increase year-over-year. iPhone sales remained the 
    largest contributor at $69.7 billion. The company's Services segment 
    grew by 11% to reach $23.12 billion. Microsoft Corp. reported similar 
    strong results with revenue of $65 billion. Net income for Apple was 
    $23.6 billion, with EPS of $1.53.
    """


@pytest.fixture
def sample_risk_text():
    """Sample risk factors text"""
    return """
    RISK FACTORS: Our business faces various risks including economic 
    downturns, supply chain disruptions, and intense competition in the 
    technology sector. Changes in consumer preferences could impact demand. 
    Currency volatility and regulatory changes pose additional threats.
    We may experience uncertainty in market conditions.
    """


@pytest.fixture
def sample_strategy_text():
    """Sample strategy text"""
    return """
    Our strategy focuses on digital innovation and AI initiatives. 
    We plan to expand into new markets with a clear vision for growth.
    Key objectives include increasing R&D investment and launching 
    new technology products. Our goal is to maintain market leadership.
    """


@pytest.fixture
def sample_chunk():
    """Create a sample chunk"""
    return Chunk(
        id="chunk_001",
        document_id="doc_001",
        text="""Apple Inc. reported revenue of $383 billion in FY2024, 
        a 5% increase from the previous year. Net income reached $97 billion.""",
        token_count=50
    )


@pytest.fixture
def sample_document(sample_chunk):
    """Create a sample document with chunks"""
    chunk2 = Chunk(
        id="chunk_002",
        document_id="doc_001",
        text="""Risk factors include supply chain issues and competition. 
        The company faces uncertainty in the technology market.""",
        token_count=30
    )
    
    chunk3 = Chunk(
        id="chunk_003",
        document_id="doc_001",
        text="""Microsoft Corp. also reported strong earnings with 
        revenue of $200 billion and EPS of $9.50.""",
        token_count=30
    )
    
    return Document(
        id="doc_001",
        title="Tech Company Financial Report",
        document_type=DocumentType.SEC_10K,
        chunks=[sample_chunk, chunk2, chunk3]
    )


@pytest.fixture
def entity_extractor():
    """Create EntityExtractor without spaCy"""
    return EntityExtractor(use_spacy=False)


@pytest.fixture
def topic_classifier():
    """Create TopicClassifier"""
    return TopicClassifier()


@pytest.fixture
def domain_tagger():
    """Create DomainTagger without spaCy"""
    return DomainTagger(use_spacy=False)


# =============================================================================
# ENTITY EXTRACTOR TESTS
# =============================================================================

class TestEntityExtractor:
    """Tests for EntityExtractor"""
    
    def test_extractor_creation(self):
        """Test creating EntityExtractor"""
        extractor = EntityExtractor()
        assert extractor is not None
        assert extractor.use_spacy == False  # Default
    
    def test_extractor_with_spacy_flag(self):
        """Test creating extractor with spaCy flag"""
        extractor = EntityExtractor(use_spacy=True)
        assert extractor.use_spacy == True


class TestCompanyExtraction:
    """Tests for company name extraction"""
    
    def test_extract_company_inc(self, entity_extractor):
        """Test extracting company with Inc. suffix"""
        text = "Apple Inc. reported strong results."
        entities = entity_extractor._extract_companies(text, "chunk1")
        
        assert len(entities) >= 1
        company = next((e for e in entities if "Apple" in e.name), None)
        assert company is not None
        assert company.type == EntityType.COMPANY
    
    def test_extract_company_corp(self, entity_extractor):
        """Test extracting company with Corp suffix"""
        text = "Microsoft Corp. announced earnings."
        entities = entity_extractor._extract_companies(text, "chunk1")
        
        assert len(entities) >= 1
        company = next((e for e in entities if "Microsoft" in e.name), None)
        assert company is not None
    
    def test_extract_company_corporation(self, entity_extractor):
        """Test extracting company with Corporation suffix"""
        text = "Tesla Corporation released Q3 results."
        entities = entity_extractor._extract_companies(text, "chunk1")
        
        # Should find Tesla Corporation
        assert any("Tesla" in e.name for e in entities)
    
    def test_extract_multiple_companies(self, entity_extractor, sample_financial_text):
        """Test extracting multiple companies"""
        entities = entity_extractor._extract_companies(sample_financial_text, "chunk1")
        
        # Should find Apple Inc. and Microsoft Corp.
        company_names = [e.name for e in entities]
        assert any("Apple" in name for name in company_names)
        assert any("Microsoft" in name for name in company_names)
    
    def test_extract_company_confidence(self, entity_extractor):
        """Test company extraction confidence score"""
        text = "Amazon Inc. is a major retailer."
        entities = entity_extractor._extract_companies(text, "chunk1")
        
        assert len(entities) >= 1
        assert entities[0].confidence == 0.85
    
    def test_extract_company_with_chunk_id(self, entity_extractor):
        """Test that chunk_id is included in entity"""
        text = "Apple Inc. reported results."
        entities = entity_extractor._extract_companies(text, "chunk_123")
        
        assert len(entities) >= 1
        assert "chunk_123" in entities[0].source_chunk_ids


class TestMetricExtraction:
    """Tests for financial metric extraction"""
    
    def test_extract_revenue(self, entity_extractor):
        """Test extracting revenue metric"""
        text = "Total revenue increased significantly."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert any(e.name == "revenue" for e in entities)
    
    def test_extract_net_income(self, entity_extractor):
        """Test extracting net income metric"""
        text = "Net income was $10 billion."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert any(e.name == "net_income" for e in entities)
    
    def test_extract_eps(self, entity_extractor):
        """Test extracting EPS metric"""
        text = "Earnings per share reached $1.50."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert any(e.name == "eps" for e in entities)
    
    def test_extract_gross_margin(self, entity_extractor):
        """Test extracting gross margin metric"""
        text = "Gross margin improved to 45%."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert any(e.name == "gross_margin" for e in entities)
    
    def test_extract_ebitda(self, entity_extractor):
        """Test extracting EBITDA metric"""
        text = "EBITDA was $50 billion."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert any(e.name == "ebitda" for e in entities)
    
    def test_extract_free_cash_flow(self, entity_extractor):
        """Test extracting free cash flow metric"""
        text = "Free cash flow totaled $30 billion."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert any(e.name == "free_cash_flow" for e in entities)
    
    def test_metric_confidence(self, entity_extractor):
        """Test metric extraction confidence score"""
        text = "Revenue increased."
        entities = entity_extractor._extract_metrics(text, "chunk1")
        
        assert len(entities) >= 1
        assert entities[0].confidence == 0.9
    
    def test_extract_multiple_metrics(self, entity_extractor, sample_financial_text):
        """Test extracting multiple metrics from text"""
        entities = entity_extractor._extract_metrics(sample_financial_text, "chunk1")
        
        metric_names = [e.name for e in entities]
        assert "revenue" in metric_names
        assert "net_income" in metric_names
        assert "eps" in metric_names


class TestMoneyExtraction:
    """Tests for monetary value extraction"""
    
    def test_extract_dollar_amount(self, entity_extractor):
        """Test extracting basic dollar amount"""
        text = "Revenue was $85 billion."
        entities = entity_extractor._extract_money(text, "chunk1")
        
        # Should find "$85 billion"
        assert len(entities) >= 1
        assert entities[0].type == EntityType.MONEY
    
    def test_extract_dollar_with_decimal(self, entity_extractor):
        """Test extracting dollar amount with decimal"""
        text = "EPS was $1.53."
        entities = entity_extractor._extract_money(text, "chunk1")
        
        assert any("$1.53" in e.name for e in entities)
    
    def test_extract_dollar_with_millions(self, entity_extractor):
        """Test extracting dollar amount with millions"""
        text = "Cost was $500 million."
        entities = entity_extractor._extract_money(text, "chunk1")
        
        assert len(entities) >= 1
    
    def test_extract_dollar_with_commas(self, entity_extractor):
        """Test extracting dollar amount with commas"""
        text = "Revenue was $1,234,567."
        entities = entity_extractor._extract_money(text, "chunk1")
        
        assert len(entities) >= 1
    
    def test_money_confidence(self, entity_extractor):
        """Test money extraction confidence score"""
        text = "Price is $100."
        entities = entity_extractor._extract_money(text, "chunk1")
        
        assert len(entities) >= 1
        assert entities[0].confidence == 0.95


class TestPercentageExtraction:
    """Tests for percentage extraction"""
    
    def test_extract_percentage(self, entity_extractor):
        """Test extracting percentage"""
        text = "Growth was 12%."
        entities = entity_extractor._extract_percentages(text, "chunk1")
        
        assert len(entities) >= 1
        assert entities[0].type == EntityType.PERCENTAGE
        assert "12%" in entities[0].name
    
    def test_extract_decimal_percentage(self, entity_extractor):
        """Test extracting decimal percentage"""
        text = "Margin was 45.5%."
        entities = entity_extractor._extract_percentages(text, "chunk1")
        
        assert any("45.5%" in e.name for e in entities)
    
    def test_percentage_confidence(self, entity_extractor):
        """Test percentage extraction confidence"""
        text = "Up 10%."
        entities = entity_extractor._extract_percentages(text, "chunk1")
        
        assert entities[0].confidence == 0.95


class TestDateExtraction:
    """Tests for date/period extraction"""
    
    def test_extract_fiscal_quarter(self, entity_extractor):
        """Test extracting fiscal quarter"""
        text = "Results for Q3 2024 were strong."
        entities = entity_extractor._extract_dates(text, "chunk1")
        
        assert len(entities) >= 1
        assert any("Q3 2024" in e.name for e in entities)
    
    def test_extract_fiscal_year(self, entity_extractor):
        """Test extracting fiscal year"""
        text = "FY2024 results announced."
        entities = entity_extractor._extract_dates(text, "chunk1")
        
        assert any("FY2024" in e.name for e in entities)
    
    def test_extract_year_only(self, entity_extractor):
        """Test extracting year only"""
        text = "In 2024, the company grew."
        entities = entity_extractor._extract_dates(text, "chunk1")
        
        assert any("2024" in e.name for e in entities)
    
    def test_date_confidence(self, entity_extractor):
        """Test date extraction confidence"""
        text = "Q1 2024 results."
        entities = entity_extractor._extract_dates(text, "chunk1")
        
        assert entities[0].confidence == 0.9


class TestFullEntityExtraction:
    """Tests for complete entity extraction"""
    
    def test_extract_all_entities(self, entity_extractor, sample_financial_text):
        """Test extracting all entity types"""
        entities = entity_extractor.extract_entities(sample_financial_text, "chunk1")
        
        # Should find various entity types
        entity_types = set(e.type for e in entities)
        
        assert EntityType.COMPANY in entity_types
        assert EntityType.MONEY in entity_types
        assert EntityType.PERCENTAGE in entity_types
        assert EntityType.METRIC in entity_types
        assert EntityType.DATE in entity_types
    
    def test_deduplication(self, entity_extractor):
        """Test entity deduplication"""
        text = "Apple Inc. reported results. Apple Inc. also announced plans."
        entities = entity_extractor.extract_entities(text, "chunk1")
        
        # Should deduplicate
        apple_entities = [e for e in entities if "Apple" in e.name and e.type == EntityType.COMPANY]
        assert len(apple_entities) == 1
    
    def test_deduplication_merges_chunk_ids(self, entity_extractor):
        """Test that deduplication merges chunk IDs"""
        entities1 = [
            Entity(name="Apple", type=EntityType.COMPANY, source_chunk_ids=["c1"]),
            Entity(name="Apple", type=EntityType.COMPANY, source_chunk_ids=["c2"])
        ]
        
        deduped = entity_extractor._deduplicate_entities(entities1)
        
        assert len(deduped) == 1
        assert "c1" in deduped[0].source_chunk_ids
        assert "c2" in deduped[0].source_chunk_ids


class TestSpaCyIntegration:
    """Tests for spaCy integration"""
    
    def test_spacy_lazy_load(self):
        """Test that spaCy is lazy loaded"""
        extractor = EntityExtractor(use_spacy=True)
        
        # _nlp should be None until accessed
        assert extractor._nlp is None
    
    def test_spacy_fallback_on_import_error(self):
        """Test fallback when spaCy not available"""
        with patch.dict('sys.modules', {'spacy': None}):
            extractor = EntityExtractor(use_spacy=True)
            # Accessing nlp should trigger fallback
            nlp = extractor.nlp
            # Should have disabled spaCy
            assert extractor.use_spacy == False or nlp is None


# =============================================================================
# TOPIC CLASSIFIER TESTS
# =============================================================================

class TestTopicClassifier:
    """Tests for TopicClassifier"""
    
    def test_classifier_creation(self, topic_classifier):
        """Test creating TopicClassifier"""
        assert topic_classifier is not None
        assert len(topic_classifier.topic_keywords) > 0


class TestTopicClassification:
    """Tests for topic classification"""
    
    def test_classify_risk_factors(self, topic_classifier, sample_risk_text):
        """Test classifying risk factors topic"""
        primary, secondary, scores = topic_classifier.classify(sample_risk_text)
        
        assert primary == "risk_factors"
        assert "risk_factors" in scores
        assert scores["risk_factors"] > 0
    
    def test_classify_financial_performance(self, topic_classifier, sample_financial_text):
        """Test classifying financial performance topic"""
        primary, secondary, scores = topic_classifier.classify(sample_financial_text)
        
        assert primary == "financial_performance"
        assert scores["financial_performance"] > 0
    
    def test_classify_strategy(self, topic_classifier, sample_strategy_text):
        """Test classifying strategy topic"""
        primary, secondary, scores = topic_classifier.classify(sample_strategy_text)
        
        assert primary == "strategy" or primary == "technology"
        assert "strategy" in scores or "technology" in scores
    
    def test_classify_returns_secondary_topics(self, topic_classifier, sample_financial_text):
        """Test that secondary topics are returned"""
        primary, secondary, scores = topic_classifier.classify(sample_financial_text)
        
        # Financial text might have market_analysis as secondary
        assert isinstance(secondary, list)
    
    def test_classify_returns_scores(self, topic_classifier, sample_financial_text):
        """Test that scores are returned"""
        primary, secondary, scores = topic_classifier.classify(sample_financial_text)
        
        assert isinstance(scores, dict)
        assert all(0 <= score <= 1 for score in scores.values())
    
    def test_classify_empty_text(self, topic_classifier):
        """Test classifying empty text"""
        primary, secondary, scores = topic_classifier.classify("")
        
        assert primary == "general"
        assert secondary == []
        assert scores == {}
    
    def test_classify_no_matching_topic(self, topic_classifier):
        """Test classifying text with no matching topic"""
        text = "The quick brown fox jumps over the lazy dog."
        primary, secondary, scores = topic_classifier.classify(text)
        
        assert primary == "general"
    
    def test_secondary_topics_threshold(self, topic_classifier):
        """Test that secondary topics have score > 0.2"""
        text = """
        Our strategy focuses on revenue growth and market expansion.
        Risk factors include competition and regulatory changes.
        We invest heavily in technology and digital innovation.
        """
        primary, secondary, scores = topic_classifier.classify(text)
        
        # All secondary topics should have score > 0.2
        for topic in secondary:
            assert scores[topic] > 0.2
    
    def test_topic_weights_applied(self, topic_classifier):
        """Test that topic weights are applied correctly"""
        # risk_factors has weight 1.0
        # sustainability has weight 0.8
        assert topic_classifier.topic_keywords["risk_factors"]["weight"] == 1.0
        assert topic_classifier.topic_keywords["sustainability"]["weight"] == 0.8


# =============================================================================
# DOMAIN TAGGER TESTS
# =============================================================================

class TestDomainTagger:
    """Tests for DomainTagger"""
    
    def test_tagger_creation(self, domain_tagger):
        """Test creating DomainTagger"""
        assert domain_tagger is not None
        assert domain_tagger.entity_extractor is not None
        assert domain_tagger.topic_classifier is not None
    
    def test_tagger_with_spacy(self):
        """Test creating tagger with spaCy flag"""
        tagger = DomainTagger(use_spacy=True)
        assert tagger.entity_extractor.use_spacy == True


class TestTagChunk:
    """Tests for chunk tagging"""
    
    def test_tag_chunk_basic(self, domain_tagger, sample_chunk):
        """Test basic chunk tagging"""
        tagged = domain_tagger.tag_chunk(sample_chunk)
        
        assert tagged.entities is not None
        assert tagged.tags is not None
        assert tagged is sample_chunk  # Same object modified
    
    def test_tag_chunk_extracts_entities(self, domain_tagger, sample_chunk):
        """Test that tagging extracts entities"""
        tagged = domain_tagger.tag_chunk(sample_chunk)
        
        # Should find Apple Inc. and financial metrics
        entity_names = [e.name for e in tagged.entities]
        assert any("Apple" in name for name in entity_names)
    
    def test_tag_chunk_sets_primary_topic(self, domain_tagger, sample_chunk):
        """Test that tagging sets primary topic"""
        tagged = domain_tagger.tag_chunk(sample_chunk)
        
        assert tagged.tags.primary_topic is not None
        assert tagged.tags.primary_topic == "financial_performance"
    
    def test_tag_chunk_sets_companies(self, domain_tagger, sample_chunk):
        """Test that tagging sets companies in tags"""
        tagged = domain_tagger.tag_chunk(sample_chunk)
        
        assert any("Apple" in c for c in tagged.tags.companies)
    
    def test_tag_chunk_sets_metrics(self, domain_tagger, sample_chunk):
        """Test that tagging sets metrics in tags"""
        tagged = domain_tagger.tag_chunk(sample_chunk)
        
        assert "revenue" in tagged.tags.metrics
    
    def test_tag_chunk_sets_time_period(self, domain_tagger, sample_chunk):
        """Test that tagging extracts time period"""
        tagged = domain_tagger.tag_chunk(sample_chunk)
        
        # Should find FY2024
        assert tagged.tags.time_period is not None
        assert "2024" in tagged.tags.time_period
    
    def test_tag_chunk_with_table(self, domain_tagger):
        """Test tagging chunk with table"""
        table = Table(
            headers=["Metric", "Value"],
            rows=[["Revenue", "$100B"]]
        )
        chunk = Chunk(
            text="Apple Inc. financial summary:",
            tables=[table]
        )
        
        tagged = domain_tagger.tag_chunk(chunk)
        
        # Should extract entities from table content too
        assert tagged.entities is not None


class TestTagDocument:
    """Tests for document tagging"""
    
    def test_tag_document_basic(self, domain_tagger, sample_document):
        """Test basic document tagging"""
        tagged = domain_tagger.tag_document(sample_document)
        
        assert tagged.entities is not None
        assert tagged.tags is not None
        assert tagged is sample_document
    
    def test_tag_document_tags_all_chunks(self, domain_tagger, sample_document):
        """Test that all chunks are tagged"""
        tagged = domain_tagger.tag_document(sample_document)
        
        for chunk in tagged.chunks:
            assert chunk.tags is not None
            assert chunk.entities is not None
    
    def test_tag_document_aggregates_entities(self, domain_tagger, sample_document):
        """Test that entities are aggregated across chunks"""
        tagged = domain_tagger.tag_document(sample_document)
        
        # Should have entities from all chunks
        assert len(tagged.entities) > 0
        
        # Should have both Apple and Microsoft
        entity_names = [e.name for e in tagged.entities]
        assert any("Apple" in name for name in entity_names)
        assert any("Microsoft" in name for name in entity_names)
    
    def test_tag_document_deduplicates_entities(self, domain_tagger, sample_document):
        """Test entity deduplication at document level"""
        tagged = domain_tagger.tag_document(sample_document)
        
        # Check for duplicates
        seen = set()
        for entity in tagged.entities:
            key = (entity.name.lower(), entity.type)
            assert key not in seen, f"Duplicate entity: {entity.name}"
            seen.add(key)
    
    def test_tag_document_primary_topic_from_chunks(self, domain_tagger, sample_document):
        """Test that document primary topic is most common chunk topic"""
        tagged = domain_tagger.tag_document(sample_document)
        
        # Count chunk topics
        topic_counts = {}
        for chunk in tagged.chunks:
            topic = chunk.tags.primary_topic
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        # Document topic should be most common
        expected_primary = max(topic_counts.items(), key=lambda x: x[1])[0]
        assert tagged.tags.primary_topic == expected_primary
    
    def test_tag_document_sets_companies(self, domain_tagger, sample_document):
        """Test document-level company list"""
        tagged = domain_tagger.tag_document(sample_document)
        
        assert len(tagged.tags.companies) > 0


class TestExtractTimePeriod:
    """Tests for time period extraction"""
    
    def test_extract_time_period_fiscal_quarter(self, domain_tagger):
        """Test extracting fiscal quarter"""
        entities = [
            Entity(name="Q3 2024", type=EntityType.DATE),
            Entity(name="2024", type=EntityType.DATE)
        ]
        
        period = domain_tagger._extract_time_period(entities)
        
        # Should prefer Q3 2024 over just 2024
        assert period == "Q3 2024"
    
    def test_extract_time_period_fiscal_year(self, domain_tagger):
        """Test extracting fiscal year"""
        entities = [
            Entity(name="FY2024", type=EntityType.DATE),
            Entity(name="2024", type=EntityType.DATE)
        ]
        
        period = domain_tagger._extract_time_period(entities)
        
        # Should prefer FY2024
        assert period == "FY2024"
    
    def test_extract_time_period_no_dates(self, domain_tagger):
        """Test when no date entities exist"""
        entities = [
            Entity(name="Apple", type=EntityType.COMPANY)
        ]
        
        period = domain_tagger._extract_time_period(entities)
        
        assert period is None
    
    def test_extract_time_period_year_only(self, domain_tagger):
        """Test extracting year only"""
        entities = [
            Entity(name="2024", type=EntityType.DATE)
        ]
        
        period = domain_tagger._extract_time_period(entities)
        
        assert period == "2024"


class TestExtractRelationships:
    """Tests for relationship extraction"""
    
    def test_extract_relationships_basic(self, domain_tagger):
        """Test basic relationship extraction"""
        chunk = Chunk(
            id="chunk_001",
            text="Apple Inc. reported revenue of $383 billion in Q3 2024."
        )
        
        # First tag the chunk
        domain_tagger.tag_chunk(chunk)
        
        # Then extract relationships
        relationships = domain_tagger.extract_relationships(chunk)
        
        assert len(relationships) > 0
    
    def test_extract_reported_relationship(self, domain_tagger):
        """Test extracting REPORTED relationship"""
        chunk = Chunk(text="Apple Inc. reported revenue growth.")
        domain_tagger.tag_chunk(chunk)
        
        relationships = domain_tagger.extract_relationships(chunk)
        
        # Should have Company -> REPORTED -> Metric
        reported_rels = [r for r in relationships if r.relation_type == "REPORTED"]
        assert len(reported_rels) > 0
    
    def test_extract_has_value_relationship(self, domain_tagger):
        """Test extracting HAS_VALUE relationship"""
        chunk = Chunk(text="Revenue was $383 billion.")
        domain_tagger.tag_chunk(chunk)
        
        relationships = domain_tagger.extract_relationships(chunk)
        
        # Should have Metric -> HAS_VALUE -> Money
        value_rels = [r for r in relationships if r.relation_type == "HAS_VALUE"]
        assert len(value_rels) > 0
    
    def test_relationship_temporal_scope(self, domain_tagger):
        """Test that relationships include temporal scope"""
        chunk = Chunk(text="Apple Inc. reported revenue of $383 billion in Q3 2024.")
        domain_tagger.tag_chunk(chunk)
        
        relationships = domain_tagger.extract_relationships(chunk)
        
        # At least one relationship should have temporal scope
        has_temporal = any(r.temporal_scope is not None for r in relationships)
        assert has_temporal
    
    def test_relationship_source_chunk_id(self, domain_tagger):
        """Test that relationships include source chunk ID"""
        chunk = Chunk(id="test_chunk", text="Apple Inc. revenue was high.")
        domain_tagger.tag_chunk(chunk)
        
        relationships = domain_tagger.extract_relationships(chunk)
        
        for rel in relationships:
            assert rel.source_chunk_id == "test_chunk"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for complete tagging pipeline"""
    
    def test_full_document_tagging_pipeline(self, domain_tagger, sample_document):
        """Test complete document tagging pipeline"""
        # Tag document
        tagged_doc = domain_tagger.tag_document(sample_document)
        
        # Verify document-level tags
        assert tagged_doc.tags is not None
        assert tagged_doc.tags.primary_topic is not None
        assert len(tagged_doc.entities) > 0
        
        # Verify all chunks are tagged
        for chunk in tagged_doc.chunks:
            assert chunk.tags is not None
            assert chunk.tags.primary_topic is not None
        
        # Extract relationships from all chunks
        all_relationships = []
        for chunk in tagged_doc.chunks:
            rels = domain_tagger.extract_relationships(chunk)
            all_relationships.extend(rels)
        
        # Should have relationships
        assert len(all_relationships) > 0
    
    def test_tagging_preserves_document_structure(self, domain_tagger, sample_document):
        """Test that tagging doesn't modify document structure"""
        original_chunk_count = len(sample_document.chunks)
        original_chunk_ids = [c.id for c in sample_document.chunks]
        original_title = sample_document.title
        
        domain_tagger.tag_document(sample_document)
        
        assert len(sample_document.chunks) == original_chunk_count
        assert [c.id for c in sample_document.chunks] == original_chunk_ids
        assert sample_document.title == original_title
    
    def test_tagging_real_financial_report(self, domain_tagger):
        """Test tagging realistic financial report content"""
        chunks = [
            Chunk(text="""
                Apple Inc. reported quarterly revenue of $94.8 billion for the fiscal 
                2024 first quarter. iPhone revenue was $69.7 billion, up 6% year over year.
                Services revenue reached a new all-time record of $23.1 billion.
            """),
            Chunk(text="""
                RISK FACTORS: The Company's business, reputation, results of operations,
                financial condition and stock price can be affected by a number of factors,
                whether currently known or unknown, including intense competition and rapid
                technological change.
            """),
            Chunk(text="""
                Our strategy focuses on innovation in products and services. We continue
                to invest in research and development, with R&D expenses of $7.7 billion.
                We plan to expand our digital initiatives and AI capabilities.
            """)
        ]
        
        doc = Document(
            title="Apple 10-K FY2024",
            document_type=DocumentType.SEC_10K,
            chunks=chunks
        )
        
        tagged = domain_tagger.tag_document(doc)
        
        # Verify comprehensive tagging
        assert "Apple" in str(tagged.tags.companies)
        assert "revenue" in tagged.tags.metrics
        
        # Verify multiple topics detected
        chunk_topics = [c.tags.primary_topic for c in tagged.chunks]
        assert "financial_performance" in chunk_topics
        assert "operations" in chunk_topics


class TestEdgeCases:
    """Tests for edge cases"""
    
    def test_empty_chunk(self, domain_tagger):
        """Test tagging empty chunk"""
        chunk = Chunk(text="")
        tagged = domain_tagger.tag_chunk(chunk)
        
        assert tagged.tags is not None
        assert tagged.tags.primary_topic == "general"
    
    def test_chunk_with_only_numbers(self, domain_tagger):
        """Test chunk with only numbers"""
        chunk = Chunk(text="$100 $200 $300 15% 20% 25%")
        tagged = domain_tagger.tag_chunk(chunk)
        
        # Should find money and percentage entities
        assert any(e.type == EntityType.MONEY for e in tagged.entities)
        assert any(e.type == EntityType.PERCENTAGE for e in tagged.entities)
    
    def test_document_with_no_chunks(self, domain_tagger):
        """Test tagging document with no chunks"""
        doc = Document(title="Empty", chunks=[])
        tagged = domain_tagger.tag_document(doc)
        
        assert tagged.tags is not None
        assert tagged.tags.primary_topic == "general"
    
    def test_special_characters_in_text(self, domain_tagger):
        """Test handling special characters"""
        chunk = Chunk(text="Apple Inc.™ revenue: $100B (±5%) — see note® © 2024")
        
        # Should not crash
        tagged = domain_tagger.tag_chunk(chunk)
        assert tagged.tags is not None
    
    def test_unicode_content(self, domain_tagger):
        """Test handling unicode content"""
        chunk = Chunk(text="Revenue: ¥10,000万 (€85M equivalent). Apple Inc. Q3 2024")
        
        # Should not crash
        tagged = domain_tagger.tag_chunk(chunk)
        assert tagged.entities is not None


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

