"""
Tests for Data Models (document.py & query.py)

测试内容：
1. 数据类能正确实例化
2. 默认值是否正确
3. 嵌套关系是否正常
4. 方法是否正常工作
"""

import pytest
from datetime import datetime

# 导入 document.py 中的模型
from src.models.document import (
    # Enums
    DocumentType, SourceTier, ContentFreshness, EntityType,
    # Dataclasses
    Entity, Relationship, Table, Formula, Hyperlink,
    DomainTags, Provenance, Chunk, Document, KnowledgeUnit
)

# 导入 query.py 中的模型
from src.models.query import (
    # Enums
    QueryType, RetrievalStrategy, VerificationLevel,
    # Dataclasses
    QueryFilters, QuerySettings, QueryRequest, ParsedQuery,
    RetrievalHop, RetrievalResult, Citation, VerificationResult,
    QueryResponse, ContextPack
)


# =============================================================================
# DOCUMENT.PY 测试
# =============================================================================

class TestEnums:
    """测试枚举类型"""
    
    def test_document_type_values(self):
        """测试 DocumentType 枚举值"""
        assert DocumentType.SEC_10K.value == "10-K"
        assert DocumentType.SEC_10Q.value == "10-Q"
        assert DocumentType.EARNINGS_CALL.value == "earnings_call"
        assert DocumentType.PDF.value == "pdf"
    
    def test_source_tier_ordering(self):
        """测试 SourceTier 可信度排序"""
        # Tier 值越小越可信
        assert SourceTier.TIER_1_AUTHORITATIVE.value < SourceTier.TIER_2_VERIFIED.value
        assert SourceTier.TIER_2_VERIFIED.value < SourceTier.TIER_3_SECONDARY.value
        assert SourceTier.TIER_4_UNVERIFIED.value < SourceTier.TIER_5_BLACKLISTED.value
    
    def test_entity_type(self):
        """测试 EntityType 枚举"""
        assert EntityType.COMPANY.value == "company"
        assert EntityType.METRIC.value == "metric"
        assert EntityType.MONEY.value == "money"


class TestEntity:
    """测试 Entity 数据类"""
    
    def test_entity_creation(self):
        """测试创建 Entity"""
        entity = Entity(
            name="Apple Inc.",
            type=EntityType.COMPANY,
            confidence=0.95
        )
        assert entity.name == "Apple Inc."
        assert entity.type == EntityType.COMPANY
        assert entity.confidence == 0.95
    
    def test_entity_default_values(self):
        """测试 Entity 默认值"""
        entity = Entity()
        assert entity.name == ""
        assert entity.type == EntityType.COMPANY  # 默认是公司
        assert entity.confidence == 1.0
        assert entity.aliases == []
    
    def test_entity_normalized_name(self):
        """测试 __post_init__ 自动设置 normalized_name"""
        entity = Entity(name="Apple Inc.")
        assert entity.normalized_name == "apple inc."  # 自动小写化


class TestTable:
    """测试 Table 数据类"""
    
    def test_table_creation(self):
        """测试创建 Table"""
        table = Table(
            headers=["Metric", "FY2024", "FY2023"],
            rows=[
                ["Revenue", "$383B", "$350B"],
                ["Net Income", "$97B", "$90B"]
            ],
            caption="Financial Summary"
        )
        assert len(table.headers) == 3
        assert len(table.rows) == 2
    
    def test_table_to_markdown(self):
        """测试 to_markdown() 方法"""
        table = Table(
            headers=["Name", "Value"],
            rows=[["Revenue", "$100"]]
        )
        md = table.to_markdown()
        assert "| Name | Value |" in md
        assert "| --- | --- |" in md
        assert "| Revenue | $100 |" in md
    
    def test_empty_table_to_markdown(self):
        """测试空表格的 markdown 输出"""
        table = Table()
        assert table.to_markdown() == ""


class TestProvenance:
    """测试 Provenance 数据类"""
    
    def test_provenance_creation(self):
        """测试创建 Provenance"""
        prov = Provenance(
            source_url="https://sec.gov/10k.html",
            source_tier=SourceTier.TIER_1_AUTHORITATIVE,
            page_number=42,
            section="Risk Factors"
        )
        assert prov.source_url == "https://sec.gov/10k.html"
        assert prov.source_tier == SourceTier.TIER_1_AUTHORITATIVE
        assert prov.page_number == 42
    
    def test_calculate_hash(self):
        """测试 calculate_hash() 方法"""
        prov = Provenance()
        hash1 = prov.calculate_hash("Hello World")
        hash2 = prov.calculate_hash("Hello World")
        hash3 = prov.calculate_hash("Different Content")
        
        assert hash1 == hash2  # 相同内容，相同 hash
        assert hash1 != hash3  # 不同内容，不同 hash
        assert len(hash1) == 16  # hash 长度为 16


class TestChunk:
    """测试 Chunk 数据类"""
    
    def test_chunk_creation(self):
        """测试创建 Chunk"""
        chunk = Chunk(
            text="Apple reported revenue of $383 billion.",
            document_id="doc_001"
        )
        assert chunk.text == "Apple reported revenue of $383 billion."
        assert chunk.document_id == "doc_001"
        assert chunk.id != ""  # 自动生成 UUID
    
    def test_chunk_with_entities(self):
        """测试 Chunk 包含实体"""
        entity1 = Entity(name="Apple", type=EntityType.COMPANY)
        entity2 = Entity(name="$383 billion", type=EntityType.MONEY)
        
        chunk = Chunk(
            text="Apple reported revenue of $383 billion.",
            entities=[entity1, entity2]
        )
        assert len(chunk.entities) == 2
        assert chunk.entities[0].name == "Apple"
    
    def test_chunk_with_tables(self):
        """测试 Chunk 包含表格"""
        table = Table(headers=["Q1", "Q2"], rows=[["$100", "$120"]])
        chunk = Chunk(text="Revenue by quarter:", tables=[table])
        
        assert len(chunk.tables) == 1
    
    def test_get_full_content(self):
        """测试 get_full_content() 方法"""
        table = Table(
            headers=["Metric", "Value"],
            rows=[["Revenue", "$100"]],
            caption="Summary"
        )
        chunk = Chunk(text="Financial data:", tables=[table])
        
        content = chunk.get_full_content()
        assert "Financial data:" in content
        assert "[Table: Summary]" in content
        assert "| Metric | Value |" in content


class TestDocument:
    """测试 Document 数据类"""
    
    def test_document_creation(self):
        """测试创建 Document"""
        doc = Document(
            title="Apple 10-K 2024",
            source_url="https://sec.gov/apple-10k.html",
            document_type=DocumentType.SEC_10K
        )
        assert doc.title == "Apple 10-K 2024"
        assert doc.document_type == DocumentType.SEC_10K
    
    def test_document_with_chunks(self):
        """测试 Document 包含多个 Chunks"""
        chunk1 = Chunk(text="Section 1 content")
        chunk2 = Chunk(text="Section 2 content")
        
        doc = Document(
            title="Test Document",
            chunks=[chunk1, chunk2]
        )
        assert doc.get_chunk_count() == 2
    
    def test_document_with_entities(self):
        """测试 Document 包含实体"""
        entities = [
            Entity(name="Apple", type=EntityType.COMPANY),
            Entity(name="Tim Cook", type=EntityType.PERSON)
        ]
        doc = Document(title="Test", entities=entities)
        
        assert doc.get_entity_count() == 2


class TestKnowledgeUnit:
    """测试 KnowledgeUnit 数据类"""
    
    def test_knowledge_unit_from_chunk(self):
        """测试从 Chunk 和 Document 创建 KnowledgeUnit"""
        # 创建 Document
        doc = Document(
            title="Apple 10-K",
            source_url="https://sec.gov/apple",
            document_type=DocumentType.SEC_10K,
            global_summary="Apple's annual report..."
        )
        
        # 创建 Chunk
        chunk = Chunk(
            text="Revenue was $383 billion.",
            local_summary="Revenue summary",
            document_id=doc.id,
            entities=[Entity(name="Apple", type=EntityType.COMPANY)]
        )
        
        # 转换为 KnowledgeUnit
        ku = KnowledgeUnit.from_chunk(chunk, doc)
        
        assert ku.document_id == doc.id
        assert ku.chunk_id == chunk.id
        assert ku.text == chunk.text
        assert ku.local_summary == "Revenue summary"
        assert ku.global_context == "Apple's annual report..."
        assert ku.document_type == DocumentType.SEC_10K


# =============================================================================
# QUERY.PY 测试
# =============================================================================

class TestQueryEnums:
    """测试查询相关枚举"""
    
    def test_query_type(self):
        """测试 QueryType 枚举"""
        assert QueryType.SIMPLE.value == "simple"
        assert QueryType.COMPARATIVE.value == "comparative"
        assert QueryType.MULTI_HOP.value == "multi_hop"
    
    def test_retrieval_strategy(self):
        """测试 RetrievalStrategy 枚举"""
        assert RetrievalStrategy.SINGLE_SHOT.value == "single_shot"
        assert RetrievalStrategy.ITERATIVE.value == "iterative"
    
    def test_verification_level(self):
        """测试 VerificationLevel 枚举"""
        assert VerificationLevel.NONE.value == "none"
        assert VerificationLevel.STRICT.value == "strict"


class TestQueryFilters:
    """测试 QueryFilters 数据类"""
    
    def test_default_filters(self):
        """测试默认过滤器"""
        filters = QueryFilters()
        assert filters.date_range is None
        assert filters.companies == []
        assert filters.document_types == []
    
    def test_custom_filters(self):
        """测试自定义过滤器"""
        filters = QueryFilters(
            companies=["AAPL", "MSFT"],
            source_tiers=[1, 2],
            topics=["revenue", "growth"]
        )
        assert "AAPL" in filters.companies
        assert 1 in filters.source_tiers


class TestQueryRequest:
    """测试 QueryRequest 数据类"""
    
    def test_simple_request(self):
        """测试简单请求"""
        request = QueryRequest(query="What is Apple's revenue?")
        assert request.query == "What is Apple's revenue?"
        assert request.id != ""  # 自动生成
    
    def test_request_with_filters(self):
        """测试带过滤器的请求"""
        filters = QueryFilters(companies=["AAPL"])
        settings = QuerySettings(max_chunks=5, rerank=True)
        
        request = QueryRequest(
            query="Apple revenue",
            filters=filters,
            settings=settings
        )
        assert request.filters.companies == ["AAPL"]
        assert request.settings.max_chunks == 5


class TestParsedQuery:
    """测试 ParsedQuery 数据类"""
    
    def test_parsed_query(self):
        """测试解析后的查询"""
        entity = Entity(name="Apple", type=EntityType.COMPANY)
        
        parsed = ParsedQuery(
            original_query="What is Apple's revenue in Q3 2024?",
            query_type=QueryType.TEMPORAL,
            recommended_strategy=RetrievalStrategy.ITERATIVE,
            entities=[entity],
            temporal_references=["Q3 2024"],
            metrics_requested=["revenue"],
            enhanced_query="Apple Q3 2024 revenue financial results"
        )
        
        assert parsed.query_type == QueryType.TEMPORAL
        assert "Q3 2024" in parsed.temporal_references
        assert parsed.entities[0].name == "Apple"


class TestRetrievalResult:
    """测试 RetrievalResult 数据类"""
    
    def test_retrieval_result(self):
        """测试检索结果"""
        result = RetrievalResult(
            strategy_used=RetrievalStrategy.HYBRID,
            total_tokens=3500,
            retrieval_time_ms=150
        )
        assert result.strategy_used == RetrievalStrategy.HYBRID
        assert result.total_tokens == 3500


class TestCitation:
    """测试 Citation 数据类"""
    
    def test_citation(self):
        """测试引用"""
        citation = Citation(
            claim_text="Revenue was $383 billion",
            source_url="https://sec.gov/apple",
            source_title="Apple 10-K 2024",
            page_number=42,
            supporting_quote="Total revenue: $383 billion",
            source_tier=SourceTier.TIER_1_AUTHORITATIVE,
            is_verified=True
        )
        assert citation.claim_text == "Revenue was $383 billion"
        assert citation.is_verified == True


class TestQueryResponse:
    """测试 QueryResponse 数据类"""
    
    def test_query_response(self):
        """测试完整响应"""
        response = QueryResponse(
            answer="Apple's revenue was $383 billion in FY2024.",
            confidence_score=0.92,
            follow_up_questions=["How does this compare to last year?"]
        )
        assert response.answer != ""
        assert response.confidence_score == 0.92
        assert len(response.follow_up_questions) == 1
    
    def test_response_to_dict(self):
        """测试 to_dict() 方法"""
        citation = Citation(
            claim_text="Revenue $383B",
            source_title="Apple 10-K",
            source_url="https://sec.gov"
        )
        response = QueryResponse(
            answer="Test answer",
            citations=[citation],
            confidence_score=0.9
        )
        
        result = response.to_dict()
        assert result["answer"] == "Test answer"
        assert result["confidence"] == 0.9
        assert len(result["citations"]) == 1


class TestContextPack:
    """测试 ContextPack 数据类"""
    
    def test_add_unit_within_budget(self):
        """测试在预算内添加单元"""
        pack = ContextPack(budget_tokens=1000)
        
        ku = KnowledgeUnit(text="Test content", chunk_id="c1")
        result = pack.add_unit(ku, tokens=200)
        
        assert result == True
        assert len(pack.knowledge_units) == 1
        assert pack.total_tokens == 200
        assert "c1" in pack.included_chunk_ids
    
    def test_add_unit_exceeds_budget(self):
        """测试超出预算时拒绝添加"""
        pack = ContextPack(budget_tokens=100)
        
        ku = KnowledgeUnit(text="Long content", chunk_id="c1")
        result = pack.add_unit(ku, tokens=200)
        
        assert result == False
        assert len(pack.knowledge_units) == 0
        assert "c1" in pack.excluded_chunk_ids
        assert pack.exclusion_reasons["c1"] == "token_budget_exceeded"
    
    def test_format_for_llm(self):
        """测试格式化 LLM 上下文"""
        pack = ContextPack()
        
        ku1 = KnowledgeUnit(
            text="Apple revenue was $383B.",
            chunk_id="c1",
            provenance=Provenance(source_url="https://sec.gov", page_number=42)
        )
        ku2 = KnowledgeUnit(
            text="Microsoft revenue was $200B.",
            chunk_id="c2",
            provenance=Provenance(source_url="https://sec.gov")
        )
        
        pack.add_unit(ku1, 100)
        pack.add_unit(ku2, 100)
        
        formatted = pack.format_for_llm()
        
        assert "[Source 1:" in formatted
        assert "[Source 2:" in formatted
        assert "Apple revenue" in formatted
        assert "(Page 42)" in formatted


# =============================================================================
# 集成测试：完整数据流
# =============================================================================

class TestIntegration:
    """测试完整的数据流"""
    
    def test_full_document_pipeline(self):
        """测试完整的文档处理流程"""
        # 1. 创建实体
        entity = Entity(name="Apple Inc.", type=EntityType.COMPANY)
        
        # 2. 创建表格
        table = Table(
            headers=["Year", "Revenue"],
            rows=[["2024", "$383B"], ["2023", "$350B"]]
        )
        
        # 3. 创建 Chunk
        chunk = Chunk(
            text="Apple reported strong financial results.",
            tables=[table],
            entities=[entity],
            tags=DomainTags(
                primary_topic="financial_performance",
                companies=["Apple Inc."]
            ),
            provenance=Provenance(
                source_url="https://sec.gov/apple",
                source_tier=SourceTier.TIER_1_AUTHORITATIVE,
                page_number=5
            )
        )
        
        # 4. 创建 Document
        doc = Document(
            title="Apple 10-K 2024",
            document_type=DocumentType.SEC_10K,
            chunks=[chunk],
            entities=[entity],
            global_summary="Apple's annual financial report."
        )
        
        # 5. 转换为 KnowledgeUnit
        ku = KnowledgeUnit.from_chunk(chunk, doc)
        
        # 验证完整链路
        assert doc.get_chunk_count() == 1
        assert ku.global_context == "Apple's annual financial report."
        assert ku.provenance.source_tier == SourceTier.TIER_1_AUTHORITATIVE
    
    def test_full_query_pipeline(self):
        """测试完整的查询处理流程"""
        # 1. 创建请求
        request = QueryRequest(
            query="What is Apple's revenue?",
            filters=QueryFilters(companies=["AAPL"]),
            settings=QuerySettings(max_chunks=10, verification_level=VerificationLevel.STANDARD)
        )
        
        # 2. 模拟解析
        parsed = ParsedQuery(
            original_query=request.query,
            query_type=QueryType.SIMPLE,
            recommended_strategy=RetrievalStrategy.SINGLE_SHOT,
            entities=[Entity(name="Apple", type=EntityType.COMPANY)]
        )
        
        # 3. 模拟检索结果
        retrieval = RetrievalResult(
            strategy_used=parsed.recommended_strategy,
            retrieval_time_ms=100
        )
        
        # 4. 创建引用
        citation = Citation(
            claim_text="Revenue was $383B",
            source_title="Apple 10-K",
            is_verified=True
        )
        
        # 5. 创建验证结果
        verification = VerificationResult(
            is_verified=True,
            claims_total=1,
            claims_verified=1
        )
        
        # 6. 创建最终响应
        response = QueryResponse(
            query_id=request.id,
            answer="Apple's revenue was $383 billion.",
            citations=[citation],
            verification=verification,
            parsed_query=parsed,
            retrieval_result=retrieval
        )
        
        # 验证完整链路
        assert response.verification.is_verified == True
        assert len(response.citations) == 1
        assert response.parsed_query.query_type == QueryType.SIMPLE


# =============================================================================
# 运行测试
# =============================================================================

if __name__ == "__main__":
    # 运行所有测试
    pytest.main([__file__, "-v"])

