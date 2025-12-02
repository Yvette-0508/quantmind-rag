"""
Adaptive Retriever for QuantMind RAG System

Based on QuantMind's Intelligent Retrieval Stage:
- Simple queries: R = Retrieve(q, K)
- Complex queries: Rt = Retrieve(q ⊕ Rt-1, K) - DeepResearch

Supports:
- Single-shot RAG
- Iterative DeepResearch
- Graph traversal
- Hybrid retrieval
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from ..models.document import Chunk, KnowledgeUnit, Entity
from ..models.query import (
    QueryRequest, ParsedQuery, QueryType, RetrievalStrategy,
    RetrievalResult, RetrievalHop, ContextPack
)
from ..storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


# =============================================================================
# QUERY PARSER
# =============================================================================

class QueryParser:
    """
    Parse and classify queries to determine retrieval strategy.
    Based on QuantMind's adaptive strategy selection.
    """
    
    def __init__(self):
        # Keywords indicating query complexity
        self.comparative_keywords = ['compare', 'vs', 'versus', 'difference', 'better', 'worse']
        self.temporal_keywords = ['trend', 'change', 'growth', 'decline', 'over time', 'history']
        self.causal_keywords = ['why', 'how', 'cause', 'reason', 'because', 'impact', 'effect']
        self.aggregative_keywords = ['summary', 'overview', 'all', 'total', 'combined']
    
    def parse(self, request: QueryRequest) -> ParsedQuery:
        """Parse query and determine retrieval strategy"""
        query = request.query.lower()
        
        # Classify query type
        query_type = self._classify_query_type(query)
        
        # Determine retrieval strategy
        strategy = self._determine_strategy(query_type)
        
        # Extract entities and keywords
        entities = self._extract_query_entities(request.query)
        keywords = self._extract_keywords(request.query)
        temporal_refs = self._extract_temporal_references(request.query)
        
        return ParsedQuery(
            original_query=request.query,
            query_type=query_type,
            recommended_strategy=strategy,
            entities=entities,
            temporal_references=temporal_refs,
            search_keywords=keywords,
            enhanced_query=self._enhance_query(request.query, entities),
            classification_confidence=0.8
        )
    
    def _classify_query_type(self, query: str) -> QueryType:
        """Classify the type of query"""
        if any(kw in query for kw in self.comparative_keywords):
            return QueryType.COMPARATIVE
        elif any(kw in query for kw in self.temporal_keywords):
            return QueryType.TEMPORAL
        elif any(kw in query for kw in self.causal_keywords):
            return QueryType.CAUSAL
        elif any(kw in query for kw in self.aggregative_keywords):
            return QueryType.AGGREGATIVE
        elif '?' in query and len(query.split()) > 10:
            return QueryType.MULTI_HOP
        else:
            return QueryType.SIMPLE
    
    def _determine_strategy(self, query_type: QueryType) -> RetrievalStrategy:
        """Map query type to retrieval strategy"""
        mapping = {
            QueryType.SIMPLE: RetrievalStrategy.SINGLE_SHOT,
            QueryType.COMPARATIVE: RetrievalStrategy.HYBRID,
            QueryType.TEMPORAL: RetrievalStrategy.ITERATIVE,
            QueryType.CAUSAL: RetrievalStrategy.ITERATIVE,
            QueryType.AGGREGATIVE: RetrievalStrategy.HYBRID,
            QueryType.MULTI_HOP: RetrievalStrategy.ITERATIVE,
        }
        return mapping.get(query_type, RetrievalStrategy.SINGLE_SHOT)
    
    def _extract_query_entities(self, query: str) -> List[Entity]:
        """Extract entities from query"""
        from ..extraction.tagger import EntityExtractor
        extractor = EntityExtractor()
        return extractor.extract_entities(query)
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract important keywords from query"""
        # Simple keyword extraction - remove stopwords
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'what', 'how', 'why', 
                     'when', 'where', 'which', 'who', 'in', 'on', 'at', 'to', 'for', 'of',
                     'and', 'or', 'but', 'with', 'from', 'by', 'about', 'as', 'into'}
        
        words = query.lower().split()
        keywords = [w.strip('?.,!') for w in words if w.lower() not in stopwords and len(w) > 2]
        return keywords
    
    def _extract_temporal_references(self, query: str) -> List[str]:
        """Extract time period references"""
        import re
        patterns = [
            r'(?:Q[1-4]|FY)\s*\d{4}',
            r'\d{4}',
            r'(?:last|this|next)\s+(?:year|quarter|month)',
        ]
        
        refs = []
        for pattern in patterns:
            refs.extend(re.findall(pattern, query, re.I))
        return refs
    
    def _enhance_query(self, query: str, entities: List[Entity]) -> str:
        """Enhance query with entity context"""
        # Add entity types to query for better retrieval
        entity_context = []
        for e in entities:
            if e.type.value == 'company':
                entity_context.append(f"company:{e.name}")
            elif e.type.value == 'metric':
                entity_context.append(f"metric:{e.name}")
        
        if entity_context:
            return f"{query} [{' '.join(entity_context)}]"
        return query


# =============================================================================
# RERANKER
# =============================================================================

class Reranker:
    """Rerank retrieved chunks for better relevance"""
    
    def __init__(self, use_cross_encoder: bool = False):
        self.use_cross_encoder = use_cross_encoder
        self._model = None
    
    def rerank(
        self,
        query: str,
        chunks_with_scores: List[Tuple[Chunk, float]],
        top_k: int = 10
    ) -> List[Tuple[Chunk, float]]:
        """Rerank chunks based on query relevance"""
        
        if self.use_cross_encoder:
            return self._cross_encoder_rerank(query, chunks_with_scores, top_k)
        else:
            return self._heuristic_rerank(query, chunks_with_scores, top_k)
    
    def _heuristic_rerank(
        self,
        query: str,
        chunks_with_scores: List[Tuple[Chunk, float]],
        top_k: int
    ) -> List[Tuple[Chunk, float]]:
        """Simple heuristic reranking"""
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        reranked = []
        for chunk, base_score in chunks_with_scores:
            # Boost based on keyword overlap
            chunk_words = set(chunk.text.lower().split())
            overlap = len(query_words & chunk_words) / max(len(query_words), 1)
            
            # Boost based on source tier (lower is better)
            tier_boost = (5 - chunk.provenance.source_tier.value) * 0.05
            
            # Boost if query entities appear in chunk
            entity_boost = 0
            for entity in chunk.entities:
                if entity.name.lower() in query_lower:
                    entity_boost += 0.1
            
            final_score = base_score + (overlap * 0.2) + tier_boost + min(entity_boost, 0.2)
            reranked.append((chunk, min(final_score, 1.0)))
        
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]
    
    def _cross_encoder_rerank(
        self,
        query: str,
        chunks_with_scores: List[Tuple[Chunk, float]],
        top_k: int
    ) -> List[Tuple[Chunk, float]]:
        """Rerank using cross-encoder model"""
        try:
            from sentence_transformers import CrossEncoder
            if self._model is None:
                self._model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            
            pairs = [(query, chunk.text) for chunk, _ in chunks_with_scores]
            scores = self._model.predict(pairs)
            
            reranked = [(chunk, float(score)) 
                       for (chunk, _), score in zip(chunks_with_scores, scores)]
            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked[:top_k]
        except ImportError:
            logger.warning("Cross-encoder not available, falling back to heuristic")
            return self._heuristic_rerank(query, chunks_with_scores, top_k)


# =============================================================================
# ADAPTIVE RETRIEVER
# =============================================================================

class AdaptiveRetriever:
    """
    Main retriever implementing QuantMind's adaptive strategies.
    
    Strategies:
    - SINGLE_SHOT: Simple vector search
    - ITERATIVE: DeepResearch with query expansion
    - GRAPH_TRAVERSAL: Follow entity relationships
    - HYBRID: Combine multiple approaches
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        graph_store = None,  # Optional graph database
        reranker: Optional[Reranker] = None
    ):
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.reranker = reranker or Reranker()
        self.query_parser = QueryParser()
    
    def retrieve(
        self,
        request: QueryRequest,
        parsed_query: Optional[ParsedQuery] = None
    ) -> RetrievalResult:
        """
        Main retrieval entry point.
        Automatically selects strategy based on query.
        """
        # Parse query if not provided
        if parsed_query is None:
            parsed_query = self.query_parser.parse(request)
        
        strategy = parsed_query.recommended_strategy
        logger.info(f"Using {strategy.value} strategy for query: {request.query[:50]}...")
        
        # Execute appropriate strategy
        if strategy == RetrievalStrategy.SINGLE_SHOT:
            return self._single_shot_retrieve(request, parsed_query)
        elif strategy == RetrievalStrategy.ITERATIVE:
            return self._iterative_retrieve(request, parsed_query)
        elif strategy == RetrievalStrategy.GRAPH_TRAVERSAL:
            return self._graph_retrieve(request, parsed_query)
        elif strategy == RetrievalStrategy.HYBRID:
            return self._hybrid_retrieve(request, parsed_query)
        else:
            return self._single_shot_retrieve(request, parsed_query)
    
    def _single_shot_retrieve(
        self,
        request: QueryRequest,
        parsed_query: ParsedQuery
    ) -> RetrievalResult:
        """
        Simple single-shot retrieval.
        R = Retrieve(q, K)
        """
        import time
        start = time.time()
        
        # Build filters
        filters = self._build_filters(request.filters)
        
        # Vector search
        results = self.vector_store.search(
            query=parsed_query.enhanced_query or request.query,
            top_k=request.settings.max_chunks * 2,  # Get more for reranking
            filters=filters
        )
        
        # Rerank
        if request.settings.rerank:
            results = self.reranker.rerank(
                request.query,
                results,
                request.settings.max_chunks
            )
        else:
            results = results[:request.settings.max_chunks]
        
        # Convert to KnowledgeUnits
        knowledge_units = [
            self._chunk_to_knowledge_unit(chunk)
            for chunk, _ in results
        ]
        
        elapsed_ms = int((time.time() - start) * 1000)
        
        return RetrievalResult(
            knowledge_units=knowledge_units,
            hops=[RetrievalHop(
                hop_number=1,
                query_used=request.query,
                chunks_retrieved=knowledge_units,
                reasoning="Single-shot vector retrieval"
            )],
            strategy_used=RetrievalStrategy.SINGLE_SHOT,
            relevance_scores={ku.chunk_id: score for (_, score), ku in zip(results, knowledge_units)},
            total_tokens=sum(len(ku.text) // 4 for ku in knowledge_units),
            retrieval_time_ms=elapsed_ms
        )
    
    def _iterative_retrieve(
        self,
        request: QueryRequest,
        parsed_query: ParsedQuery,
        max_iterations: int = 3
    ) -> RetrievalResult:
        """
        Iterative DeepResearch retrieval.
        Rt = Retrieve(q ⊕ Rt-1, K)
        """
        import time
        start = time.time()
        
        all_units = []
        all_hops = []
        seen_ids = set()
        current_query = request.query
        
        for iteration in range(max_iterations):
            # Retrieve with current query
            filters = self._build_filters(request.filters)
            results = self.vector_store.search(
                query=current_query,
                top_k=request.settings.max_chunks,
                filters=filters
            )
            
            # Filter out already seen chunks
            new_results = [(c, s) for c, s in results if c.id not in seen_ids]
            
            if not new_results:
                break
            
            # Convert and add
            new_units = [self._chunk_to_knowledge_unit(c) for c, _ in new_results]
            all_units.extend(new_units)
            seen_ids.update(c.id for c, _ in new_results)
            
            # Record hop
            all_hops.append(RetrievalHop(
                hop_number=iteration + 1,
                query_used=current_query,
                chunks_retrieved=new_units,
                reasoning=f"Iteration {iteration + 1}: expanded query based on previous results"
            ))
            
            # Expand query with new entities for next iteration
            new_entities = []
            for unit in new_units:
                new_entities.extend(unit.entities)
            
            if new_entities and iteration < max_iterations - 1:
                entity_names = list(set(e.name for e in new_entities[:3]))
                current_query = f"{request.query} {' '.join(entity_names)}"
            else:
                break
        
        elapsed_ms = int((time.time() - start) * 1000)
        
        return RetrievalResult(
            knowledge_units=all_units[:request.settings.max_chunks],
            hops=all_hops,
            strategy_used=RetrievalStrategy.ITERATIVE,
            total_tokens=sum(len(ku.text) // 4 for ku in all_units),
            retrieval_time_ms=elapsed_ms
        )
    
    def _graph_retrieve(
        self,
        request: QueryRequest,
        parsed_query: ParsedQuery
    ) -> RetrievalResult:
        """Graph-based retrieval following entity relationships"""
        # If no graph store, fall back to vector search
        if self.graph_store is None:
            logger.warning("No graph store configured, falling back to single-shot")
            return self._single_shot_retrieve(request, parsed_query)
        
        # TODO: Implement graph traversal when graph store is available
        return self._single_shot_retrieve(request, parsed_query)
    
    def _hybrid_retrieve(
        self,
        request: QueryRequest,
        parsed_query: ParsedQuery
    ) -> RetrievalResult:
        """Combine vector search with other methods"""
        import time
        start = time.time()
        
        # Get vector search results
        vector_results = self.vector_store.search(
            query=request.query,
            top_k=request.settings.max_chunks,
            filters=self._build_filters(request.filters)
        )
        
        # Also search with enhanced query
        enhanced_results = self.vector_store.search(
            query=parsed_query.enhanced_query,
            top_k=request.settings.max_chunks,
            filters=self._build_filters(request.filters)
        )
        
        # Merge and deduplicate
        seen_ids = set()
        merged = []
        
        for results in [vector_results, enhanced_results]:
            for chunk, score in results:
                if chunk.id not in seen_ids:
                    merged.append((chunk, score))
                    seen_ids.add(chunk.id)
        
        # Rerank merged results
        if request.settings.rerank:
            merged = self.reranker.rerank(
                request.query,
                merged,
                request.settings.max_chunks
            )
        
        knowledge_units = [self._chunk_to_knowledge_unit(c) for c, _ in merged]
        
        elapsed_ms = int((time.time() - start) * 1000)
        
        return RetrievalResult(
            knowledge_units=knowledge_units,
            hops=[RetrievalHop(
                hop_number=1,
                query_used=request.query,
                chunks_retrieved=knowledge_units,
                reasoning="Hybrid retrieval: combined vector search with enhanced query"
            )],
            strategy_used=RetrievalStrategy.HYBRID,
            total_tokens=sum(len(ku.text) // 4 for ku in knowledge_units),
            retrieval_time_ms=elapsed_ms
        )
    
    def _build_filters(self, query_filters) -> Optional[Dict]:
        """Build vector store filters from query filters"""
        if query_filters is None:
            return None
        
        filters = {}
        if query_filters.source_tiers:
            filters["source_tier"] = max(query_filters.source_tiers)
        
        return filters if filters else None
    
    def _chunk_to_knowledge_unit(self, chunk: Chunk) -> KnowledgeUnit:
        """Convert Chunk to KnowledgeUnit"""
        return KnowledgeUnit(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            source_url=chunk.provenance.source_url,
            text=chunk.text,
            tables=chunk.tables,
            formulas=chunk.formulas,
            local_summary=chunk.local_summary or "",
            tags=chunk.tags,
            entities=chunk.entities,
            relationships=chunk.relationships,
            embedding=chunk.embedding,
            provenance=chunk.provenance,
        )
    
    def assemble_context(
        self,
        retrieval_result: RetrievalResult,
        token_budget: int = 4000
    ) -> ContextPack:
        """Assemble context pack within token budget"""
        pack = ContextPack(budget_tokens=token_budget)
        
        for unit in retrieval_result.knowledge_units:
            tokens = len(unit.text) // 4
            if not pack.add_unit(unit, tokens):
                break
        
        pack.format_for_llm()
        return pack
