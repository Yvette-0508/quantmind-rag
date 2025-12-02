"""
Vector Store for QuantMind RAG System

Supports multiple backends:
- ChromaDB (default, local)
- Qdrant (production)
- In-memory (testing)
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any, Tuple
import hashlib

from ..models.document import Chunk, KnowledgeUnit

logger = logging.getLogger(__name__)


# =============================================================================
# EMBEDDING MODELS
# =============================================================================

class EmbeddingModel(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        pass


class SentenceTransformerEmbedding(EmbeddingModel):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dim = 384
    
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._dim = self._model.get_sentence_embedding_dimension()
        return self._model
    
    @property
    def dimension(self) -> int:
        return self._dim
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()
    
    def embed_query(self, query: str) -> List[float]:
        return self.embed([query])[0]


class MockEmbedding(EmbeddingModel):
    def __init__(self, dim: int = 384):
        self._dim = dim
    
    @property
    def dimension(self) -> int:
        return self._dim
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        import random
        return [[random.random() for _ in range(self._dim)] for _ in texts]
    
    def embed_query(self, query: str) -> List[float]:
        return self.embed([query])[0]


# =============================================================================
# VECTOR STORE INTERFACE
# =============================================================================

class VectorStore(ABC):
    @abstractmethod
    def add(self, chunks: List[Chunk]) -> List[str]:
        pass
    
    @abstractmethod
    def search(self, query: str, top_k: int = 10, filters: Dict = None) -> List[Tuple[Chunk, float]]:
        pass
    
    @abstractmethod
    def delete(self, chunk_ids: List[str]) -> bool:
        pass
    
    @abstractmethod
    def get(self, chunk_id: str) -> Optional[Chunk]:
        pass


# =============================================================================
# CHROMA VECTOR STORE
# =============================================================================

class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store"""
    
    def __init__(
        self,
        collection_name: str = "quantmind",
        embedding_model: Optional[EmbeddingModel] = None,
        persist_directory: Optional[str] = None
    ):
        self.collection_name = collection_name
        self.embedding_model = embedding_model or SentenceTransformerEmbedding()
        self.persist_directory = persist_directory
        self._client = None
        self._collection = None
    
    @property
    def client(self):
        if self._client is None:
            import chromadb
            if self.persist_directory:
                self._client = chromadb.PersistentClient(path=self.persist_directory)
            else:
                self._client = chromadb.Client()
        return self._client
    
    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        return self._collection
    
    def add(self, chunks: List[Chunk]) -> List[str]:
        if not chunks:
            return []
        
        texts = [c.get_full_content() for c in chunks]
        embeddings = self.embedding_model.embed(texts)
        
        ids = [c.id for c in chunks]
        metadatas = [self._chunk_to_metadata(c) for c in chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        # Store embeddings in chunks
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        
        logger.info(f"Added {len(chunks)} chunks to ChromaDB")
        return ids
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Dict = None
    ) -> List[Tuple[Chunk, float]]:
        query_embedding = self.embedding_model.embed_query(query)
        
        where_filter = self._build_filter(filters) if filters else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        chunks_with_scores = []
        if results['ids'] and results['ids'][0]:
            for i, chunk_id in enumerate(results['ids'][0]):
                chunk = self._metadata_to_chunk(
                    chunk_id,
                    results['documents'][0][i],
                    results['metadatas'][0][i]
                )
                # Convert distance to similarity score
                score = 1 - results['distances'][0][i]
                chunks_with_scores.append((chunk, score))
        
        return chunks_with_scores
    
    def delete(self, chunk_ids: List[str]) -> bool:
        try:
            self.collection.delete(ids=chunk_ids)
            return True
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return False
    
    def get(self, chunk_id: str) -> Optional[Chunk]:
        try:
            result = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
            if result['ids']:
                return self._metadata_to_chunk(
                    chunk_id,
                    result['documents'][0],
                    result['metadatas'][0]
                )
        except Exception:
            pass
        return None
    
    def _chunk_to_metadata(self, chunk: Chunk) -> Dict:
        return {
            "document_id": chunk.document_id,
            "source_url": chunk.provenance.source_url or "",
            "source_tier": chunk.provenance.source_tier.value if chunk.provenance.source_tier else 3,
            "page_number": chunk.provenance.page_number or 0,
            "section": chunk.provenance.section or "",
            "primary_topic": chunk.tags.primary_topic or "",
            "token_count": chunk.token_count,
        }
    
    def _metadata_to_chunk(self, chunk_id: str, text: str, metadata: Dict) -> Chunk:
        from ..models.document import Provenance, DomainTags, SourceTier
        
        return Chunk(
            id=chunk_id,
            document_id=metadata.get("document_id", ""),
            text=text,
            provenance=Provenance(
                source_url=metadata.get("source_url", ""),
                source_tier=SourceTier(metadata.get("source_tier", 3)),
                page_number=metadata.get("page_number"),
                section=metadata.get("section"),
            ),
            tags=DomainTags(primary_topic=metadata.get("primary_topic", "")),
            token_count=metadata.get("token_count", 0),
        )
    
    def _build_filter(self, filters: Dict) -> Dict:
        conditions = []
        
        if "source_tier" in filters:
            conditions.append({"source_tier": {"$lte": filters["source_tier"]}})
        
        if "document_id" in filters:
            conditions.append({"document_id": filters["document_id"]})
        
        if "primary_topic" in filters:
            conditions.append({"primary_topic": filters["primary_topic"]})
        
        if len(conditions) == 1:
            return conditions[0]
        elif len(conditions) > 1:
            return {"$and": conditions}
        return None


# =============================================================================
# IN-MEMORY VECTOR STORE (for testing)
# =============================================================================

class InMemoryVectorStore(VectorStore):
    """Simple in-memory vector store for testing"""
    
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None):
        self.embedding_model = embedding_model or MockEmbedding()
        self.chunks: Dict[str, Chunk] = {}
        self.embeddings: Dict[str, List[float]] = {}
    
    def add(self, chunks: List[Chunk]) -> List[str]:
        texts = [c.get_full_content() for c in chunks]
        embeddings = self.embedding_model.embed(texts)
        
        for chunk, emb in zip(chunks, embeddings):
            self.chunks[chunk.id] = chunk
            self.embeddings[chunk.id] = emb
            chunk.embedding = emb
        
        return [c.id for c in chunks]
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Dict = None
    ) -> List[Tuple[Chunk, float]]:
        if not self.chunks:
            return []
        
        query_emb = self.embedding_model.embed_query(query)
        
        scores = []
        for chunk_id, emb in self.embeddings.items():
            score = self._cosine_similarity(query_emb, emb)
            chunk = self.chunks[chunk_id]
            
            # Apply filters
            if filters:
                if "source_tier" in filters:
                    if chunk.provenance.source_tier.value > filters["source_tier"]:
                        continue
                if "document_id" in filters:
                    if chunk.document_id != filters["document_id"]:
                        continue
            
            scores.append((chunk, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def delete(self, chunk_ids: List[str]) -> bool:
        for cid in chunk_ids:
            self.chunks.pop(cid, None)
            self.embeddings.pop(cid, None)
        return True
    
    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self.chunks.get(chunk_id)
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
