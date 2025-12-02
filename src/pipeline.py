"""
QuantMind RAG Pipeline - Main Orchestrator

Implements the complete two-stage QuantMind architecture:

Stage 1: Knowledge Extraction
  - Multi-modal parsing
  - Adaptive summarization
  - Domain-specialized tagging

Stage 2: Intelligent Retrieval
  - Adaptive retrieval strategies
  - Multi-hop reasoning
  - Knowledge-aware generation
  - Verification
"""

import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from .models.document import Document, Chunk, KnowledgeUnit
from .models.query import QueryRequest, QueryResponse, QuerySettings, RetrievalResult

from .extraction.parser import MultiModalParser
from .extraction.summarizer import AdaptiveSummarizer
from .extraction.tagger import DomainTagger

from .storage.vector_store import VectorStore, ChromaVectorStore, InMemoryVectorStore

from .retrieval.retriever import AdaptiveRetriever, QueryParser
from .retrieval.generator import KnowledgeAwareGenerator

from .verification.verifier import ResponseVerifier

logger = logging.getLogger(__name__)


# =============================================================================
# PIPELINE CONFIGURATION
# =============================================================================

class PipelineConfig:
    """Configuration for the QuantMind pipeline"""
    
    def __init__(
        self,
        # Storage
        vector_store_type: str = "memory",  # "memory", "chroma", "qdrant"
        persist_directory: Optional[str] = None,
        
        # Models
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gpt-4o-mini",
        use_mock_llm: bool = False,
        
        # Retrieval
        max_chunks: int = 10,
        max_tokens: int = 4000,
        enable_reranking: bool = True,
        
        # Verification
        enable_verification: bool = True,
        min_source_tier: int = 3,
        
        # Summarization
        enable_summarization: bool = True,
    ):
        self.vector_store_type = vector_store_type
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.use_mock_llm = use_mock_llm
        self.max_chunks = max_chunks
        self.max_tokens = max_tokens
        self.enable_reranking = enable_reranking
        self.enable_verification = enable_verification
        self.min_source_tier = min_source_tier
        self.enable_summarization = enable_summarization


# =============================================================================
# MAIN PIPELINE
# =============================================================================

class QuantMindPipeline:
    """
    Main QuantMind RAG Pipeline.
    
    Usage:
        pipeline = QuantMindPipeline()
        
        # Ingest documents
        doc = pipeline.ingest_file("report.pdf")
        
        # Query
        response = pipeline.query("What was the revenue in 2024?")
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        
        # Initialize components
        self._init_storage()
        self._init_extraction()
        self._init_retrieval()
        self._init_verification()
        
        # Track ingested documents
        self.documents: Dict[str, Document] = {}
        
        logger.info("QuantMind Pipeline initialized")
    
    def _init_storage(self):
        """Initialize storage backends"""
        if self.config.vector_store_type == "chroma":
            from .storage.vector_store import SentenceTransformerEmbedding
            embedding = SentenceTransformerEmbedding(self.config.embedding_model)
            self.vector_store = ChromaVectorStore(
                embedding_model=embedding,
                persist_directory=self.config.persist_directory
            )
        else:
            from .storage.vector_store import MockEmbedding
            self.vector_store = InMemoryVectorStore(
                embedding_model=MockEmbedding()
            )
        
        logger.info(f"Storage initialized: {self.config.vector_store_type}")
    
    def _init_extraction(self):
        """Initialize extraction components"""
        self.parser = MultiModalParser()
        self.summarizer = AdaptiveSummarizer(use_mock=self.config.use_mock_llm)
        self.tagger = DomainTagger()
        
        logger.info("Extraction components initialized")
    
    def _init_retrieval(self):
        """Initialize retrieval components"""
        self.retriever = AdaptiveRetriever(
            vector_store=self.vector_store,
            graph_store=None  # TODO: Add graph store
        )
        self.generator = KnowledgeAwareGenerator(use_mock=self.config.use_mock_llm)
        
        logger.info("Retrieval components initialized")
    
    def _init_verification(self):
        """Initialize verification components"""
        from .models.document import SourceTier
        self.verifier = ResponseVerifier(
            min_source_tier=SourceTier(self.config.min_source_tier)
        )
        
        logger.info("Verification components initialized")
    
    # =========================================================================
    # STAGE 1: KNOWLEDGE EXTRACTION
    # =========================================================================
    
    def ingest_file(self, file_path: str, source_url: str = "") -> Document:
        """
        Ingest a single file through the extraction pipeline.
        
        Pipeline:
        1. Parse (multi-modal)
        2. Summarize (adaptive)
        3. Tag (domain-specialized)
        4. Store (vector + metadata)
        """
        logger.info(f"Ingesting file: {file_path}")
        
        # Step 1: Parse
        document = self.parser.parse(file_path, source_url)
        
        if document.processing_status == "failed":
            logger.error(f"Failed to parse: {file_path}")
            return document
        
        # Step 2: Tag (before summarization to extract entities)
        document = self.tagger.tag_document(document)
        
        # Step 3: Summarize (optional)
        if self.config.enable_summarization:
            document = self.summarizer.process_document(document)
        
        # Step 4: Store chunks in vector store
        if document.chunks:
            self.vector_store.add(document.chunks)
        
        # Track document
        self.documents[document.id] = document
        
        logger.info(f"Ingested document {document.id} with {len(document.chunks)} chunks")
        return document
    
    def ingest_url(self, url: str) -> Document:
        """Ingest content from a URL"""
        logger.info(f"Ingesting URL: {url}")
        
        document = self.parser.parse_url(url)
        
        if document.processing_status != "completed":
            logger.error(f"Failed to fetch URL: {url}")
            return document
        
        # Continue with tagging, summarization, storage
        document = self.tagger.tag_document(document)
        
        if self.config.enable_summarization:
            document = self.summarizer.process_document(document)
        
        if document.chunks:
            self.vector_store.add(document.chunks)
        
        self.documents[document.id] = document
        
        logger.info(f"Ingested URL document {document.id} with {len(document.chunks)} chunks")
        return document
    
    def ingest_text(self, text: str, title: str = "", source_url: str = "") -> Document:
        """Ingest raw text content"""
        from .models.document import DocumentType, Provenance
        
        document = Document(
            title=title,
            source_url=source_url,
            document_type=DocumentType.UNKNOWN,
            raw_content=text,
        )
        
        # Create single chunk
        chunk = Chunk(
            document_id=document.id,
            text=text,
            provenance=Provenance(source_url=source_url)
        )
        chunk.token_count = len(text) // 4
        
        document.chunks = [chunk]
        
        # Tag and summarize
        document = self.tagger.tag_document(document)
        
        if self.config.enable_summarization:
            document = self.summarizer.process_document(document)
        
        if document.chunks:
            self.vector_store.add(document.chunks)
        
        self.documents[document.id] = document
        
        return document
    
    # =========================================================================
    # STAGE 2: INTELLIGENT RETRIEVAL
    # =========================================================================
    
    def query(
        self,
        question: str,
        settings: Optional[QuerySettings] = None
    ) -> QueryResponse:
        """
        Query the knowledge base.
        
        Pipeline:
        1. Parse query
        2. Retrieve (adaptive strategy)
        3. Assemble context
        4. Generate answer
        5. Verify (optional)
        """
        logger.info(f"Processing query: {question[:50]}...")
        
        # Create request
        request = QueryRequest(
            query=question,
            settings=settings or QuerySettings(
                max_chunks=self.config.max_chunks,
                max_tokens=self.config.max_tokens,
                rerank=self.config.enable_reranking
            )
        )
        
        # Step 1: Parse query
        parsed_query = self.retriever.query_parser.parse(request)
        logger.debug(f"Query type: {parsed_query.query_type.value}")
        
        # Step 2: Retrieve
        retrieval_result = self.retriever.retrieve(request, parsed_query)
        logger.debug(f"Retrieved {len(retrieval_result.knowledge_units)} chunks")
        
        if not retrieval_result.knowledge_units:
            return QueryResponse(
                query_id=request.id,
                answer="I couldn't find any relevant information in the knowledge base.",
                confidence_score=0.0,
                parsed_query=parsed_query
            )
        
        # Step 3: Assemble context
        context_pack = self.retriever.assemble_context(
            retrieval_result,
            token_budget=request.settings.max_tokens
        )
        
        # Step 4: Generate
        response = self.generator.generate(request, context_pack, parsed_query)
        response.retrieval_result = retrieval_result
        
        # Step 5: Verify (optional)
        if self.config.enable_verification:
            verification = self.verifier.verify(
                response,
                retrieval_result.knowledge_units
            )
            response.verification = verification
            response.confidence_score = verification.overall_confidence
        
        logger.info(f"Query completed. Confidence: {response.confidence_score:.2f}")
        return response
    
    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> List[KnowledgeUnit]:
        """Simple search without generation"""
        request = QueryRequest(
            query=query,
            settings=QuerySettings(max_chunks=top_k, rerank=True)
        )
        
        result = self.retriever.retrieve(request)
        return result.knowledge_units
    
    # =========================================================================
    # UTILITIES
    # =========================================================================
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """Get a document by ID"""
        return self.documents.get(doc_id)
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all ingested documents"""
        return [
            {
                "id": doc.id,
                "title": doc.title,
                "source_url": doc.source_url,
                "chunk_count": len(doc.chunks),
                "type": doc.document_type.value,
            }
            for doc in self.documents.values()
        ]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        total_chunks = sum(len(doc.chunks) for doc in self.documents.values())
        total_entities = sum(len(doc.entities) for doc in self.documents.values())
        
        return {
            "documents_count": len(self.documents),
            "chunks_count": total_chunks,
            "entities_count": total_entities,
            "vector_store_type": self.config.vector_store_type,
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_pipeline(
    use_mock: bool = False,
    persist_path: Optional[str] = None
) -> QuantMindPipeline:
    """Create a pipeline with common defaults"""
    config = PipelineConfig(
        vector_store_type="chroma" if persist_path else "memory",
        persist_directory=persist_path,
        use_mock_llm=use_mock,
    )
    return QuantMindPipeline(config)


def quick_query(
    question: str,
    documents: List[str],
    use_mock: bool = True
) -> str:
    """Quick one-off query over documents"""
    pipeline = create_pipeline(use_mock=use_mock)
    
    for doc in documents:
        if doc.startswith(('http://', 'https://')):
            pipeline.ingest_url(doc)
        elif Path(doc).exists():
            pipeline.ingest_file(doc)
        else:
            pipeline.ingest_text(doc)
    
    response = pipeline.query(question)
    return response.answer
