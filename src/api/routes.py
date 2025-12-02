"""
FastAPI Routes for QuantMind RAG System

Endpoints:
- POST /ingest - Ingest a document
- POST /ingest/url - Ingest from URL
- POST /query - Query the knowledge base
- GET /documents - List documents
- GET /documents/{id} - Get document details
- GET /health - Health check
"""

import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import tempfile
import os

from ..pipeline import QuantMindPipeline, PipelineConfig

logger = logging.getLogger(__name__)


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class IngestURLRequest(BaseModel):
    url: str
    
class IngestTextRequest(BaseModel):
    text: str
    title: Optional[str] = ""
    source_url: Optional[str] = ""

class QueryRequest(BaseModel):
    question: str
    max_chunks: int = Field(default=10, ge=1, le=50)
    max_tokens: int = Field(default=4000, ge=1000, le=16000)
    enable_verification: bool = True

class QueryResponse(BaseModel):
    answer: str
    confidence: float
    verified: bool
    citations: List[dict]
    sources_count: int
    follow_up_questions: List[str]
    processing_time_ms: int

class DocumentInfo(BaseModel):
    id: str
    title: str
    source_url: str
    chunk_count: int
    type: str

class HealthResponse(BaseModel):
    status: str
    documents_count: int
    chunks_count: int


# =============================================================================
# API APPLICATION
# =============================================================================

def create_app(config: Optional[PipelineConfig] = None) -> FastAPI:
    """Create and configure the FastAPI application"""
    
    app = FastAPI(
        title="QuantMind RAG API",
        description="Financial RAG System based on QuantMind architecture",
        version="1.0.0"
    )
    
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Initialize pipeline
    pipeline_config = config or PipelineConfig(
        vector_store_type="memory",
        use_mock_llm=True  # Set to False in production
    )
    pipeline = QuantMindPipeline(pipeline_config)
    
    # Store pipeline in app state
    app.state.pipeline = pipeline
    
    # =========================================================================
    # ROUTES
    # =========================================================================
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint"""
        stats = pipeline.get_stats()
        return HealthResponse(
            status="healthy",
            documents_count=stats["documents_count"],
            chunks_count=stats["chunks_count"]
        )
    
    @app.post("/ingest/file")
    async def ingest_file(file: UploadFile = File(...)):
        """Ingest a file (PDF, CSV, etc.)"""
        try:
            # Save uploaded file temporarily
            suffix = os.path.splitext(file.filename)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                content = await file.read()
                tmp.write(content)
                tmp_path = tmp.name
            
            # Ingest
            document = pipeline.ingest_file(tmp_path, source_url=file.filename)
            
            # Cleanup
            os.unlink(tmp_path)
            
            if document.processing_status == "failed":
                raise HTTPException(status_code=400, detail="Failed to process file")
            
            return {
                "status": "success",
                "document_id": document.id,
                "chunks_created": len(document.chunks),
                "title": document.title
            }
        except Exception as e:
            logger.error(f"Ingest file error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/ingest/url")
    async def ingest_url(request: IngestURLRequest):
        """Ingest content from a URL"""
        try:
            document = pipeline.ingest_url(request.url)
            
            if document.processing_status == "failed":
                raise HTTPException(status_code=400, detail="Failed to fetch URL")
            
            return {
                "status": "success",
                "document_id": document.id,
                "chunks_created": len(document.chunks),
                "title": document.title
            }
        except Exception as e:
            logger.error(f"Ingest URL error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/ingest/text")
    async def ingest_text(request: IngestTextRequest):
        """Ingest raw text content"""
        try:
            document = pipeline.ingest_text(
                request.text,
                title=request.title,
                source_url=request.source_url
            )
            
            return {
                "status": "success",
                "document_id": document.id,
                "chunks_created": len(document.chunks)
            }
        except Exception as e:
            logger.error(f"Ingest text error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest):
        """Query the knowledge base"""
        try:
            from ..models.query import QuerySettings
            
            settings = QuerySettings(
                max_chunks=request.max_chunks,
                max_tokens=request.max_tokens,
            )
            
            response = pipeline.query(request.question, settings)
            
            return QueryResponse(
                answer=response.answer,
                confidence=response.confidence_score,
                verified=response.verification.is_verified if response.verification else False,
                citations=[
                    {
                        "claim": c.claim_text,
                        "source": c.source_title,
                        "url": c.source_url,
                        "page": c.page_number
                    }
                    for c in response.citations
                ],
                sources_count=len(response.sources_used),
                follow_up_questions=response.follow_up_questions,
                processing_time_ms=response.processing_time_ms
            )
        except Exception as e:
            logger.error(f"Query error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/documents", response_model=List[DocumentInfo])
    async def list_documents():
        """List all ingested documents"""
        docs = pipeline.list_documents()
        return [DocumentInfo(**doc) for doc in docs]
    
    @app.get("/documents/{doc_id}")
    async def get_document(doc_id: str):
        """Get document details"""
        document = pipeline.get_document(doc_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return {
            "id": document.id,
            "title": document.title,
            "source_url": document.source_url,
            "type": document.document_type.value,
            "chunk_count": len(document.chunks),
            "entity_count": len(document.entities),
            "global_summary": document.global_summary,
            "tags": {
                "primary_topic": document.tags.primary_topic,
                "secondary_topics": document.tags.secondary_topics,
                "companies": document.tags.companies,
                "time_period": document.tags.time_period,
            }
        }
    
    @app.delete("/documents/{doc_id}")
    async def delete_document(doc_id: str):
        """Delete a document"""
        document = pipeline.get_document(doc_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Delete chunks from vector store
        chunk_ids = [c.id for c in document.chunks]
        pipeline.vector_store.delete(chunk_ids)
        
        # Remove from documents dict
        del pipeline.documents[doc_id]
        
        return {"status": "deleted", "document_id": doc_id}
    
    @app.get("/search")
    async def search(q: str, top_k: int = 10):
        """Simple search without generation"""
        results = pipeline.search(q, top_k)
        return {
            "query": q,
            "results": [
                {
                    "chunk_id": r.chunk_id,
                    "text": r.text[:500] + "..." if len(r.text) > 500 else r.text,
                    "source_url": r.provenance.source_url,
                    "score": 0.0  # Would need to return scores from retriever
                }
                for r in results
            ]
        }
    
    return app


# Create default app instance
app = create_app()
