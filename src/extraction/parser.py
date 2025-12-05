"""
Multi-Modal Parser for QuantMind RAG System using LlamaParse.

Based on QuantMind's Knowledge Extraction Stage:
P(D) = {T, F, M, S} - Text, Visual/Tables, Math, Structure

Supports: PDF, DOCX, PPTX, XLSX, CSV, HTML, Images, and more.
Reference: https://developers.llamaindex.ai/python/cloud/llamaparse/
"""

import re
import os
import hashlib
import logging
import json
from typing import List, Optional, Any, Dict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from ..models.document import (
    Document, Chunk, Table, Formula,
    DocumentType, Provenance
)

logger = logging.getLogger(__name__)

# =============================================================================
# SUPABASE STORAGE
# =============================================================================

class SupabaseStore:
    """
    Stores extraction results to Supabase Database.
    
    Table schema (run this SQL in Supabase Dashboard):
    
    CREATE TABLE extraction_results (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        document_id TEXT,
        title TEXT,
        source_url TEXT,
        document_type TEXT,
        status TEXT,
        raw_content TEXT,
        content_length INT,
        chunks_count INT,
        chunks JSONB,
        tables_count INT,
        formulas_count INT,
        extracted_at TIMESTAMPTZ DEFAULT NOW(),
        metadata JSONB
    );
    
    -- Enable Row Level Security (optional)
    ALTER TABLE extraction_results ENABLE ROW LEVEL SECURITY;
    """
    
    def __init__(
        self,
        url: Optional[str] = None,
        key: Optional[str] = None,
        table: str = "extraction_results"
    ):
        self.url = url or os.getenv("SUPABASE_URL")
        self.key = key or os.getenv("SUPABASE_KEY")
        self.table = table
        self._client = None
    
    @property
    def client(self):
        if self._client is None:
            from supabase import create_client
            if not self.url or not self.key:
                raise ValueError("Set SUPABASE_URL and SUPABASE_KEY env vars")
            self._client = create_client(self.url, self.key)
        return self._client
    
    def save(self, document: Document) -> Dict:
        """Save extraction result to Supabase."""
        chunks_data = [
            {
                "id": c.id,
                "text": c.text[:5000],  # Limit text size
                "token_count": c.token_count,
                "section": c.section_hierarchy[0] if c.section_hierarchy else None,
                "tables_count": len(c.tables),
                "formulas_count": len(c.formulas),
            }
            for c in document.chunks
        ]
        
        total_tables = sum(len(c.tables) for c in document.chunks)
        total_formulas = sum(len(c.formulas) for c in document.chunks)
        
        data = {
            "document_id": document.id,
            "title": document.title,
            "source_url": document.source_url,
            "document_type": document.document_type.value if document.document_type else "unknown",
            "status": document.processing_status,
            "raw_content": document.raw_content[:50000] if document.raw_content else "",  # Limit size
            "content_length": len(document.raw_content) if document.raw_content else 0,
            "chunks_count": len(document.chunks),
            "chunks": chunks_data,
            "tables_count": total_tables,
            "formulas_count": total_formulas,
            "metadata": {
                "provenance": {
                    "source_url": document.provenance.source_url if document.provenance else None,
                    "content_hash": document.provenance.content_hash if document.provenance else None,
                } if document.provenance else None
            }
        }
        
        result = self.client.table(self.table).insert(data).execute()
        
        if result.data:
            print(f"☁️  Saved to Supabase: {result.data[0].get('id')}")
            return result.data[0]
        return {}
    
    def list_all(self, limit: int = 50) -> List[Dict]:
        """List recent extraction results."""
        result = self.client.table(self.table)\
            .select("id, title, source_url, document_type, status, chunks_count, content_length, extracted_at")\
            .order("extracted_at", desc=True)\
            .limit(limit)\
            .execute()
        return result.data or []
    
    def get(self, result_id: str) -> Optional[Dict]:
        """Get a specific result by ID."""
        result = self.client.table(self.table)\
            .select("*")\
            .eq("id", result_id)\
            .single()\
            .execute()
        return result.data
    
    def search(self, query: str, limit: int = 10) -> List[Dict]:
        """Search results by title or content."""
        result = self.client.table(self.table)\
            .select("id, title, source_url, document_type, chunks_count")\
            .ilike("title", f"%{query}%")\
            .limit(limit)\
            .execute()
        return result.data or []
    
    def delete(self, result_id: str) -> bool:
        """Delete a result."""
        self.client.table(self.table).delete().eq("id", result_id).execute()
        return True

SUPPORTED_EXTENSIONS = {
    '.pdf', '.docx', '.doc', '.pptx', '.ppt', '.xlsx', '.xls', '.csv',
    '.html', '.htm', '.xml', '.epub', '.jpg', '.jpeg', '.png',
    '.gif', '.bmp', '.tiff', '.webp', '.txt', '.rtf', '.md'
}


class MultiModalParser:
    """
    LlamaParse-based multi-modal document parser with Supabase storage.
    
    Usage:
        parser = MultiModalParser()
        doc = parser.parse("report.pdf")                    # Parse only
        doc = parser.parse("report.pdf", save=True)         # Parse and save to Supabase
        doc = parser.parse_url("https://...", save=True)    # Parse URL and save
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        result_type: str = "markdown",
        use_multimodal: bool = True,
        multimodal_model: str = "anthropic-sonnet-3.5",
        chunk_size: int = 500,
        language: str = "en",
        supabase_url: Optional[str] = None,
        supabase_key: Optional[str] = None,
    ):
        """
        Args:
            api_key: LlamaCloud API key (or set LLAMA_CLOUD_API_KEY env var)
            result_type: Output format - "markdown", "text", or "json"
            use_multimodal: Enable vision models for complex documents
            multimodal_model: Vision model name (e.g., "anthropic-sonnet-3.5", "openai-gpt4o")
            chunk_size: Target chunk size in tokens
            language: Document language code
            supabase_url: Supabase project URL (or set SUPABASE_URL env var)
            supabase_key: Supabase API key (or set SUPABASE_KEY env var)
        """
        self.api_key = api_key or os.getenv("LLAMA_CLOUD_API_KEY")
        self.result_type = result_type
        self.use_multimodal = use_multimodal
        self.multimodal_model = multimodal_model
        self.chunk_size = chunk_size
        self.language = language
        self._parser = None
        
        # Initialize Supabase store
        self._store = None
        self._supabase_url = supabase_url
        self._supabase_key = supabase_key
    
    @property
    def store(self) -> SupabaseStore:
        """Lazy initialization of Supabase store."""
        if self._store is None:
            self._store = SupabaseStore(
                url=self._supabase_url,
                key=self._supabase_key
            )
        return self._store
    
    def _get_parser(self):
        """Lazy initialization of LlamaParse"""
        if self._parser is None:
            try:
                from llama_parse import LlamaParse
            except ImportError:
                raise ImportError("Install llama-parse: pip install llama-parse")
            
            if not self.api_key:
                raise ValueError("Set LLAMA_CLOUD_API_KEY env var or pass api_key")
            
            kwargs = {
                "api_key": self.api_key,
                "result_type": self.result_type,
                "language": self.language,
            }
            if self.use_multimodal:
                kwargs["use_vendor_multimodal_model"] = True
                kwargs["vendor_multimodal_model_name"] = self.multimodal_model
            
            self._parser = LlamaParse(**kwargs)
        return self._parser
    
    def parse(self, source: str, source_url: str = "", save: bool = False) -> Document:
        """
        Parse a file path into Document.
        
        Args:
            source: File path to parse
            source_url: Optional URL for provenance
            save: If True, saves result to Supabase
            
        Returns:
            Parsed Document object
        """
        try:
            parser = self._get_parser()
            documents = parser.load_data(source)
            
            if not documents:
                return Document(source_url=source_url or source, processing_status="empty")
            
            text = "\n\n".join(doc.text for doc in documents)
            doc = Document(
                source_url=source_url or source,
                document_type=self._detect_type(source),
                raw_content=text,
                title=Path(source).stem,
            )
            
            doc.chunks = self._create_chunks(text, source_url or source)
            
            # Extract tables and formulas from markdown
            tables = self._extract_tables(text)
            formulas = self._extract_formulas(text)
            if doc.chunks:
                doc.chunks[0].tables.extend(tables)
                doc.chunks[0].formulas.extend(formulas)
            
            doc.provenance = Provenance(
                source_url=source_url or source,
                crawl_date=datetime.now(),
                content_hash=hashlib.sha256(text.encode()).hexdigest()[:16]
            )
            doc.processing_status = "completed"
            
            # Save to Supabase if requested
            if save:
                try:
                    self.store.save(doc)
                except Exception as e:
                    logger.warning(f"Failed to save to Supabase: {e}")
            
            return doc
            
        except Exception as e:
            logger.error(f"Parse failed: {e}")
            return Document(source_url=source_url or source, processing_status="failed", raw_content=str(e))
    
    def parse_url(self, url: str, save: bool = False) -> Document:
        """Fetch and parse a URL."""
        try:
            import requests
            import tempfile
            
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Determine file extension
            ext = '.html'
            for e in ['.pdf', '.docx', '.pptx', '.xlsx']:
                if url.lower().endswith(e) or e[1:] in response.headers.get('content-type', ''):
                    ext = e
                    break
            
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
                f.write(response.content if ext != '.html' else response.text.encode())
                return self.parse(f.name, url, save=save)
                
        except Exception as e:
            logger.error(f"URL fetch failed: {e}")
            return Document(source_url=url, processing_status="failed")
    
    def _detect_type(self, source: str) -> DocumentType:
        """Detect document type from filename."""
        s = source.lower()
        if '10-k' in s or '10k' in s: return DocumentType.SEC_10K
        if '10-q' in s or '10q' in s: return DocumentType.SEC_10Q
        if '8-k' in s or '8k' in s: return DocumentType.SEC_8K
        if 'earnings' in s: return DocumentType.EARNINGS_CALL
        
        ext = Path(source.split('?')[0]).suffix.lower()
        if ext in {'.xlsx', '.xls', '.csv'}: return DocumentType.CSV
        if ext in {'.html', '.htm'}: return DocumentType.WEB_PAGE
        return DocumentType.PDF
    
    def _create_chunks(self, text: str, source_url: str) -> List[Chunk]:
        """Create chunks from parsed content."""
        chunks = []
        sections = re.split(r'\n(?=#{1,6}\s)', text)
        
        for section in sections:
            section = section.strip()
            if not section:
                continue
            
            header = None
            match = re.match(r'^#{1,6}\s+(.+?)$', section, re.MULTILINE)
            if match:
                header = match.group(1).strip()
            
            # Split large sections
            if len(section) > self.chunk_size * 4:
                current = ""
                for para in section.split('\n\n'):
                    if len(current) + len(para) > self.chunk_size * 4:
                        if current:
                            chunks.append(self._make_chunk(current, header, source_url))
                        current = para
                    else:
                        current = f"{current}\n\n{para}" if current else para
                if current:
                    chunks.append(self._make_chunk(current, header, source_url))
            else:
                chunks.append(self._make_chunk(section, header, source_url))
        
        return chunks
    
    def _make_chunk(self, text: str, header: Optional[str], source_url: str) -> Chunk:
        """Create a single chunk."""
        chunk = Chunk(
            text=text.strip(),
            section_hierarchy=[header] if header else [],
            provenance=Provenance(source_url=source_url, section=header, crawl_date=datetime.now())
        )
        chunk.token_count = len(text) // 4
        return chunk
    
    def _extract_tables(self, text: str) -> List[Table]:
        """Extract markdown tables."""
        tables = []
        pattern = r'(\|.+\|[\r\n]+\|[-:| ]+\|[\r\n]+(?:\|.+\|[\r\n]*)+)'
        
        for i, match in enumerate(re.finditer(pattern, text)):
            raw = match.group(1)
            rows = [r.strip() for r in raw.strip().split('\n') if r.strip()]
            if len(rows) < 2:
                continue
            
            headers = [c.strip() for c in rows[0].split('|') if c.strip()]
            data = [[c.strip() for c in r.split('|') if c.strip()] for r in rows[2:]]
            
            tables.append(Table(headers=headers, rows=data, caption=f"Table {i+1}"))
        
        return tables
    
    def _extract_formulas(self, text: str) -> List[Formula]:
        """Extract LaTeX formulas."""
        formulas = []
        
        # Block formulas: $$...$$
        for m in re.finditer(r'\$\$([^$]+)\$\$', text):
            formulas.append(Formula(latex=m.group(1).strip(), description="block"))
        
        # Inline formulas: $...$ (skip prices like $100)
        for m in re.finditer(r'(?<!\$)\$([^$\n]+)\$(?!\$)', text):
            latex = m.group(1).strip()
            if not re.match(r'^[\d,]+\.?\d*$', latex):
                formulas.append(Formula(latex=latex, description="inline"))
        
        return formulas
