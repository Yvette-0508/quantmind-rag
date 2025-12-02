"""
Multi-Modal Parser for QuantMind RAG System

Based on QuantMind's Knowledge Extraction Stage:
P(D) = {T, F, M, S}
- T: Textual passages
- F: Visual and tabular elements
- M: Mathematical/formula content
- S: Semantic organization (structure)

Supports: PDF, CSV, Web Pages, Images
"""

import re
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from pathlib import Path
import logging

from ..models.document import (
    Document, Chunk, Table, Formula, Hyperlink,
    DocumentType, SourceTier, Provenance, ContentFreshness
)

logger = logging.getLogger(__name__)


# =============================================================================
# BASE PARSER
# =============================================================================

class BaseParser(ABC):
    """Abstract base class for document parsers"""
    
    @abstractmethod
    def parse(self, source: Any) -> Document:
        """Parse source into Document"""
        pass
    
    @abstractmethod
    def can_parse(self, source: Any) -> bool:
        """Check if this parser can handle the source"""
        pass


# =============================================================================
# PDF PARSER
# =============================================================================

class PDFParser(BaseParser):
    """
    PDF Parser using PyMuPDF (fitz).
    Extracts text, tables, and structure.
    """
    
    def __init__(self):
        self.chunk_size = 500  # tokens approximately
        self.chunk_overlap = 50
    
    def can_parse(self, source: Any) -> bool:
        if isinstance(source, str):
            return source.lower().endswith('.pdf')
        return False
    
    def parse(self, source: str, source_url: str = "") -> Document:
        """Parse PDF file into Document"""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.warning("PyMuPDF not installed, using fallback text extraction")
            return self._fallback_parse(source, source_url)
        
        doc = Document(
            source_url=source_url or source,
            document_type=self._detect_document_type(source),
        )
        
        pdf = fitz.open(source)
        doc.title = pdf.metadata.get('title', Path(source).stem)
        
        all_text = []
        all_tables = []
        
        for page_num, page in enumerate(pdf, 1):
            # Extract text
            text = page.get_text("text")
            all_text.append(text)
            
            # Extract tables (simplified - use camelot for production)
            tables = self._extract_tables_from_page(page, page_num)
            all_tables.extend(tables)
        
        pdf.close()
        
        # Store raw content
        doc.raw_content = "\n\n".join(all_text)
        
        # Create chunks
        doc.chunks = self._create_chunks(
            all_text, all_tables, source_url
        )
        
        # Set provenance
        doc.provenance = Provenance(
            source_url=source_url,
            crawl_date=datetime.now(),
            content_hash=hashlib.sha256(doc.raw_content.encode()).hexdigest()[:16]
        )
        
        doc.processing_status = "completed"
        return doc
    
    def _detect_document_type(self, source: str) -> DocumentType:
        """Detect document type from filename"""
        source_lower = source.lower()
        if '10-k' in source_lower or '10k' in source_lower:
            return DocumentType.SEC_10K
        elif '10-q' in source_lower or '10q' in source_lower:
            return DocumentType.SEC_10Q
        elif '8-k' in source_lower or '8k' in source_lower:
            return DocumentType.SEC_8K
        elif 'earnings' in source_lower:
            return DocumentType.EARNINGS_CALL
        return DocumentType.PDF
    
    def _extract_tables_from_page(self, page, page_num: int) -> List[Table]:
        """Extract tables from PDF page (simplified)"""
        # In production, use camelot or tabula
        tables = []
        # Placeholder for table extraction
        return tables
    
    def _create_chunks(
        self, 
        texts: List[str], 
        tables: List[Table],
        source_url: str
    ) -> List[Chunk]:
        """Create chunks from extracted content"""
        chunks = []
        
        for page_num, text in enumerate(texts, 1):
            # Split into paragraphs
            paragraphs = text.split('\n\n')
            
            current_chunk_text = ""
            current_section = self._detect_section(text)
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # Check if adding this paragraph exceeds chunk size
                if len(current_chunk_text) + len(para) > self.chunk_size * 4:  # ~4 chars per token
                    if current_chunk_text:
                        chunk = Chunk(
                            text=current_chunk_text.strip(),
                            position={"page": page_num},
                            section_hierarchy=[current_section] if current_section else [],
                            provenance=Provenance(
                                source_url=source_url,
                                page_number=page_num,
                                section=current_section
                            )
                        )
                        chunk.token_count = len(current_chunk_text) // 4
                        chunks.append(chunk)
                    current_chunk_text = para
                else:
                    current_chunk_text += "\n\n" + para if current_chunk_text else para
            
            # Don't forget the last chunk
            if current_chunk_text:
                chunk = Chunk(
                    text=current_chunk_text.strip(),
                    position={"page": page_num},
                    section_hierarchy=[current_section] if current_section else [],
                    provenance=Provenance(
                        source_url=source_url,
                        page_number=page_num,
                        section=current_section
                    )
                )
                chunk.token_count = len(current_chunk_text) // 4
                chunks.append(chunk)
        
        # Attach tables to relevant chunks
        for table in tables:
            if table.page_number and chunks:
                # Find chunk on same page
                for chunk in chunks:
                    if chunk.position.get("page") == table.page_number:
                        chunk.tables.append(table)
                        break
        
        return chunks
    
    def _detect_section(self, text: str) -> Optional[str]:
        """Detect document section from text patterns"""
        section_patterns = [
            (r"ITEM\s+1[A-Z]?\.\s*RISK\s+FACTORS", "Risk Factors"),
            (r"ITEM\s+7[A-Z]?\.\s*MANAGEMENT.S\s+DISCUSSION", "MD&A"),
            (r"ITEM\s+1\.\s*BUSINESS", "Business"),
            (r"ITEM\s+8\.\s*FINANCIAL\s+STATEMENTS", "Financial Statements"),
            (r"NOTES\s+TO\s+(CONSOLIDATED\s+)?FINANCIAL\s+STATEMENTS", "Notes to Financial Statements"),
        ]
        
        text_upper = text.upper()
        for pattern, section_name in section_patterns:
            if re.search(pattern, text_upper):
                return section_name
        
        return None
    
    def _fallback_parse(self, source: str, source_url: str) -> Document:
        """Fallback parser when PyMuPDF not available"""
        doc = Document(
            source_url=source_url or source,
            document_type=DocumentType.PDF,
            processing_status="failed",
        )
        return doc


# =============================================================================
# WEB PAGE PARSER
# =============================================================================

class WebPageParser(BaseParser):
    """
    Web Page Parser using trafilatura/BeautifulSoup.
    Extracts clean text, tables, and hyperlinks.
    
    Based on QuantMind's multi-modal parsing for web content.
    """
    
    def __init__(self):
        self.chunk_size = 500
    
    def can_parse(self, source: Any) -> bool:
        if isinstance(source, str):
            return source.startswith(('http://', 'https://'))
        return False
    
    def parse(self, html_content: str, source_url: str = "") -> Document:
        """Parse HTML content into Document"""
        
        doc = Document(
            source_url=source_url,
            document_type=DocumentType.WEB_PAGE,
        )
        
        # Extract clean text (using trafilatura if available)
        main_text, metadata = self._extract_main_content(html_content)
        
        # Extract tables
        tables = self._extract_tables(html_content)
        
        # Extract hyperlinks
        hyperlinks = self._extract_hyperlinks(html_content, source_url)
        
        # Set metadata
        doc.title = metadata.get('title', '')
        doc.raw_content = main_text
        
        # Determine source tier
        doc.source_tier = self._classify_source_tier(source_url)
        
        # Create chunks
        doc.chunks = self._create_chunks(
            main_text, tables, hyperlinks, source_url, doc.source_tier
        )
        
        # Set provenance
        doc.provenance = Provenance(
            source_url=source_url,
            source_domain=self._extract_domain(source_url),
            source_tier=doc.source_tier,
            crawl_date=datetime.now(),
            content_date=metadata.get('date'),
            freshness=self._calculate_freshness(metadata.get('date')),
            content_hash=hashlib.sha256(main_text.encode()).hexdigest()[:16]
        )
        
        doc.processing_status = "completed"
        return doc
    
    def _extract_main_content(self, html: str) -> Tuple[str, Dict]:
        """Extract main content, removing boilerplate"""
        try:
            import trafilatura
            text = trafilatura.extract(html, include_comments=False, include_tables=False)
            metadata = trafilatura.extract_metadata(html)
            return text or "", {
                'title': metadata.title if metadata else '',
                'date': metadata.date if metadata else None,
                'author': metadata.author if metadata else None,
            }
        except ImportError:
            # Fallback to BeautifulSoup
            return self._beautifulsoup_extract(html)
    
    def _beautifulsoup_extract(self, html: str) -> Tuple[str, Dict]:
        """Fallback extraction using BeautifulSoup"""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, 'html.parser')
            
            # Remove script, style, nav, footer
            for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                tag.decompose()
            
            # Get title
            title = soup.title.string if soup.title else ''
            
            # Get main text
            main = soup.find('main') or soup.find('article') or soup.body
            text = main.get_text(separator='\n', strip=True) if main else ''
            
            return text, {'title': title}
        except ImportError:
            return html, {}
    
    def _extract_tables(self, html: str) -> List[Table]:
        """Extract tables from HTML"""
        tables = []
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, 'html.parser')
            
            for i, table_tag in enumerate(soup.find_all('table')):
                headers = []
                rows = []
                
                # Get headers
                header_row = table_tag.find('thead')
                if header_row:
                    headers = [th.get_text(strip=True) for th in header_row.find_all(['th', 'td'])]
                
                # Get rows
                tbody = table_tag.find('tbody') or table_tag
                for tr in tbody.find_all('tr'):
                    cells = [td.get_text(strip=True) for td in tr.find_all(['td', 'th'])]
                    if cells and cells != headers:
                        rows.append(cells)
                
                if headers or rows:
                    # Use first row as headers if no header found
                    if not headers and rows:
                        headers = rows.pop(0)
                    
                    caption = table_tag.find('caption')
                    tables.append(Table(
                        headers=headers,
                        rows=rows,
                        caption=caption.get_text(strip=True) if caption else f"Table {i+1}"
                    ))
        except ImportError:
            pass
        
        return tables
    
    def _extract_hyperlinks(self, html: str, base_url: str) -> List[Hyperlink]:
        """Extract and classify hyperlinks"""
        hyperlinks = []
        try:
            from bs4 import BeautifulSoup
            from urllib.parse import urljoin, urlparse
            
            soup = BeautifulSoup(html, 'html.parser')
            base_domain = urlparse(base_url).netloc
            
            for a in soup.find_all('a', href=True):
                href = a['href']
                
                # Make absolute URL
                if not href.startswith(('http://', 'https://')):
                    href = urljoin(base_url, href)
                
                # Get surrounding context
                parent = a.parent
                context = parent.get_text(strip=True)[:100] if parent else ""
                
                # Classify link type
                link_type = self._classify_link(a, href, base_domain)
                
                hyperlinks.append(Hyperlink(
                    url=href,
                    anchor_text=a.get_text(strip=True),
                    surrounding_context=context,
                    link_type=link_type,
                ))
        except ImportError:
            pass
        
        return hyperlinks
    
    def _classify_link(self, a_tag, href: str, base_domain: str) -> str:
        """Classify link type"""
        from urllib.parse import urlparse
        
        href_domain = urlparse(href).netloc
        
        # Check for navigation links
        if a_tag.parent and a_tag.parent.name in ['nav', 'header', 'footer']:
            return "navigation"
        
        # Check for advertisement
        if 'sponsor' in href.lower() or 'ad' in a_tag.get('class', []):
            return "advertisement"
        
        # Check if citation (links to research/sources)
        citation_patterns = ['doi.org', 'arxiv.org', 'sec.gov', 'scholar.google']
        if any(p in href.lower() for p in citation_patterns):
            return "citation"
        
        # Check if same domain (internal)
        if href_domain == base_domain:
            return "internal"
        
        return "reference"
    
    def _classify_source_tier(self, url: str) -> SourceTier:
        """Classify source authority tier"""
        url_lower = url.lower()
        
        # Tier 1: Authoritative
        tier1_patterns = ['sec.gov', 'investor.', 'ir.', '.gov', 'federalreserve.gov']
        if any(p in url_lower for p in tier1_patterns):
            return SourceTier.TIER_1_AUTHORITATIVE
        
        # Tier 2: Verified reputable
        tier2_patterns = ['reuters.com', 'bloomberg.com', 'wsj.com', 'ft.com', 
                         'nytimes.com', 'nature.com', 'arxiv.org']
        if any(p in url_lower for p in tier2_patterns):
            return SourceTier.TIER_2_VERIFIED
        
        # Tier 3: Secondary
        tier3_patterns = ['wikipedia.org', 'investopedia.com', 'seekingalpha.com']
        if any(p in url_lower for p in tier3_patterns):
            return SourceTier.TIER_3_SECONDARY
        
        # Default to unverified
        return SourceTier.TIER_4_UNVERIFIED
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL"""
        from urllib.parse import urlparse
        return urlparse(url).netloc
    
    def _calculate_freshness(self, content_date: Optional[datetime]) -> ContentFreshness:
        """Calculate content freshness"""
        if not content_date:
            return ContentFreshness.RECENT
        
        age = datetime.now() - content_date
        
        if age.total_seconds() < 3600:  # < 1 hour
            return ContentFreshness.REALTIME
        elif age.days < 1:
            return ContentFreshness.FRESH
        elif age.days < 7:
            return ContentFreshness.RECENT
        elif age.days < 30:
            return ContentFreshness.DATED
        elif age.days < 365:
            return ContentFreshness.STALE
        else:
            return ContentFreshness.ARCHIVED
    
    def _create_chunks(
        self,
        text: str,
        tables: List[Table],
        hyperlinks: List[Hyperlink],
        source_url: str,
        source_tier: SourceTier
    ) -> List[Chunk]:
        """Create chunks from web content"""
        chunks = []
        
        # Split by paragraphs
        paragraphs = text.split('\n\n')
        
        current_chunk_text = ""
        current_links = []
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Check if adding this paragraph exceeds chunk size
            if len(current_chunk_text) + len(para) > self.chunk_size * 4:
                if current_chunk_text:
                    chunk = Chunk(
                        text=current_chunk_text.strip(),
                        hyperlinks=self._find_links_in_text(current_chunk_text, hyperlinks),
                        provenance=Provenance(
                            source_url=source_url,
                            source_tier=source_tier,
                            crawl_date=datetime.now()
                        )
                    )
                    chunk.token_count = len(current_chunk_text) // 4
                    chunks.append(chunk)
                current_chunk_text = para
            else:
                current_chunk_text += "\n\n" + para if current_chunk_text else para
        
        # Last chunk
        if current_chunk_text:
            chunk = Chunk(
                text=current_chunk_text.strip(),
                hyperlinks=self._find_links_in_text(current_chunk_text, hyperlinks),
                provenance=Provenance(
                    source_url=source_url,
                    source_tier=source_tier,
                    crawl_date=datetime.now()
                )
            )
            chunk.token_count = len(current_chunk_text) // 4
            chunks.append(chunk)
        
        # Distribute tables across chunks
        for table in tables:
            if chunks:
                chunks[0].tables.append(table)
        
        return chunks
    
    def _find_links_in_text(self, text: str, all_links: List[Hyperlink]) -> List[Hyperlink]:
        """Find which hyperlinks appear in this text"""
        return [
            link for link in all_links
            if link.anchor_text and link.anchor_text in text
        ]


# =============================================================================
# CSV PARSER
# =============================================================================

class CSVParser(BaseParser):
    """Parser for CSV/Excel files"""
    
    def can_parse(self, source: Any) -> bool:
        if isinstance(source, str):
            return source.lower().endswith(('.csv', '.xlsx', '.xls'))
        return False
    
    def parse(self, source: str, source_url: str = "") -> Document:
        """Parse CSV/Excel file"""
        try:
            import pandas as pd
        except ImportError:
            logger.error("pandas not installed")
            return Document(processing_status="failed")
        
        doc = Document(
            source_url=source_url or source,
            document_type=DocumentType.CSV,
        )
        
        # Read file
        if source.lower().endswith('.csv'):
            df = pd.read_csv(source)
        else:
            df = pd.read_excel(source)
        
        doc.title = Path(source).stem
        
        # Create table
        table = Table(
            headers=df.columns.tolist(),
            rows=df.values.tolist(),
            caption=doc.title
        )
        
        # Create single chunk with table
        chunk = Chunk(
            text=f"Data table with {len(df)} rows and {len(df.columns)} columns.",
            tables=[table],
            provenance=Provenance(
                source_url=source_url,
                crawl_date=datetime.now()
            )
        )
        
        doc.chunks = [chunk]
        doc.raw_content = df.to_string()
        doc.processing_status = "completed"
        
        return doc


# =============================================================================
# MULTI-MODAL PARSER (Main Interface)
# =============================================================================

class MultiModalParser:
    """
    Main parser interface that routes to appropriate parser.
    Implements QuantMind's P(D) = {T, F, M, S} extraction.
    """
    
    def __init__(self):
        self.parsers = [
            PDFParser(),
            WebPageParser(),
            CSVParser(),
        ]
    
    def parse(self, source: Any, source_url: str = "") -> Document:
        """
        Parse any supported source into a Document.
        
        Args:
            source: File path or URL or HTML content
            source_url: Original URL if source is content
            
        Returns:
            Document with extracted content
        """
        # Find appropriate parser
        for parser in self.parsers:
            if parser.can_parse(source):
                logger.info(f"Using {parser.__class__.__name__} for {source[:50]}...")
                return parser.parse(source, source_url)
        
        # Default handling
        logger.warning(f"No parser found for source type, creating empty document")
        return Document(
            source_url=source_url or str(source),
            processing_status="unsupported"
        )
    
    def parse_url(self, url: str) -> Document:
        """Fetch and parse a URL"""
        try:
            import requests
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Check content type
            content_type = response.headers.get('content-type', '')
            
            if 'application/pdf' in content_type:
                # Save PDF temporarily and parse
                import tempfile
                with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as f:
                    f.write(response.content)
                    return self.parsers[0].parse(f.name, url)
            else:
                # Parse as HTML
                return self.parsers[1].parse(response.text, url)
                
        except Exception as e:
            logger.error(f"Failed to fetch URL {url}: {e}")
            return Document(
                source_url=url,
                processing_status="failed"
            )
