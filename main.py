#!/usr/bin/env python3
"""
QuantMind RAG System - Main Entry Point

Usage:
    # Run API server
    python main.py serve
    
    # Run with custom config
    python main.py serve --port 8000 --host 0.0.0.0
    
    # Quick CLI query
    python main.py query "What was Apple's revenue?"
    
    # Ingest a file
    python main.py ingest path/to/document.pdf
"""

import argparse
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def serve(args):
    """Run the API server"""
    import uvicorn
    from src.api.routes import create_app
    from src.pipeline import PipelineConfig
    
    config = PipelineConfig(
        vector_store_type="chroma" if args.persist else "memory",
        persist_directory=args.persist,
        use_mock_llm=args.mock,
    )
    
    app = create_app(config)
    
    logger.info(f"Starting QuantMind API server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def query_cmd(args):
    """Run a query from command line"""
    from src.pipeline import create_pipeline
    
    pipeline = create_pipeline(
        use_mock=args.mock,
        persist_path=args.persist
    )
    
    # Ingest any provided documents
    for doc in args.documents:
        if doc.startswith(('http://', 'https://')):
            pipeline.ingest_url(doc)
        elif Path(doc).exists():
            pipeline.ingest_file(doc)
        else:
            logger.warning(f"Skipping invalid document: {doc}")
    
    # Run query
    response = pipeline.query(args.question)
    
    print("\n" + "="*60)
    print("ANSWER:")
    print("="*60)
    print(response.answer)
    print("\n" + "-"*60)
    print(f"Confidence: {response.confidence_score:.0%}")
    print(f"Sources used: {len(response.sources_used)}")
    if response.verification:
        print(f"Verified: {response.verification.is_verified}")
        print(f"Claims verified: {response.verification.claims_verified}/{response.verification.claims_total}")


def ingest_cmd(args):
    """Ingest documents"""
    from src.pipeline import create_pipeline
    
    pipeline = create_pipeline(
        use_mock=True,
        persist_path=args.persist
    )
    
    for path in args.files:
        if path.startswith(('http://', 'https://')):
            doc = pipeline.ingest_url(path)
        elif Path(path).exists():
            doc = pipeline.ingest_file(path)
        else:
            logger.error(f"File not found: {path}")
            continue
        
        print(f"Ingested: {doc.title or path}")
        print(f"  - ID: {doc.id}")
        print(f"  - Chunks: {len(doc.chunks)}")
        print(f"  - Entities: {len(doc.entities)}")


def main():
    parser = argparse.ArgumentParser(
        description="QuantMind RAG System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Serve command
    serve_parser = subparsers.add_parser('serve', help='Run API server')
    serve_parser.add_argument('--host', default='127.0.0.1', help='Host to bind')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port to bind')
    serve_parser.add_argument('--persist', help='Directory for persistent storage')
    serve_parser.add_argument('--mock', action='store_true', help='Use mock LLM')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Run a query')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--documents', '-d', nargs='*', default=[], help='Documents to ingest first')
    query_parser.add_argument('--persist', help='Directory for persistent storage')
    query_parser.add_argument('--mock', action='store_true', default=True, help='Use mock LLM')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest documents')
    ingest_parser.add_argument('files', nargs='+', help='Files or URLs to ingest')
    ingest_parser.add_argument('--persist', help='Directory for persistent storage')
    
    args = parser.parse_args()
    
    if args.command == 'serve':
        serve(args)
    elif args.command == 'query':
        query_cmd(args)
    elif args.command == 'ingest':
        ingest_cmd(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
