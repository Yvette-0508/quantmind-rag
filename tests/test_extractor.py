"""
Universal file parser test - supports PDF, DOCX, XLSX, images, and audio.

Features:
- Parse files with LlamaParse
- Transcribe audio with Whisper
- Store results to Supabase cloud database
- Fetch job results from LlamaCloud API
"""

import sys
import os
import requests
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.extraction.parser import MultiModalParser, SupabaseStore

# Audio extensions that need special handling
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.webm'}


def get_api_token():
    """Get LlamaCloud API token from .env"""
    token = os.getenv("LLAMA_CLOUD_API_KEY")
    if not token:
        # Try reading directly from .env file
        env_path = Path(__file__).parent.parent / '.env'
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    if 'LLAMA_CLOUD_API_KEY' in line and '=' in line:
                        token = line.split('=', 1)[1].strip()
                        break
    return token


def fetch_job_result(job_id: str, result_type: str = "markdown"):
    """
    Fetch parsing result from LlamaCloud API.
    
    Args:
        job_id: The parsing job ID (e.g., '2c6d1bfb-1553-49bf-84e8-7966a8c98b2b')
        result_type: 'markdown' or 'text'
    """
    token = get_api_token()
    if not token:
        print("❌ Error: LLAMA_CLOUD_API_KEY not found in .env")
        return None
    
    url = f"https://api.cloud.llamaindex.ai/api/v1/parsing/job/{job_id}/result/{result_type}"
    
    headers = {
        'Accept': 'application/json',
        'Authorization': f'Bearer {token}'
    }
    
    print(f"🔍 Fetching job: {job_id}")
    print(f"📡 URL: {url}\n")
    
    response = requests.get(url, headers=headers)
    
    if response.status_code == 200:
        data = response.json()
        return data.get('markdown') or data.get('text') or str(data)
    else:
        print(f"❌ Error {response.status_code}: {response.text}")
        return None


def display_job_result(job_id: str, max_chars: int = 3000, full: bool = False, save: str = None):
    """Fetch and display job result."""
    print("=" * 60)
    print(f"📋 LLAMACLOUD JOB RESULT")
    print("=" * 60)
    
    result = fetch_job_result(job_id)
    
    if result:
        print(f"\n✅ Status: Success")
        print(f"📄 Content length: {len(result)} characters\n")
        
        # Save to file if requested
        if save:
            with open(save, 'w', encoding='utf-8') as f:
                f.write(result)
            print(f"💾 Saved to: {save}\n")
        
        print("-" * 60)
        print("CONTENT:" if full else "CONTENT PREVIEW:")
        print("-" * 60)
        
        if full:
            print(result)
        else:
            print(result[:max_chars])
            if len(result) > max_chars:
                print(f"\n... [{len(result) - max_chars} more characters]")
                print("\n💡 Use --full to see complete output")
                print("💡 Use --save <filename> to save to file")
        
        print("-" * 60)
        return result
    return None


def parse_audio(file_path: str) -> str:
    """Transcribe audio using OpenAI Whisper API."""
    try:
        from openai import OpenAI
        client = OpenAI()  # Uses OPENAI_API_KEY from .env
        
        with open(file_path, "rb") as audio_file:
            print("🎤 Transcribing audio with Whisper...")
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        return transcript.text
    except ImportError:
        return "Error: pip install openai"
    except Exception as e:
        return f"Error: {e}"


def parse_file(file_path: str, full: bool = False, save: str = None, store: bool = False):
    """Parse any supported file format."""
    path = Path(file_path)
    ext = path.suffix.lower()
    
    print(f"📁 File: {file_path}")
    print(f"📎 Type: {ext}\n")
    
    # Handle audio files separately
    if ext in AUDIO_EXTENSIONS:
        print("🎵 Audio file detected - using Whisper transcription\n")
        text = parse_audio(file_path)
        print("=" * 60)
        print("TRANSCRIPTION:")
        print("=" * 60)
        if full:
            print(text)
        else:
            print(text[:2000] if len(text) > 2000 else text)
        print(f"\n✅ Total characters: {len(text)}")
        if save:
            with open(save, 'w', encoding='utf-8') as f:
                f.write(text)
            print(f"💾 Saved to: {save}")
        return
    
    # Use LlamaParse for documents (save=True saves to Supabase)
    parser = MultiModalParser(use_multimodal=False)
    print("📄 Using LlamaParse...\n")
    
    doc = parser.parse(file_path, save=store)
    
    print("=" * 60)
    print(f"Title: {doc.title}")
    print(f"Status: {doc.processing_status}")
    print(f"Type: {doc.document_type}")
    print(f"Chunks: {len(doc.chunks)}")
    print("=" * 60)
    
    if doc.processing_status == "completed":
        # Save to file if requested
        if save:
            with open(save, 'w', encoding='utf-8') as f:
                f.write(doc.raw_content)
            print(f"💾 Saved to: {save}")
        
        print(f"\n📄 CONTENT{'' if full else ' PREVIEW'}:")
        print("-" * 40)
        if full:
            print(doc.raw_content)
        else:
            preview = doc.raw_content[:2000] if doc.raw_content else "No content"
            print(preview)
            if len(doc.raw_content) > 2000:
                print(f"\n... [{len(doc.raw_content) - 2000} more characters]")
                print("\n💡 Use --full to see complete output")
                print("💡 Use --save <filename> to save to file")
                print("💡 Use --store to save to Supabase")
        print("-" * 40)
        
        # Tables
        total_tables = sum(len(c.tables) for c in doc.chunks)
        if total_tables:
            print(f"\n📊 TABLES: {total_tables}")
            for chunk in doc.chunks:
                for t in chunk.tables:
                    print(f"  - {t.caption}: {len(t.headers)} cols, {len(t.rows)} rows")
        
        # Sections
        sections = [c.section_hierarchy[0] for c in doc.chunks if c.section_hierarchy]
        if sections:
            print(f"\n📑 SECTIONS:")
            for s in sections[:10]:
                print(f"  - {s}")
        
        print(f"\n✅ Total content: {len(doc.raw_content)} characters")
    else:
        print(f"\n❌ Failed: {doc.raw_content}")


def get_supabase_store():
    """Get Supabase store instance."""
    try:
        return SupabaseStore()
    except Exception as e:
        print(f"❌ Supabase connection failed: {e}")
        print("   Make sure SUPABASE_URL and SUPABASE_KEY are set in .env")
        return None


def list_stored_results():
    """List all stored extraction results from Supabase."""
    store = get_supabase_store()
    if not store:
        return
    
    try:
        results = store.list_all()
    except Exception as e:
        print(f"❌ Failed to fetch results: {e}")
        return
    
    if not results:
        print("📭 No stored results found in Supabase")
        return
    
    print("=" * 60)
    print(f"☁️  SUPABASE EXTRACTION RESULTS ({len(results)})")
    print("=" * 60)
    
    for r in results:
        status = "✅" if r.get('status') == 'completed' else "❌"
        result_id = str(r.get('id', ''))[:8]
        print(f"\n{status} {result_id}...")
        print(f"   Title: {r.get('title')}")
        print(f"   Type: {r.get('document_type')}")
        print(f"   Chunks: {r.get('chunks_count')} | {r.get('content_length')} chars")
        print(f"   Extracted: {r.get('extracted_at')}")
    
    print("\n" + "=" * 60)
    print("💡 View in Supabase Dashboard: Table Editor > extraction_results")


def view_stored_result(result_id: str, full: bool = False):
    """View a stored extraction result from Supabase."""
    store = get_supabase_store()
    if not store:
        return
    
    try:
        data = store.get(result_id)
    except Exception as e:
        print(f"❌ Failed to fetch result: {e}")
        return
    
    if not data:
        print(f"❌ Result not found: {result_id}")
        return
    
    print("=" * 60)
    print(f"☁️  SUPABASE RESULT: {result_id[:8]}...")
    print("=" * 60)
    print(f"Title: {data.get('title')}")
    print(f"Source: {data.get('source_url')}")
    print(f"Type: {data.get('document_type')}")
    print(f"Status: {data.get('status')}")
    print(f"Chunks: {data.get('chunks_count')}")
    print(f"Tables: {data.get('tables_count')}")
    print(f"Formulas: {data.get('formulas_count')}")
    print(f"Content Length: {data.get('content_length')} chars")
    print(f"Extracted: {data.get('extracted_at')}")
    print("-" * 60)
    
    # Show chunks summary
    chunks = data.get('chunks', [])
    if chunks:
        print(f"\n📑 CHUNKS ({len(chunks)}):")
        for i, chunk in enumerate(chunks[:5]):
            section = chunk.get('section') or 'No section'
            print(f"  [{i+1}] {section} - {chunk.get('token_count', 0)} tokens")
        if len(chunks) > 5:
            print(f"  ... and {len(chunks) - 5} more chunks")
    
    # Show content
    if full:
        print(f"\n📄 CONTENT:")
        print("-" * 40)
        content = data.get('raw_content', '')
        print(content[:5000] if len(content) > 5000 else content)
        if len(content) > 5000:
            print(f"\n... [{len(content) - 5000} more characters]")
    
    print("=" * 60)


if __name__ == "__main__":
    # Parse arguments
    args = sys.argv[1:]
    full_output = "--full" in args
    store_result = "--store" in args
    save_file = None
    
    if "--save" in args:
        save_idx = args.index("--save")
        if save_idx + 1 < len(args):
            save_file = args[save_idx + 1]
            args = [a for i, a in enumerate(args) if i != save_idx and i != save_idx + 1]
    
    args = [a for a in args if a not in ["--full", "--store"]]
    
    if args:
        arg = args[0]
        
        # Commands for Supabase stored results
        if arg == "--list":
            list_stored_results()
        elif arg == "--view" and len(args) > 1:
            view_stored_result(args[1], full=full_output)
        # Check if it's a job ID (UUID format) or --job flag
        elif arg == "--job" and len(args) > 1:
            job_id = args[1]
            display_job_result(job_id, full=full_output, save=save_file)
        elif len(arg) == 36 and arg.count('-') == 4:
            # Looks like a UUID - could be job ID or Supabase result ID
            # Try Supabase first, then LlamaCloud
            store = get_supabase_store()
            if store:
                try:
                    result = store.get(arg)
                    if result:
                        view_stored_result(arg, full=full_output)
                    else:
                        display_job_result(arg, full=full_output, save=save_file)
                except:
                    display_job_result(arg, full=full_output, save=save_file)
            else:
                display_job_result(arg, full=full_output, save=save_file)
        else:
            # Treat as file path
            parse_file(arg, full=full_output, save=save_file, store=store_result)
    else:
        # Default: look for common test files
        test_dir = Path(__file__).parent
        candidates = list(test_dir.glob("*.pdf")) + list(test_dir.glob("*.mp3"))
        if candidates:
            file_path = str(candidates[0])
            parse_file(file_path, full=full_output, save=save_file, store=store_result)
        else:
            print("Usage:")
            print("  python test_extractor.py <file_path>              # Parse a file")
            print("  python test_extractor.py <file_path> --store      # Parse and save to Supabase")
            print("  python test_extractor.py <file_path> --full       # Show full output")
            print("  python test_extractor.py <file_path> --save out.md  # Save to markdown file")
            print("  python test_extractor.py <job_id>                 # Fetch job from LlamaCloud")
            print("\nSupabase Cloud Storage:")
            print("  python test_extractor.py --list                   # List all results in Supabase")
            print("  python test_extractor.py --view <id>              # View result by UUID")
            print("  python test_extractor.py --view <id> --full       # View full content")
            print("\nSupported file formats:")
            print("  Documents: .pdf, .docx, .pptx, .xlsx, .html, .txt, .md")
            print("  Images: .jpg, .png, .gif, .webp")
            print("  Audio: .mp3, .wav, .m4a, .flac")
            print("\nExamples:")
            print("  python test_extractor.py report.pdf --store")
            print("  python test_extractor.py --list")
            print("  python test_extractor.py --view a1b2c3d4-... --full")
            sys.exit(1)
