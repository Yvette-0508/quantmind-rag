"""
Configuration Settings for QuantMind RAG System

Supports:
- Environment variables
- .env file
- Default values
"""

import os
from typing import Optional
from dataclasses import dataclass
from pathlib import Path


def get_env(key: str, default: str = "") -> str:
    """Get environment variable with optional default"""
    return os.environ.get(key, default)


def get_env_bool(key: str, default: bool = False) -> bool:
    """Get boolean environment variable"""
    val = os.environ.get(key, str(default)).lower()
    return val in ('true', '1', 'yes')


def get_env_int(key: str, default: int = 0) -> int:
    """Get integer environment variable"""
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


@dataclass
class Settings:
    """Application settings"""
    
    # API Settings
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_debug: bool = False
    
    # Storage Settings
    vector_store_type: str = "memory"  # memory, chroma, qdrant
    persist_directory: Optional[str] = None
    
    # Embedding Settings
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    
    # LLM Settings
    llm_provider: str = "openai"  # openai, anthropic, mock
    llm_model: str = "gpt-4o-mini"
    llm_api_key: Optional[str] = None
    
    # Retrieval Settings
    max_chunks: int = 10
    max_tokens: int = 4000
    enable_reranking: bool = True
    
    # Verification Settings
    enable_verification: bool = True
    min_source_tier: int = 3
    similarity_threshold: float = 0.6
    
    # Summarization Settings
    enable_summarization: bool = True
    cheap_model: str = "gpt-4o-mini"
    powerful_model: str = "gpt-4o"
    
    @classmethod
    def from_env(cls) -> 'Settings':
        """Load settings from environment variables"""
        return cls(
            api_host=get_env("QUANTMIND_HOST", "127.0.0.1"),
            api_port=get_env_int("QUANTMIND_PORT", 8000),
            api_debug=get_env_bool("QUANTMIND_DEBUG", False),
            
            vector_store_type=get_env("QUANTMIND_VECTOR_STORE", "memory"),
            persist_directory=get_env("QUANTMIND_PERSIST_DIR") or None,
            
            embedding_model=get_env("QUANTMIND_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            
            llm_provider=get_env("QUANTMIND_LLM_PROVIDER", "openai"),
            llm_model=get_env("QUANTMIND_LLM_MODEL", "gpt-4o-mini"),
            llm_api_key=get_env("OPENAI_API_KEY") or get_env("ANTHROPIC_API_KEY"),
            
            max_chunks=get_env_int("QUANTMIND_MAX_CHUNKS", 10),
            max_tokens=get_env_int("QUANTMIND_MAX_TOKENS", 4000),
            enable_reranking=get_env_bool("QUANTMIND_RERANKING", True),
            
            enable_verification=get_env_bool("QUANTMIND_VERIFICATION", True),
            min_source_tier=get_env_int("QUANTMIND_MIN_TIER", 3),
            
            enable_summarization=get_env_bool("QUANTMIND_SUMMARIZATION", True),
        )


# Load .env file if present
def load_dotenv():
    """Load environment variables from .env file"""
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())


# Load .env on import
load_dotenv()

# Global settings instance
settings = Settings.from_env()
