"""
Configuration file for RAG pipeline hyperparameters.

Centralized configuration for easy tuning and maintenance.
All hyperparameters are defined here and imported by other modules.
"""

# Chunking parameters
CHUNK_SIZE = 300  # Optimal size for Hebrew documents: allows full context without losing precision
CHUNK_OVERLAP = 80  # Prevents sentence cutting and ensures critical info isn't lost at boundaries

# Retrieval parameters
TOP_K = 8  # Number of chunks to retrieve: provides wide coverage, especially for insurance documents where info is scattered
THRESHOLD = 0.32  # Optimal for Hebrew: high enough to detect irrelevance, low enough not to miss information

# LLM parameters
LLM_MODEL = "gpt-4o-mini"  # Accurate, cheap, fast - suitable for short Hebrew RAG tasks
LLM_TEMPERATURE = 0.1  # Low temperature for deterministic, faithful answers

# Embedding model
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # Good balance of quality and speed for Hebrew

