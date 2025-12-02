"""
Module for generating embeddings using multilingual Sentence Transformers.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List


class EmbeddingModel:
    """Wrapper for multilingual embedding model."""
    
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the Sentence Transformers model to use
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully!")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text and normalize it.
        
        Args:
            text: Input text to embed
            
        Returns:
            Normalized embedding vector
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        # Normalize to unit length for cosine similarity
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a batch of texts and normalize them.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            Matrix of normalized embedding vectors
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        # Normalize each embedding to unit length
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        embeddings = embeddings / norms
        return embeddings

