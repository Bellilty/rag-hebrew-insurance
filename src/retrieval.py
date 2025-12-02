"""
Module for FAISS-based retrieval of relevant document chunks.

Using FAISS IndexFlatIP because embeddings are normalized,
so inner product = cosine similarity. Best choice for small/medium RAG documents.
"""
import numpy as np
import faiss
import pickle
from pathlib import Path
from typing import List, Tuple, Optional


class FAISSRetriever:
    """FAISS-based retriever for semantic search."""
    
    def __init__(self, dimension: int = 384, index: Optional[faiss.Index] = None, chunks: Optional[List[str]] = None):
        """
        Initialize FAISS index.
        
        Args:
            dimension: Dimension of the embedding vectors
            index: Optional pre-loaded FAISS index
            chunks: Optional pre-loaded chunks list
        """
        self.dimension = dimension
        if index is not None and chunks is not None:
            # Use pre-loaded index and chunks
            self.index = index
            self.chunks = chunks
            print(f"Using pre-loaded FAISS index with {len(chunks)} chunks")
        else:
            # IndexFlatIP = Inner Product (equivalent to cosine similarity with normalized vectors)
            self.index = faiss.IndexFlatIP(dimension)
            self.chunks = []
            print(f"Initialized new FAISS index with dimension {dimension}")
    
    def build_index(self, embeddings: np.ndarray, chunks: List[str]):
        """
        Build FAISS index from embeddings and store chunks.
        
        Args:
            embeddings: Normalized embedding vectors (numpy array)
            chunks: List of text chunks corresponding to embeddings
        """
        if len(embeddings) == 0:
            raise ValueError("Cannot build index with empty embeddings")
        
        # Ensure embeddings are float32 for FAISS
        embeddings = embeddings.astype('float32')
        
        # Verify embeddings are normalized
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            print("Warning: Embeddings are not normalized. Normalizing...")
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            embeddings = embeddings / norms
        
        self.index.add(embeddings)
        self.chunks = chunks
        print(f"Index built with {len(chunks)} chunks")
    
    def retrieve(self, query_embedding: np.ndarray, k: int = 4, threshold: float = 0.55) -> List[Tuple[str, float]]:
        """
        Retrieve top-k most similar chunks.
        
        Args:
            query_embedding: Normalized query embedding vector
            k: Number of chunks to retrieve
            threshold: Minimum similarity score (cosine similarity)
            
        Returns:
            List of tuples (chunk_text, similarity_score) sorted by similarity
        """
        if self.index.ntotal == 0:
            return []
        
        # Ensure query embedding is normalized
        query_norm = np.linalg.norm(query_embedding)
        if query_norm > 0:
            query_embedding = query_embedding / query_norm
        
        # Ensure float32
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        
        # Search in FAISS
        k = min(k, self.index.ntotal)
        similarities, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if similarity >= threshold:
                results.append((self.chunks[idx], float(similarity)))
        
        return results
    
    def get_all_chunks(self) -> List[str]:
        """Get all stored chunks."""
        return self.chunks
    
    def save_index(self, index_path: str, chunks_path: str):
        """
        Save FAISS index and chunks to disk.
        
        Args:
            index_path: Path to save FAISS index
            chunks_path: Path to save chunks list
        """
        faiss.write_index(self.index, index_path)
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        print(f"Index saved to {index_path}")
        print(f"Chunks saved to {chunks_path}")
    
    @staticmethod
    def load_index(index_path: str, chunks_path: str, dimension: int) -> Tuple[faiss.Index, List[str]]:
        """
        Load FAISS index and chunks from disk.
        
        Args:
            index_path: Path to FAISS index file
            chunks_path: Path to chunks file
            dimension: Expected dimension of embeddings
            
        Returns:
            Tuple of (FAISS index, chunks list)
        """
        index = faiss.read_index(index_path)
        with open(chunks_path, 'rb') as f:
            chunks = pickle.load(f)
        print(f"Index loaded from {index_path}")
        print(f"Chunks loaded from {chunks_path}")
        return index, chunks

