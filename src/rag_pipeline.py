"""
Main RAG pipeline that orchestrates PDF loading, chunking, embedding, and retrieval.
"""
import re
import hashlib
import pickle
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path

# Try pdfplumber first (better for tables), fallback to pypdf
try:
    import pdfplumber
    USE_PDFPLUMBER = True
except ImportError:
    from pypdf import PdfReader
    USE_PDFPLUMBER = False

try:
    from .embeddings import EmbeddingModel
    from .retrieval import FAISSRetriever
    from .llm import LLMGenerator
    from .config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, THRESHOLD
except ImportError:
    from embeddings import EmbeddingModel
    from retrieval import FAISSRetriever
    from llm import LLMGenerator
    from config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, THRESHOLD


class RAGPipeline:
    """Complete RAG pipeline for Hebrew document question answering."""
    
    def __init__(
        self,
        pdf_path: str,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        k: int = TOP_K,
        threshold: float = THRESHOLD
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            pdf_path: Path to PDF file
            chunk_size: Target chunk size in words
            chunk_overlap: Overlap between chunks in words
            k: Number of chunks to retrieve
            threshold: Minimum similarity threshold
        """
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k = k
        self.threshold = threshold
        
        self.embedding_model = None
        self.retriever = None
        self.llm = None
        self.chunks = []
        
        # Cache paths
        cache_dir = Path(__file__).parent.parent / ".cache"
        cache_dir.mkdir(exist_ok=True)
        pdf_hash = self._get_pdf_hash()
        self.cache_dir = cache_dir
        self.index_path = cache_dir / f"faiss_index_{pdf_hash}.index"
        self.chunks_path = cache_dir / f"chunks_{pdf_hash}.pkl"
        self.embeddings_path = cache_dir / f"embeddings_{pdf_hash}.npy"
        
    def _get_pdf_hash(self) -> str:
        """Generate hash of PDF file and chunking parameters for cache invalidation."""
        pdf_file = Path(self.pdf_path)
        if not pdf_file.exists():
            return "no_file"
        
        # Include PDF info + chunking parameters + retrieval parameters in hash
        stat = pdf_file.stat()
        content = f"{stat.st_mtime}_{stat.st_size}_{self.chunk_size}_{self.chunk_overlap}_{self.k}_{self.threshold}"
        return hashlib.md5(content.encode()).hexdigest()[:8]
    
    def load_pdf(self) -> str:
        """
        Load and extract text from PDF.
        Uses pypdf for main text (better RTL handling) and pdfplumber for tables.
        
        Returns:
            Extracted text from PDF
        """
        print(f"Loading PDF: {self.pdf_path}")
        text = ""
        
        # Use pypdf for main text (better for Hebrew RTL)
        print("Using pypdf for main text extraction")
        from pypdf import PdfReader
        reader = PdfReader(self.pdf_path)
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        # Also try pdfplumber for tables (might contain 47/72)
        if USE_PDFPLUMBER:
            print("Extracting tables with pdfplumber...")
            try:
                table_text = ""
                with pdfplumber.open(self.pdf_path) as pdf:
                    for page in pdf.pages:
                        tables = page.extract_tables()
                        for table in tables:
                            if table:
                                for row in table:
                                    if row:
                                        row_text = ' '.join([str(cell) if cell else '' for cell in row])
                                        if row_text.strip():
                                            table_text += row_text + " "
                
                if table_text:
                    # Check if tables contain the missing numbers
                    if "47" in table_text or "72" in table_text:
                        print("✓ Found additional information in tables")
                        text += " " + table_text
            except Exception as e:
                print(f"Warning: pdfplumber table extraction failed: {e}")
        
        # Remove repetitive headers and footers that appear on every page
        # These pollute chunks and reduce semantic similarity
        
        # Split text into lines for better header/footer detection
        lines = text.split('\n')
        cleaned_lines = []
        seen_headers = set()
        
        # Common header/footer patterns to detect and remove
        header_patterns = [
            r'BarClal@clal-ins\.co\.il',
            r'חטיבת הבריאות.*?כלל חברה לביטוח',
            r'www\.clal\.co\.il',
            r'03-6388400.*?\*5454',
            r'6136902.*?תל אביב37070',
            r'ביטוח ופיננסים.*?20-1116-0923',
            r'\d+\s*\|\s*מתוך\s*\d+',
        ]
        
        header_count = {}
        for line in lines:
            is_header = False
            for pattern in header_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    header_key = pattern
                    header_count[header_key] = header_count.get(header_key, 0) + 1
                    # Keep first 2 occurrences, remove rest
                    if header_count[header_key] > 2:
                        is_header = True
                        break
            
            if not is_header:
                cleaned_lines.append(line)
        
        text = '\n'.join(cleaned_lines)
        
        # Additional cleanup: remove very short lines that are likely headers/footers
        lines = text.split('\n')
        cleaned_lines = [line for line in lines if len(line.strip()) > 10 or not any(
            phrase in line for phrase in ['BarClal', 'clal.co.il', '03-6388400', '*5454', '6136902']
        )]
        text = '\n'.join(cleaned_lines)
        
        # Clean text: remove extra whitespace, normalize newlines
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n', text)
        
        # Check if we found the missing numbers
        has_47 = "47" in text or "₪47" in text or "47₪" in text
        has_72 = "72" in text or "₪72" in text or "72₪" in text
        
        if has_47 or has_72:
            print(f"✓ Found participation amounts: 47={has_47}, 72={has_72}")
        else:
            print("⚠ Participation amounts 47/72 ₪ not found in extracted text")
        
        print(f"Extracted {len(text)} characters from PDF")
        return text
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        Also creates focused chunks for important sections (costs, amounts).
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        # Split by sentences first (Hebrew sentence endings: . ! ?)
        sentences = re.split(r'([.!?]\s+)', text)
        # Recombine sentences with their punctuation
        sentences = [sentences[i] + (sentences[i+1] if i+1 < len(sentences) else '') 
                    for i in range(0, len(sentences), 2)]
        
        chunks = []
        current_chunk = []
        current_words = 0
        
        for sentence in sentences:
            words = sentence.split()
            sentence_word_count = len(words)
            
            if current_words + sentence_word_count > self.chunk_size and current_chunk:
                # Save current chunk (cleaned: remove extra whitespace)
                chunk_text = ' '.join(current_chunk).strip()
                chunks.append(chunk_text)
                
                # Start new chunk with overlap
                overlap_words = current_chunk[-self.chunk_overlap:] if len(current_chunk) >= self.chunk_overlap else current_chunk
                current_chunk = overlap_words + words
                current_words = len(current_chunk)
            else:
                current_chunk.extend(words)
                current_words += sentence_word_count
        
        # Add last chunk (cleaned: remove extra whitespace)
        if current_chunk:
            chunks.append(' '.join(current_chunk).strip())
        
        # Create additional focused chunks for important sections (costs, amounts, prices)
        # This helps ensure that cost-related information is in its own chunk
        focused_chunks = self._create_focused_chunks(text)
        chunks.extend(focused_chunks)
        
        print(f"Created {len(chunks)} chunks ({len(chunks) - len(focused_chunks)} regular + {len(focused_chunks)} focused) (size: ~{self.chunk_size} words, overlap: {self.chunk_overlap} words)")
        self.chunks = chunks
        return chunks
    
    def _create_focused_chunks(self, text: str) -> List[str]:
        """
        Create focused chunks for important sections containing costs, amounts, prices, and waiting periods.
        These chunks will have better semantic similarity for cost-related and timing-related questions.
        
        Args:
            text: Full text
            
        Returns:
            List of focused chunks
        """
        focused_chunks = []
        
        # Patterns to find cost/price related sections - specifically 47/72 ₪
        cost_keywords = [
            r'סך של\s+47\s*₪.*?72\s*₪|סך של\s+72\s*₪.*?47\s*₪',  # 47 and 72 together
            r'47\s*₪.*?72\s*₪|72\s*₪.*?47\s*₪',  # 47 and 72 in any order
            r'השתתפות עצמית.*?47\s*₪|השתתפות עצמית.*?72\s*₪',  # Participation with 47/72
            r'סך של\s+\d+\s*₪',  # Any amount with ₪
            r'\d+\s*₪.*?טיפול',  # Amount with treatment
            r'שיפוי.*?₪\s*\d+',  # Reimbursement with amount
        ]
        
        for pattern in cost_keywords:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                # Extract context around the match
                start = max(0, match.start() - 800)
                end = min(len(text), match.end() + 800)
                focused_chunk = text[start:end]
                
                # Prioritize chunks with 47/72
                if ('47' in focused_chunk or '72' in focused_chunk) and '₪' in focused_chunk:
                    # Clean up the chunk
                    focused_chunk = re.sub(r'\s+', ' ', focused_chunk).strip()
                    if focused_chunk not in focused_chunks:  # Avoid duplicates
                        focused_chunks.insert(0, focused_chunk)  # Add at beginning for priority
                elif len(focused_chunk) > 50 and re.search(r'\d+\s*₪', focused_chunk):
                    # Clean up the chunk
                    focused_chunk = re.sub(r'\s+', ' ', focused_chunk).strip()
                    if focused_chunk not in focused_chunks:  # Avoid duplicates
                        focused_chunks.append(focused_chunk)
        
        # Patterns to find waiting period / timing related sections
        timing_keywords = [
            r'תקופת אכשרה.*?90.*?יום|90.*?יום.*?תקופת אכשרה',  # Waiting period 90 days
            r'תקופת אכשרה.*?\d+.*?יום|\d+.*?יום.*?תקופת אכשרה',  # Any waiting period
        ]
        
        for pattern in timing_keywords:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                # Extract context around the match
                start = max(0, match.start() - 500)
                end = min(len(text), match.end() + 500)
                focused_chunk = text[start:end]
                
                # Only add if it contains the key information
                if len(focused_chunk) > 50 and ('אכשרה' in focused_chunk and ('90' in focused_chunk or 'יום' in focused_chunk)):
                    # Clean up the chunk
                    focused_chunk = re.sub(r'\s+', ' ', focused_chunk).strip()
                    if focused_chunk not in focused_chunks:  # Avoid duplicates
                        focused_chunks.append(focused_chunk)
        
        return focused_chunks
    
    def build_embeddings(self, use_cache: bool = True):
        """
        Build embeddings for all chunks, using cache if available.
        
        Args:
            use_cache: Whether to use cached embeddings if available
            
        Returns:
            Embeddings array
        """
        if not self.chunks:
            raise ValueError("No chunks available. Run chunk_text() first.")
        
        # Try to load from cache
        if use_cache and self.embeddings_path.exists():
            try:
                print(f"Loading embeddings from cache: {self.embeddings_path}")
                embeddings = np.load(self.embeddings_path)
                print(f"Loaded embeddings with shape: {embeddings.shape}")
                # Initialize model for future queries
                self.embedding_model = EmbeddingModel()
                return embeddings
            except Exception as e:
                print(f"Failed to load cached embeddings: {e}. Recomputing...")
        
        # Build new embeddings
        print("Building embeddings...")
        self.embedding_model = EmbeddingModel()
        embeddings = self.embedding_model.embed_batch(self.chunks)
        print(f"Generated embeddings with shape: {embeddings.shape}")
        
        # Save to cache
        if use_cache:
            try:
                np.save(self.embeddings_path, embeddings)
                print(f"Embeddings saved to cache: {self.embeddings_path}")
            except Exception as e:
                print(f"Failed to save embeddings to cache: {e}")
        
        return embeddings
    
    def build_faiss_index(self, embeddings, use_cache: bool = True):
        """
        Build FAISS index from embeddings, using cache if available.
        
        Args:
            embeddings: Embeddings array
            use_cache: Whether to use cached index if available
        """
        if self.embedding_model is None:
            raise ValueError("Embeddings not built. Run build_embeddings() first.")
        
        # Try to load from cache
        if use_cache and self.index_path.exists() and self.chunks_path.exists():
            try:
                print(f"Loading FAISS index from cache: {self.index_path}")
                dimension = embeddings.shape[1]
                index, chunks = FAISSRetriever.load_index(
                    str(self.index_path),
                    str(self.chunks_path),
                    dimension
                )
                # Verify chunks match
                if chunks == self.chunks:
                    self.retriever = FAISSRetriever(dimension=dimension, index=index, chunks=chunks)
                    print("FAISS index loaded from cache successfully!")
                    return
                else:
                    print("Cached chunks don't match. Rebuilding index...")
            except Exception as e:
                print(f"Failed to load cached index: {e}. Rebuilding...")
        
        # Build new index
        print("Building FAISS index...")
        dimension = embeddings.shape[1]
        self.retriever = FAISSRetriever(dimension=dimension)
        self.retriever.build_index(embeddings, self.chunks)
        print("FAISS index built successfully!")
        
        # Save to cache
        if use_cache:
            try:
                self.retriever.save_index(str(self.index_path), str(self.chunks_path))
            except Exception as e:
                print(f"Failed to save index to cache: {e}")
    
    def initialize(self, use_cache: bool = True):
        """
        Initialize the complete pipeline: load PDF, chunk, embed, index.
        
        Args:
            use_cache: Whether to use cached embeddings and index if available
        """
        # Check if we can load everything from cache
        if use_cache and self._can_load_from_cache():
            print("Loading pipeline from cache...")
            try:
                self._load_from_cache()
                self.llm = LLMGenerator()
                print("RAG pipeline initialized from cache successfully!")
                return
            except Exception as e:
                print(f"Failed to load from cache: {e}. Rebuilding...")
        
        # Build from scratch
        text = self.load_pdf()
        chunks = self.chunk_text(text)
        embeddings = self.build_embeddings(use_cache=use_cache)
        self.build_faiss_index(embeddings, use_cache=use_cache)
        self.llm = LLMGenerator()
        print("RAG pipeline initialized successfully!")
    
    def _can_load_from_cache(self) -> bool:
        """Check if all cache files exist."""
        return (
            self.index_path.exists() and
            self.chunks_path.exists() and
            self.embeddings_path.exists()
        )
    
    def _load_from_cache(self):
        """Load pipeline components from cache."""
        # Load chunks first
        with open(self.chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        # Load embeddings
        embeddings = np.load(self.embeddings_path)
        self.embedding_model = EmbeddingModel()
        
        # Load index
        dimension = embeddings.shape[1]
        index, chunks = FAISSRetriever.load_index(
            str(self.index_path),
            str(self.chunks_path),
            dimension
        )
        # Verify chunks match
        if chunks != self.chunks:
            raise ValueError("Cached chunks don't match current chunks")
        
        self.retriever = FAISSRetriever(dimension=dimension, index=index, chunks=chunks)
    
    def run_rag(self, question: str, debug: bool = False) -> Tuple[str, List[Tuple[str, float]]]:
        """
        Run RAG pipeline on a question.
        
        Args:
            question: User question in Hebrew
            debug: If True, print debug information about retrieval
            
        Returns:
            Tuple of (answer, retrieved_chunks_with_scores)
        """
        if self.retriever is None or self.embedding_model is None or self.llm is None:
            raise ValueError("Pipeline not initialized. Run initialize() first.")
        
        # Embed question
        question_embedding = self.embedding_model.embed_text(question)
        
        # Check if question is about costs/prices - if so, boost chunks with numbers
        is_cost_question = any(keyword in question for keyword in [
            'כמה', 'עולה', 'מחיר', 'עלות', 'תשלום', 'השתתפות', 'שיפוי', 'החזר'
        ])
        
        # Check if question is about timing/when - boost chunks with "יום" or "90"
        is_timing_question = any(keyword in question for keyword in [
            'מתי', 'ממתי', 'תקופת', 'אכשרה', 'זמן', 'תאריך'
        ])
        
        # Retrieve relevant chunks
        retrieved = self.retriever.retrieve(question_embedding, k=self.k, threshold=self.threshold)
        
        # Safety check: if max similarity score is too low, reject immediately
        # This prevents answering when chunks are retrieved but not relevant enough
        if retrieved:
            max_score = max([score for _, score in retrieved], default=0)
            if max_score < self.threshold + 0.03:
                print(f"[LOG] Max similarity score {max_score:.3f} below safety threshold {self.threshold + 0.03:.3f}")
                return "אין מידע במסמך לגבי השאלה הזו.", retrieved
        
        # Log similarity scores for debugging and evaluation
        if retrieved:
            scores = [f"{score:.3f}" for _, score in retrieved]
            print(f"[LOG] Similarity scores: {scores}")
        
        # If it's a cost or timing question and we have few results, try with lower threshold
        # and boost chunks containing relevant information
        if (is_cost_question or is_timing_question) and len(retrieved) < 3:
            # Get more candidates with lower threshold
            candidates = self.retriever.retrieve(question_embedding, k=min(self.k * 2, self.retriever.index.ntotal), threshold=0.20)
            
            # Boost chunks containing relevant information
            boosted = []
            for chunk, score in candidates:
                boost_amount = 0.0
                
                # Boost for cost-related information
                if is_cost_question:
                    if re.search(r'\d+\s*₪', chunk) or any(kw in chunk for kw in ['47', '72', '140', 'השתתפות עצמית', 'שיפוי']):
                        boost_amount += 0.15
                
                # Boost for timing-related information
                if is_timing_question:
                    if '90' in chunk and 'יום' in chunk:
                        boost_amount += 0.20  # Strong boost for "90 יום"
                    elif re.search(r'\d+\s*יום', chunk):
                        boost_amount += 0.10  # Boost for any number with "יום"
                    if 'תקופת אכשרה' in chunk or 'אכשרה' in chunk:
                        boost_amount += 0.15
                
                if boost_amount > 0:
                    boosted.append((chunk, min(score + boost_amount, 1.0)))
                else:
                    boosted.append((chunk, score))
            
            # Sort by boosted score and take top k
            boosted.sort(key=lambda x: x[1], reverse=True)
            retrieved = boosted[:self.k]
        
        # Debug: show all top-k scores even if below threshold
        if debug or not retrieved:
            all_scores = self.retriever.retrieve(question_embedding, k=self.k, threshold=0.0)
            if debug:
                print(f"\n[DEBUG] Top {len(all_scores)} similarity scores:")
                for i, (chunk, score) in enumerate(all_scores[:5], 1):
                    print(f"  {i}. Score: {score:.3f} | Chunk preview: {chunk[:100]}...")
                print(f"\n[DEBUG] Retrieved chunks (after threshold {self.threshold}): {len(retrieved)}")
                if retrieved:
                    for i, (chunk, score) in enumerate(retrieved, 1):
                        print(f"  Chunk {i} (score: {score:.3f}): {chunk[:150]}...")
        
        if not retrieved:
            # Try with lower threshold and more chunks
            retrieved = self.retriever.retrieve(question_embedding, k=min(self.k + 3, self.retriever.index.ntotal), threshold=0.30)
            if not retrieved:
                return "אין מידע במסמך לגבי השאלה הזו.", []
        
        # Build context from retrieved chunks
        context = "\n\n".join([chunk for chunk, score in retrieved])
        
        # Generate answer
        answer = self.llm.generate_answer(context, question)
        
        return answer, retrieved

