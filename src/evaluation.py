"""
Evaluation module for RAG system accuracy testing.
"""
import re
from typing import List, Dict, Tuple
try:
    from .rag_pipeline import RAGPipeline
except ImportError:
    from rag_pipeline import RAGPipeline


class RAGEvaluator:
    """Evaluator for RAG system using gold set and metrics."""
    
    def __init__(self, pipeline: RAGPipeline):
        """
        Initialize evaluator.
        
        Args:
            pipeline: Initialized RAGPipeline instance
        """
        self.pipeline = pipeline
    
    def exact_match_numbers(self, text: str, expected_numbers: List[str]) -> bool:
        """
        Check if expected numbers appear in text.
        
        Args:
            text: Text to check
            expected_numbers: List of numbers/strings to find
            
        Returns:
            True if all expected numbers found
        """
        text_lower = text.lower()
        for num in expected_numbers:
            if num not in text and num.lower() not in text_lower:
                return False
        return True
    
    def evaluate_question(self, question: str, expected_answer: str, expected_numbers: List[str] = None) -> Dict:
        """
        Evaluate a single question-answer pair.
        
        Args:
            question: Question to ask
            expected_answer: Expected answer (for reference)
            expected_numbers: List of numbers that must appear in answer
            
        Returns:
            Dictionary with evaluation results
        """
        answer, retrieved = self.pipeline.run_rag(question)
        
        result = {
            "question": question,
            "answer": answer,
            "expected": expected_answer,
            "retrieved_chunks": len(retrieved),
            "has_no_info": "אין מידע במסמך" in answer,
            "exact_match": False,
            "partial_match": False,
            "score": 0.0
        }
        
        # Check for exact numbers if provided
        if expected_numbers:
            result["numbers_found"] = self.exact_match_numbers(answer, expected_numbers)
        else:
            result["numbers_found"] = None
        
        # Faithfulness metric: answer is faithful if all expected numbers appear and no "no info"
        result["faithful"] = result.get("numbers_found", True) and not result["has_no_info"]
        
        # Simple scoring (can be enhanced with LLM-as-a-judge)
        answer_lower = answer.lower()
        expected_lower = expected_answer.lower()
        
        # Check if answer contains key information
        key_words = re.findall(r'\d+|[א-ת]+', expected_lower)
        found_words = sum(1 for word in key_words if word in answer_lower)
        
        if found_words >= len(key_words) * 0.8:
            result["exact_match"] = True
            result["score"] = 1.0
        elif found_words >= len(key_words) * 0.5:
            result["partial_match"] = True
            result["score"] = 0.5
        else:
            result["score"] = 0.0
        
        return result
    
    def evaluate_gold_set(self, gold_set: List[Dict]) -> Dict:
        """
        Evaluate on a gold set of questions.
        
        Args:
            gold_set: List of dicts with 'question', 'expected_answer', 'expected_numbers'
            
        Returns:
            Summary statistics
        """
        results = []
        
        for item in gold_set:
            result = self.evaluate_question(
                item["question"],
                item.get("expected_answer", ""),
                item.get("expected_numbers", [])
            )
            results.append(result)
        
        # Calculate metrics
        total = len(results)
        exact = sum(1 for r in results if r["exact_match"])
        partial = sum(1 for r in results if r["partial_match"])
        total_score = sum(r["score"] for r in results)
        avg_score = total_score / total if total > 0 else 0
        
        return {
            "total_questions": total,
            "exact_matches": exact,
            "partial_matches": partial,
            "incorrect": total - exact - partial,
            "average_score": avg_score,
            "results": results
        }
    
    def test_out_of_document_questions(self, questions: List[str]) -> Dict:
        """
        Test that system correctly identifies questions outside document scope.
        
        Args:
            questions: List of questions that should NOT be answerable
            
        Returns:
            Results showing if system correctly says "no info"
        """
        results = []
        
        for question in questions:
            answer, _ = self.pipeline.run_rag(question)
            has_no_info = "אין מידע במסמך" in answer
            results.append({
                "question": question,
                "answer": answer,
                "correctly_rejected": has_no_info
            })
        
        correct_rejections = sum(1 for r in results if r["correctly_rejected"])
        
        return {
            "total_questions": len(questions),
            "correctly_rejected": correct_rejections,
            "incorrectly_answered": len(questions) - correct_rejections,
            "rejection_rate": correct_rejections / len(questions) if questions else 0,
            "results": results
        }

