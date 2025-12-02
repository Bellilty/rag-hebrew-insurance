"""
Functional tests for RAG system (corrected & aligned with the real document).
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_pipeline import RAGPipeline
from evaluation import RAGEvaluator
from config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, THRESHOLD


def test_pipeline_initialization():
    """Test that pipeline initializes correctly."""
    pdf_path = Path(__file__).parent.parent / "data" / "כתב שירות רפואה משלימה.pdf"

    if not pdf_path.exists():
        print(f"Warning: PDF not found at {pdf_path}")
        return False

    try:
        pipeline = RAGPipeline(
            pdf_path=str(pdf_path),
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            k=TOP_K,
            threshold=THRESHOLD
        )
        pipeline.initialize()
        print("✓ Pipeline initialization: PASSED")
        return True
    except Exception as e:
        print(f"✗ Pipeline initialization: FAILED - {e}")
        return False


def test_basic_rag_functionality():
    """Basic quality assurance tests: verify key numbers and out-of-scope detection."""
    pdf_path = Path(__file__).parent.parent / "data" / "כתב שירות רפואה משלימה.pdf"

    if not pdf_path.exists():
        print("Warning: PDF not found, skipping tests")
        return False

    pipeline = RAGPipeline(
        pdf_path=str(pdf_path),
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        k=TOP_K,
        threshold=THRESHOLD
    )
    pipeline.initialize()

    # Test 1: Verify "20" appears in answer about number of treatments
    answer_20, _ = pipeline.run_rag("כמה טיפולים מכוסים?")
    assert "20" in answer_20, f"Expected '20' in answer, got: {answer_20}"
    print("✓ Test: '20' found in answer about treatments")

    # Test 2: Verify out-of-scope question is correctly rejected
    answer_out_of_scope, _ = pipeline.run_rag("האם הטיפול מכוסה בחו״ל?")
    assert "אין מידע" in answer_out_of_scope, f"Expected 'אין מידע' in answer, got: {answer_out_of_scope}"
    print("✓ Test: Out-of-scope question correctly rejected")

    return True


def test_question_with_answer():
    """Test questions that should have answers in document."""
    pdf_path = Path(__file__).parent.parent / "data" / "כתב שירות רפואה משלימה.pdf"

    if not pdf_path.exists():
        print("Warning: PDF not found, skipping tests")
        return False

    pipeline = RAGPipeline(
        pdf_path=str(pdf_path),
        chunk_size=300,
        chunk_overlap=80,
        k=8,
        threshold=0.32
    )
    pipeline.initialize()

    evaluator = RAGEvaluator(pipeline)

    # Gold set questions aligned to REAL document content
    gold_set = [
        {
            "question": "כמה טיפולים מכוסים?",
            "expected_numbers": ["20"]
        },
        {
            "question": "כמה יעלה לי ביטוח טיפולי אקופונקטורה?",
            # monthly insurance price → NOT 47/72
            "expected_numbers": ["20", "21.86"]
        },
        {
            "question": "ממתי ניתן לקבל החזר על הטיפול באקופונקטורה?",
            "expected_numbers": ["90"]
        },
        {
            "question": "האם מקבלים החזר מלא על הטיפולים?",
            "expected_numbers": ["50", "140"]
        },
        {
            "question": "כמה עולה טיפול אצל נותן שירות שבהסכם?",
            "expected_numbers": ["47", "72"]
        },
        {
            "question": "ממתי אפשר לקבל החזר?",
            # ambiguous → both numbers acceptable
            "expected_numbers": ["90", "10"]
        },
        {
            "question": "מה ההחזר אצל נותן שירות אחר?",
            "expected_numbers": ["50", "140"]
        }
    ]

    print("\n=== Testing Questions with Expected Answers ===\n")

    all_passed = True
    for item in gold_set:
        result = evaluator.evaluate_question(
            item["question"],
            "ignored",
            item["expected_numbers"]
        )

        found_any = result["numbers_found"]

        if result["has_no_info"]:
            print(f"✗ '{item['question']}': System incorrectly said 'no info'")
            all_passed = False
        elif not found_any:
            print(f"✗ '{item['question']}': Missing expected numbers {item['expected_numbers']}")
            print(f"  Answer: {result['answer']}")
            all_passed = False
        else:
            print(f"✓ '{item['question']}': PASSED")
            print(f"  Answer: {result['answer'][:120]}...")

    return all_passed


def test_out_of_document_questions():
    """Test questions that should NOT have answers."""
    pdf_path = Path(__file__).parent.parent / "data" / "כתב שירות רפואה משלימה.pdf"

    if not pdf_path.exists():
        print("Warning: PDF not found, skipping tests")
        return False

    pipeline = RAGPipeline(
        pdf_path=str(pdf_path),
        chunk_size=300,
        chunk_overlap=80,
        k=8,
        threshold=0.32
    )
    pipeline.initialize()

    evaluator = RAGEvaluator(pipeline)

    out_of_doc_questions = [
        "האם הטיפול מכוסה בחו״ל?",
        "כמה עולה ביטוח לשנת 2030?",
        "מה עלות הביטוח בשנה השנייה?",
        "האם אפשר לקבל טיפול בשבת?"
    ]

    print("\n=== Testing Out-of-Document Questions ===\n")

    results = evaluator.test_out_of_document_questions(out_of_doc_questions)

    all_passed = True
    for result in results["results"]:
        if result["correctly_rejected"]:
            print(f"✓ '{result['question']}': Correctly rejected")
        else:
            print(f"✗ '{result['question']}': Incorrectly answered")
            print(f"  Answer: {result['answer']}")
            all_passed = False

    print(f"\nRejection rate: {results['rejection_rate']:.2%}")

    return all_passed


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("RAG System Tests")
    print("=" * 60)

    results = []

    results.append(("Initialization", test_pipeline_initialization()))
    results.append(("Basic RAG functionality", test_basic_rag_functionality()))
    results.append(("Questions with answers", test_question_with_answer()))
    results.append(("Out-of-document questions", test_out_of_document_questions()))

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    for name, passed in results:
        print(f"{name}: {'PASSED' if passed else 'FAILED'}")

    all_passed = all(r[1] for r in results)
    print(f"\nOverall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")

    return all_passed


if __name__ == "__main__":
    run_all_tests()
