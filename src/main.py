"""
Main entry point for RAG question-answering system.
"""
import os
import sys
from pathlib import Path

# Disable tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline import RAGPipeline
from config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, THRESHOLD
from rich.console import Console
from rich.panel import Panel

console = Console()


def main():
    """Main CLI interface."""
    # Path to PDF
    pdf_path = Path(__file__).parent.parent / "data" / "כתב שירות רפואה משלימה.pdf"
    
    if not pdf_path.exists():
        console.print(f"[red]Error: PDF not found at {pdf_path}[/red]")
        return
    
    console.print("[bold blue]Initializing RAG pipeline...[/bold blue]")
    
    # Initialize pipeline with centralized config
    pipeline = RAGPipeline(
        pdf_path=str(pdf_path),
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        k=TOP_K,
        threshold=THRESHOLD
    )
    
    try:
        pipeline.initialize()
        console.print("[green]✓ Pipeline initialized successfully![/green]\n")
    except Exception as e:
        console.print(f"[red]Error initializing pipeline: {e}[/red]")
        return
    
    # Interactive Q&A loop
    console.print("[bold cyan]RAG System Ready![/bold cyan]")
    console.print("Enter questions in Hebrew (or 'quit' to exit)\n")
    
    while True:
        try:
            question = input("שאלה: ").strip()
            
            if question.lower() in ['quit', 'exit', 'יציאה', '']:
                console.print("[yellow]Goodbye![/yellow]")
                break
            
            if not question:
                continue
            
            # Run RAG (debug disabled for cleaner output)
            answer, retrieved = pipeline.run_rag(question, debug=False)
            
            # Display results
            console.print()  # New line
            console.print(Panel(
                f"[bold]שאלה:[/bold] {question}\n\n[bold]תשובה:[/bold] {answer}",
                title="RAG Response",
                border_style="green"
            ))
            
            if retrieved:
                console.print(f"\n[dim]Retrieved {len(retrieved)} relevant chunks[/dim]")
            
            console.print("\n" + "="*60 + "\n")
            
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    main()

