"""
Uvicorn server launcher for the RAG API.

Run this file to start the FastAPI web service.

Usage:
    python src/server.py
    # or
    cd src && python server.py
"""
import sys
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True  # Auto-reload on code changes (useful for development)
    )


