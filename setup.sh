#!/bin/bash
# Setup script for Multi-Agent RAG with Federated Learning
# Run this in a fresh virtual environment

echo "=== Setting up Multi-Agent RAG with Federated Learning ==="

# Create and activate virtual environment (if not already active)
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Creating virtual environment..."
    python -m venv .venv
    source .venv/Scripts/activate  # Windows Git Bash
    # source .venv/bin/activate    # Linux/Mac
fi

echo "Installing dependencies..."

# Core dependencies
pip install --upgrade pip

# Install PyTorch CPU (for 4GB VRAM, use CPU for embeddings)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install \
    numpy \
    chromadb \
    sentence-transformers \
    transformers \
    peft \
    flwr \
    fastapi \
    uvicorn \
    pydantic \
    requests \
    python-dotenv \
    SpeechRecognition

echo "Creating data directories..."
mkdir -p data/raw data/processed models/checkpoints models/embeddings logs chroma_db

echo "=== Setup Complete ==="
echo ""
echo "To run the system:"
echo "  1. Start Ollama:  ollama serve"
echo "  2. Pull model:    ollama pull sarvam:2b-instruct-q4_K_M"
echo "  3. Run CLI:       python src/main.py"
echo "  4. Run API:       uvicorn src.api:app --host 0.0.0.0 --port 8000"
echo ""
echo "To run tests:"
echo "  python -m unittest discover tests -v"
