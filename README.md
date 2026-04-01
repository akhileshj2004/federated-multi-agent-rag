# Federated Multi-Agent RAG System

A Python-based Multi-Agent RAG system that uses Federated Learning to improve a local Sarvam-2B model for Soliga-English translation. Optimized for GTX 1650 (4GB VRAM).

## Features

- **Multi-Agent System**: Router → RAG → Refinement agents using LangGraph
- **Federated Learning**: LoRA fine-tuning with Flower (flwr)
- **Memory Optimized**: 4-bit quantization, gradient checkpointing for 4GB VRAM
- **Audio Support**: Speech-to-text for Soliga language input
- **Vector Store**: ChromaDB with parallel text retrieval
- **REST API**: FastAPI endpoints for integration

## System Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | GTX 1650 (4GB VRAM) or equivalent |
| RAM | 8GB minimum |
| Python | 3.10+ |
| LLM | Ollama with `sarvam:2b-instruct-q4_K_M` |

## Quick Start

### 1. Create Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# PyTorch (CPU for embeddings - saves GPU VRAM)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Setup Ollama

```bash
# Install Ollama from https://ollama.com
# Start the server
ollama serve

# Pull the Sarvam model (quantized for 4GB VRAM)
ollama pull sarvam:2b-instruct-q4_K_M
```

### 4. Ingest Data

```bash
# Place your parallel texts in data/raw/
# text_train.soliga - Soliga sentences
# text_train.eng - English translations

# Ingest into ChromaDB
python src/ingest.py
```

### 5. Run the System

```bash
# Interactive CLI
python src/main.py

# With audio support
python src/main.py --mode interactive --audio

# Single query
python src/main.py --mode query --text "ನಮಸ್ಕಾರ"

# API server
python src/main.py --mode api --port 8000
```

## Project Structure

```
federated-multi-agent-rag/
├── src/
│   ├── agents/          # Multi-agent system
│   │   ├── router_agent.py      # Language detection
│   │   ├── retrieval_agent.py   # RAG retrieval
│   │   ├── generation_agent.py  # Response generation
│   │   ├── audio_agent.py       # Speech-to-text
│   │   └── orchestrator_agent.py # LangGraph workflow
│   ├── rag/             # RAG pipeline
│   │   ├── embeddings.py        # Sentence transformers
│   │   ├── vector_store.py      # ChromaDB wrapper
│   │   ├── retriever.py         # Parallel text retrieval
│   │   └── reranker.py          # Result reranking
│   ├── federated/       # Federated Learning
│   │   ├── client.py            # Flower NumPy client
│   │   ├── server.py            # Flower server
│   │   ├── aggregator.py        # FedAvg, FedProx
│   │   └── privacy.py           # Differential privacy
│   ├── models/          # Model wrappers
│   │   ├── sarvam_wrapper.py    # Ollama integration
│   │   └── fine_tuner.py        # LoRA fine-tuning
│   ├── config/          # Configuration
│   │   ├── settings.py          # Pydantic settings
│   │   └── federated_config.py  # FL parameters
│   ├── api/             # REST API
│   │   ├── routes.py            # FastAPI endpoints
│   │   └── schemas.py           # Request/Response models
│   └── main.py          # Entry point
├── scripts/
│   ├── run_training.py          # Simulated FL training
│   ├── start_server.py          # FL server
│   └── start_client.py          # FL client
├── tests/               # Unit tests
├── data/raw/            # Parallel text files
└── requirements.txt
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/query` | Process Soliga/English query |
| POST | `/api/v1/retrieve` | Retrieve similar documents |
| POST | `/api/v1/ingest` | Add parallel texts |
| POST | `/api/v1/train` | Run federated training |
| GET | `/api/v1/health` | Health check |

### Example Request

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "ನಮಸ್ಕಾರ", "top_k": 5}'
```

## Federated Learning

### Simulated Mode (Single Machine)

```bash
python scripts/run_training.py --data-dir ./data/raw --rounds 3 --clients 2
```

### Distributed Mode

```bash
# Terminal 1: Start server
python scripts/start_server.py --port 8080 --rounds 5

# Terminal 2+: Start clients
python scripts/start_client.py --client-id client_1 --server localhost:8080
```

### Memory Optimizations

- **LoRA Rank**: 8 (~0.5% trainable parameters)
- **4-bit Quantization**: NF4 with double quantization
- **Gradient Checkpointing**: Reduces activation memory
- **Batch Size**: 1 with gradient accumulation (8 steps)
- **FP16 Training**: Half-precision for speed

## Testing

```bash
# Run all tests
python -m unittest discover tests -v

# Run specific test file
python -m unittest tests.test_federated -v

# Simple tests (no torch required)
python -m unittest tests.test_simple -v
```

## Configuration

Environment variables (`.env` file):

```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=sarvam:2b-instruct-q4_K_M
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
LOG_LEVEL=INFO
```

## License

MIT License