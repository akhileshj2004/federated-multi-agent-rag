"""
Setup script for Federated Multi-Agent RAG System
Run this script first to initialize the environment and download required models.
"""

import os
import subprocess
import sys
from pathlib import Path


def create_directories():
    """Create all necessary directories for the project."""
    directories = [
        "data/raw",
        "data/processed",
        "models/checkpoints",
        "chroma_db",
        "logs",
        "src/config",
        "src/agents",
        "src/rag",
        "src/federated",
        "src/models",
        "src/data",
        "src/utils",
        "src/api",
        "tests",
        "scripts",
    ]
    
    base_path = Path(__file__).parent
    
    for dir_path in directories:
        full_path = base_path / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        
        # Create __init__.py for Python packages
        if dir_path.startswith("src/") or dir_path == "tests":
            init_file = full_path / "__init__.py"
            if not init_file.exists():
                init_file.touch()
    
    print("✅ Directories created successfully!")


def install_dependencies():
    """Install Python dependencies from requirements.txt."""
    print("📦 Installing Python dependencies...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
    ])
    print("✅ Dependencies installed successfully!")


def setup_ollama():
    """Check and setup Ollama with Sarvam model."""
    print("🦙 Setting up Ollama...")
    
    try:
        # Check if Ollama is installed
        result = subprocess.run(
            ["ollama", "--version"],
            capture_output=True,
            text=True
        )
        print(f"Ollama version: {result.stdout.strip()}")
        
        # Pull the Sarvam model
        print("📥 Pulling Sarvam 2B model (this may take a while)...")
        subprocess.run(
            ["ollama", "pull", "sarvam:2b-instruct-q4_K_M"],
            check=True
        )
        print("✅ Sarvam model downloaded successfully!")
        
    except FileNotFoundError:
        print("❌ Ollama not found! Please install Ollama first:")
        print("   Download from: https://ollama.ai/download")
        return False
    except subprocess.CalledProcessError as e:
        print(f"❌ Error setting up Ollama: {e}")
        return False
    
    return True


def download_embedding_model():
    """Download the sentence-transformers embedding model."""
    print("🔤 Downloading embedding model...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        model = SentenceTransformer(model_name)
        
        # Save locally for faster loading
        model_path = Path("models/embeddings")
        model_path.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path / "all-MiniLM-L6-v2"))
        
        print("✅ Embedding model downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading embedding model: {e}")
        return False


def create_sample_data():
    """Create sample Soliga-English parallel data for testing."""
    print("📝 Creating sample parallel data...")
    
    # Sample Soliga-English parallel sentences
    # Note: These are placeholder examples - replace with actual Soliga text
    soliga_samples = [
        "ನಾನು ಕಾಡಿನಲ್ಲಿ ವಾಸಿಸುತ್ತೇನೆ",
        "ಜೇನು ಸಂಗ್ರಹಣೆ ನಮ್ಮ ಸಂಪ್ರದಾಯ",
        "ಬಿಳಿಗಿರಿ ರಂಗನಾಥ ನಮ್ಮ ದೇವರು",
        "ಕಾಡು ನಮಗೆ ಆಹಾರ ನೀಡುತ್ತದೆ",
        "ನಾವು ಪ್ರಕೃತಿಯನ್ನು ಪ್ರೀತಿಸುತ್ತೇವೆ",
        "ಮಳೆಗಾಲದಲ್ಲಿ ಕಾಡು ಹಸಿರಾಗಿರುತ್ತದೆ",
        "ನಮ್ಮ ಹಿರಿಯರು ಬುದ್ಧಿವಂತರು",
        "ಗಿಡಮೂಲಿಕೆಗಳು ಔಷಧಿಗಾಗಿ ಬಳಸಲಾಗುತ್ತದೆ",
        "ಆನೆಗಳು ಕಾಡಿನಲ್ಲಿ ಓಡಾಡುತ್ತವೆ",
        "ನಾವು ಒಟ್ಟಿಗೆ ಹಬ್ಬಗಳನ್ನು ಆಚರಿಸುತ್ತೇವೆ",
    ]
    
    english_samples = [
        "I live in the forest",
        "Honey collection is our tradition",
        "Biligiri Ranganatha is our God",
        "The forest provides us food",
        "We love nature",
        "The forest is green during monsoon",
        "Our elders are wise",
        "Herbs are used for medicine",
        "Elephants roam in the forest",
        "We celebrate festivals together",
    ]
    
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Write Soliga text
    with open(data_dir / "text_train.soliga", "w", encoding="utf-8") as f:
        for line in soliga_samples:
            f.write(line + "\n")
    
    # Write English text
    with open(data_dir / "text_train.eng", "w", encoding="utf-8") as f:
        for line in english_samples:
            f.write(line + "\n")
    
    print(f"✅ Sample data created with {len(soliga_samples)} parallel sentences!")
    return True


def verify_gpu():
    """Verify GPU availability and VRAM."""
    print("🎮 Checking GPU...")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            vram_free = torch.cuda.memory_reserved(0) / (1024**3)
            
            print(f"   GPU: {gpu_name}")
            print(f"   Total VRAM: {vram_total:.2f} GB")
            print(f"   Available VRAM: {vram_total - vram_free:.2f} GB")
            
            if vram_total < 4:
                print("⚠️  Warning: Less than 4GB VRAM detected. Performance may be limited.")
            
            return True
        else:
            print("⚠️  No CUDA GPU detected. Running on CPU only.")
            return False
            
    except ImportError:
        print("⚠️  PyTorch not installed yet. GPU check skipped.")
        return False


def main():
    """Main setup function."""
    print("=" * 60)
    print("🚀 Federated Multi-Agent RAG System Setup")
    print("=" * 60)
    print()
    
    # Step 1: Create directories
    print("Step 1/6: Creating directories...")
    create_directories()
    print()
    
    # Step 2: Install dependencies
    print("Step 2/6: Installing dependencies...")
    install_dependencies()
    print()
    
    # Step 3: Verify GPU
    print("Step 3/6: Verifying GPU...")
    verify_gpu()
    print()
    
    # Step 4: Setup Ollama
    print("Step 4/6: Setting up Ollama...")
    setup_ollama()
    print()
    
    # Step 5: Download embedding model
    print("Step 5/6: Downloading embedding model...")
    download_embedding_model()
    print()
    
    # Step 6: Create sample data
    print("Step 6/6: Creating sample data...")
    create_sample_data()
    print()
    
    print("=" * 60)
    print("✅ Setup completed successfully!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. Run: python src/ingest.py  (to ingest data into ChromaDB)")
    print("2. Run: python src/main.py    (to start the system)")
    print()


if __name__ == "__main__":
    main()
