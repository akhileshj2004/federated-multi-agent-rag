"""
Main entry point for the Federated Multi-Agent RAG System.
Provides interactive CLI and API modes for Soliga-English translation.
"""

import sys
from pathlib import Path
from typing import Optional
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import get_settings
from agents.orchestrator_agent import OrchestratorAgent, create_orchestrator
from agents.audio_agent import AudioAgent
from models.sarvam_wrapper import get_sarvam_llm
from utils.logger import setup_logger, get_logger

# Setup logging
settings = get_settings()
setup_logger(log_level=settings.LOG_LEVEL, log_dir=settings.LOGS_DIR)
logger = get_logger("main")


def check_ollama() -> bool:
    """Check if Ollama is running and model is available."""
    try:
        llm = get_sarvam_llm()
        if llm.is_available():
            logger.info(f"Ollama connected: {llm.model_name}")
            return True
        else:
            logger.warning("Ollama model not available")
            return False
    except Exception as e:
        logger.error(f"Ollama check failed: {e}")
        return False


def interactive_mode(use_audio: bool = False):
    """
    Run interactive CLI mode.
    
    Args:
        use_audio: Enable audio input mode
    """
    print("\n" + "=" * 60)
    print("🌿 Soliga-English Multi-Agent RAG System")
    print("=" * 60)
    print("\nType your query in Soliga (Kannada script) or English.")
    print("Commands: 'quit' to exit, 'audio' to toggle audio mode")
    print("-" * 60)
    
    # Check Ollama
    if not check_ollama():
        print("\n⚠️  Warning: Ollama not available. LLM responses will fail.")
        print("   Make sure Ollama is running: ollama serve")
        print("   And model is pulled: ollama pull sarvam:2b-instruct-q4_K_M")
    
    # Initialize orchestrator
    try:
        orchestrator = create_orchestrator()
        logger.info("Orchestrator initialized")
    except Exception as e:
        logger.error(f"Failed to initialize orchestrator: {e}")
        print(f"\n❌ Error initializing system: {e}")
        return
    
    # Audio agent (optional)
    audio_agent = None
    if use_audio:
        try:
            audio_agent = AudioAgent()
            print("\n🎤 Audio mode enabled")
        except ImportError:
            print("\n⚠️  Audio mode not available (install SpeechRecognition)")
            use_audio = False
    
    # Main loop
    while True:
        try:
            print()
            
            # Get input
            if use_audio and audio_agent:
                print("🎤 Listening... (or type your query)")
                query = audio_agent.capture_audio(timeout=5)
                if not query:
                    query = input("You: ").strip()
            else:
                query = input("You: ").strip()
            
            # Handle commands
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye! 🙏")
                break
            
            if query.lower() == 'audio':
                use_audio = not use_audio
                if use_audio and audio_agent is None:
                    try:
                        audio_agent = AudioAgent()
                    except ImportError:
                        print("Audio mode not available")
                        use_audio = False
                        continue
                print(f"Audio mode: {'enabled' if use_audio else 'disabled'}")
                continue
            
            # Process query
            print("\n🔍 Processing...")
            
            result = orchestrator.process(query)
            
            # Display result
            print("\n" + "-" * 40)
            print(f"📝 Language: {result.get('source_language', 'unknown')}")
            
            if result.get('retrieved_contexts'):
                print(f"📚 Found {len(result['retrieved_contexts'])} relevant examples")
            
            print("\n🤖 Response:")
            print(result.get('response', 'No response generated'))
            
            if result.get('translation'):
                print(f"\n🔄 Translation: {result['translation']}")
            
            if result.get('errors'):
                print(f"\n⚠️  Errors: {len(result['errors'])}")
            
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye! 🙏")
            break
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            print(f"\n❌ Error: {e}")


def single_query(query: str) -> str:
    """
    Process a single query and return response.
    
    Args:
        query: Query text
    
    Returns:
        Response text
    """
    orchestrator = create_orchestrator()
    result = orchestrator.process(query)
    return result.get('response', '')


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Soliga-English Multi-Agent RAG System"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Process a single query and exit",
    )
    parser.add_argument(
        "--audio", "-a",
        action="store_true",
        help="Enable audio input mode",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Start FastAPI server",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="API server port (default: 8000)",
    )
    
    args = parser.parse_args()
    
    # Single query mode
    if args.query:
        response = single_query(args.query)
        print(response)
        return
    
    # API server mode
    if args.api:
        try:
            import uvicorn
            from api.routes import app
            print(f"Starting API server on port {args.port}...")
            uvicorn.run(app, host="0.0.0.0", port=args.port)
        except ImportError:
            print("FastAPI/Uvicorn not installed. Run: pip install fastapi uvicorn")
        return
    
    # Interactive mode (default)
    interactive_mode(use_audio=args.audio)


if __name__ == "__main__":
    main()