"""
Sarvam LLM Wrapper using Ollama.
Provides interface to Sarvam 2B model for text generation.
Optimized for GTX 1650 (4GB VRAM) using quantized model.
"""

import json
from typing import Optional, Dict, Any, Generator
import requests

from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("sarvam_llm")


class SarvamLLM:
    """
    Wrapper for Sarvam 2B LLM via Ollama.
    Uses quantized model (q4_K_M) for 4GB VRAM compatibility.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = None,
    ):
        """
        Initialize the Sarvam LLM wrapper.
        
        Args:
            model_name: Ollama model name (e.g., sarvam:2b-instruct-q4_K_M)
            base_url: Ollama API base URL
            timeout: Request timeout in seconds
        """
        settings = get_settings()
        
        self.model_name = model_name or settings.OLLAMA_MODEL
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT
        
        # Ollama API endpoints
        self.generate_url = f"{self.base_url}/api/generate"
        self.chat_url = f"{self.base_url}/api/chat"
        self.tags_url = f"{self.base_url}/api/tags"
        
        logger.info(f"Initialized Sarvam LLM: {self.model_name}")
        logger.info(f"Ollama URL: {self.base_url}")
    
    def is_available(self) -> bool:
        """
        Check if Ollama is running and model is available.
        
        Returns:
            True if model is available
        """
        try:
            response = requests.get(self.tags_url, timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                
                # Check if our model is available
                for name in model_names:
                    if self.model_name in name or name in self.model_name:
                        return True
                
                logger.warning(f"Model {self.model_name} not found. Available: {model_names}")
                return False
            return False
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama. Is it running?")
            return False
        except Exception as e:
            logger.error(f"Error checking Ollama: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: Optional[list] = None,
    ) -> str:
        """
        Generate text using the Sarvam model.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt for context
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-1)
            top_p: Nucleus sampling parameter
            stop: Stop sequences
        
        Returns:
            Generated text
        """
        # Build full prompt with system context
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        }
        
        if stop:
            payload["options"]["stop"] = stop
        
        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out")
            raise TimeoutError("LLM generation timed out")
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama")
            raise ConnectionError("Cannot connect to Ollama. Is it running?")
        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise
    
    def chat(
        self,
        messages: list,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> str:
        """
        Chat completion using conversation history.
        
        Args:
            messages: List of message dicts [{"role": "user/assistant", "content": "..."}]
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Assistant response
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        
        try:
            response = requests.post(
                self.chat_url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            
            result = response.json()
            return result.get("message", {}).get("content", "")
            
        except Exception as e:
            logger.error(f"Chat error: {e}")
            raise
    
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> Generator[str, None, None]:
        """
        Stream text generation for real-time output.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            max_tokens: Maximum tokens
            temperature: Sampling temperature
        
        Yields:
            Generated text chunks
        """
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        
        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                stream=True,
                timeout=self.timeout,
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "response" in data:
                        yield data["response"]
                    if data.get("done", False):
                        break
                        
        except Exception as e:
            logger.error(f"Stream generation error: {e}")
            raise


# Singleton instance
_sarvam_llm: Optional[SarvamLLM] = None


def get_sarvam_llm() -> SarvamLLM:
    """
    Get or create the global Sarvam LLM instance.
    
    Returns:
        SarvamLLM instance
    """
    global _sarvam_llm
    
    if _sarvam_llm is None:
        _sarvam_llm = SarvamLLM()
    
    return _sarvam_llm


# Backward compatibility alias
SarvamWrapper = SarvamLLM