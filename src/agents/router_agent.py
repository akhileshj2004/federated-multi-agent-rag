"""
Router Agent for language detection.
Detects if the query is in Soliga (Kannada script) or English.
"""

from typing import Optional
import re

from src.agents.base_agent import BaseAgent, AgentState, AgentType
from src.utils.logger import get_logger

logger = get_logger("router_agent")


class RouterAgent(BaseAgent):
    """
    Router Agent that detects the language of incoming queries.
    Routes to appropriate processing based on Soliga or English input.
    """
    
    # Kannada Unicode range (used by Soliga)
    KANNADA_RANGE = (0x0C80, 0x0CFF)
    
    # Common English words for detection
    ENGLISH_WORDS = {
        "the", "is", "are", "was", "were", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should",
        "what", "where", "when", "why", "how", "who", "which",
        "hello", "hi", "please", "thank", "help", "tell", "me",
        "translate", "mean", "say", "forest", "honey", "tradition",
    }
    
    def __init__(self, agent_id: str = "router"):
        """Initialize the Router Agent."""
        super().__init__(
            agent_id=agent_id,
            agent_type=AgentType.ROUTER,
            description="Detects input language (Soliga or English)",
        )
    
    def process(self, state: AgentState) -> AgentState:
        """
        Process the query and detect its language.
        
        Args:
            state: Current agent state with query
        
        Returns:
            Updated state with source_language set
        """
        query = state.query.strip()
        
        if not query:
            self.log("Empty query received", "warning")
            state.source_language = "unknown"
            return state
        
        # Detect language
        language = self._detect_language(query)
        state.source_language = language
        
        # Add metadata
        state.metadata["language_detection"] = {
            "detected": language,
            "confidence": self._get_confidence(query, language),
            "kannada_ratio": self._get_kannada_ratio(query),
        }
        
        self.log(f"Detected language: {language}")
        
        return state
    
    def _detect_language(self, text: str) -> str:
        """
        Detect if text is Soliga (Kannada script) or English.
        
        Args:
            text: Text to analyze
        
        Returns:
            'soliga', 'english', or 'mixed'
        """
        kannada_ratio = self._get_kannada_ratio(text)
        
        # Pure Kannada script (Soliga)
        if kannada_ratio > 0.5:
            return "soliga"
        
        # Check for English words
        words = set(text.lower().split())
        english_word_count = len(words & self.ENGLISH_WORDS)
        
        # Mostly Latin characters with English words
        if kannada_ratio < 0.1 and english_word_count > 0:
            return "english"
        
        # Latin characters but no clear English markers
        if kannada_ratio < 0.1:
            return "english"  # Default to English for Latin script
        
        # Mixed content
        if 0.1 <= kannada_ratio <= 0.5:
            return "mixed"
        
        return "unknown"
    
    def _get_kannada_ratio(self, text: str) -> float:
        """
        Calculate the ratio of Kannada characters in text.
        
        Args:
            text: Text to analyze
        
        Returns:
            Ratio of Kannada characters (0.0 to 1.0)
        """
        if not text:
            return 0.0
        
        # Count Kannada characters
        kannada_count = sum(
            1 for char in text
            if self.KANNADA_RANGE[0] <= ord(char) <= self.KANNADA_RANGE[1]
        )
        
        # Count all non-whitespace characters
        total_chars = sum(1 for char in text if not char.isspace())
        
        if total_chars == 0:
            return 0.0
        
        return kannada_count / total_chars
    
    def _get_confidence(self, text: str, detected_language: str) -> float:
        """
        Calculate confidence score for language detection.
        
        Args:
            text: Original text
            detected_language: Detected language
        
        Returns:
            Confidence score (0.0 to 1.0)
        """
        kannada_ratio = self._get_kannada_ratio(text)
        
        if detected_language == "soliga":
            return min(1.0, kannada_ratio + 0.3)
        elif detected_language == "english":
            return min(1.0, (1 - kannada_ratio) * 0.9)
        elif detected_language == "mixed":
            return 0.5
        else:
            return 0.0
    
    def is_soliga(self, text: str) -> bool:
        """Check if text is primarily in Soliga."""
        return self._detect_language(text) == "soliga"
    
    def is_english(self, text: str) -> bool:
        """Check if text is primarily in English."""
        return self._detect_language(text) == "english"


# Factory function
def create_router_agent() -> RouterAgent:
    """Create a new Router Agent instance."""
    return RouterAgent()
