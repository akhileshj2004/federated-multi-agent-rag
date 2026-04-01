"""
Refinement Agent (Generation Agent) for generating culturally accurate responses.
Uses Sarvam LLM via Ollama to generate empathetic, contextual responses.
"""

from typing import Optional

from src.agents.base_agent import BaseAgent, AgentState, AgentType
from src.models.sarvam_wrapper import SarvamLLM, get_sarvam_llm
from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("refinement_agent")


class RefinementAgent(BaseAgent):
    """
    Refinement Agent that generates culturally accurate responses.
    Uses Sarvam 2B LLM via Ollama to:
    - Translate between Soliga and English
    - Generate empathetic responses
    - Preserve cultural context
    """
    
    # System prompts for different scenarios
    SYSTEM_PROMPTS = {
        "soliga_to_english": """You are a helpful assistant specializing in Soliga-English translation.
Soliga is a tribal language spoken by the Soliga people of Karnataka, India.
Use the provided parallel text examples to help translate and respond.
Be culturally sensitive and accurate in your translations.
Preserve the meaning and cultural context of the original text.""",
        
        "english_to_soliga": """You are a helpful assistant specializing in English-Soliga translation.
Soliga is a tribal language spoken by the Soliga people of Karnataka, India.
Use the provided parallel text examples to help translate and respond.
Be culturally sensitive and respect the Soliga traditions and way of life.""",
        
        "general": """You are a helpful assistant with knowledge of Soliga culture and language.
The Soliga are a tribal community living in the forests of Karnataka, India.
They have a rich cultural heritage centered around nature, forests, and traditional practices.
Be empathetic, culturally aware, and helpful in your responses.""",
    }
    
    def __init__(
        self,
        agent_id: str = "refinement",
        llm: Optional[SarvamLLM] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ):
        """
        Initialize the Refinement Agent.
        
        Args:
            agent_id: Unique identifier
            llm: Sarvam LLM instance
            max_tokens: Maximum tokens to generate
            temperature: Generation temperature
        """
        super().__init__(
            agent_id=agent_id,
            agent_type=AgentType.REFINEMENT,
            description="Generates culturally accurate responses using Sarvam LLM",
        )
        
        self.llm = llm
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy initialization of LLM."""
        if not self._initialized:
            if self.llm is None:
                try:
                    self.llm = get_sarvam_llm()
                    self._initialized = True
                except Exception as e:
                    logger.error(f"Failed to initialize LLM: {e}")
                    raise
            else:
                self._initialized = True
    
    def process(self, state: AgentState) -> AgentState:
        """
        Generate a response using the LLM with RAG context.
        
        Args:
            state: Current agent state with query and context
        
        Returns:
            Updated state with response
        """
        self._ensure_initialized()
        
        query = state.query.strip()
        context = state.formatted_context
        source_language = state.source_language
        
        if not query:
            self.log("Empty query, skipping generation", "warning")
            return state
        
        try:
            # Select appropriate system prompt
            if source_language == "soliga":
                system_prompt = self.SYSTEM_PROMPTS["soliga_to_english"]
            elif source_language == "english":
                system_prompt = self.SYSTEM_PROMPTS["english_to_soliga"]
            else:
                system_prompt = self.SYSTEM_PROMPTS["general"]
            
            # Build the prompt
            prompt = self._build_prompt(
                query=query,
                context=context,
                source_language=source_language,
            )
            
            # Generate response
            response = self.llm.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            
            state.response = response
            
            # Extract translation if applicable
            if source_language in ["soliga", "english"]:
                state.translation = self._extract_translation(response)
            
            # Add metadata
            state.metadata["generation"] = {
                "model": self.llm.model_name,
                "tokens": len(response.split()),
                "source_language": source_language,
            }
            
            self.log(f"Generated response ({len(response)} chars)")
            
        except Exception as e:
            self.log(f"Generation error: {e}", "error")
            state.errors.append({
                "agent": self.agent_id,
                "error": str(e),
            })
            state.response = "I apologize, but I encountered an error generating a response. Please try again."
        
        return state
    
    def _build_prompt(
        self,
        query: str,
        context: str,
        source_language: str,
    ) -> str:
        """
        Build the prompt for the LLM.
        
        Args:
            query: User query
            context: RAG context
            source_language: Detected language
        """
        parts = []
        
        # Add context if available
        if context:
            parts.append(f"Reference materials:\n{context}\n")
        
        # Add task instruction based on language
        if source_language == "soliga":
            parts.append(
                f"The user's query is in Soliga (Kannada script):\n"
                f"{query}\n\n"
                f"Please provide:\n"
                f"1. An English translation of the query\n"
                f"2. A helpful response in English\n"
                f"3. If applicable, the response translated back to Kannada script"
            )
        elif source_language == "english":
            parts.append(
                f"The user's query is in English:\n"
                f"{query}\n\n"
                f"Please provide a helpful response. "
                f"If the user is asking about Soliga language or wants a translation, "
                f"use the reference materials to help."
            )
        else:
            parts.append(
                f"User query:\n{query}\n\n"
                f"Please provide a helpful response."
            )
        
        return "\n".join(parts)
    
    def _extract_translation(self, response: str) -> Optional[str]:
        """
        Extract translation from the response if present.
        
        Args:
            response: LLM response
        
        Returns:
            Extracted translation or None
        """
        # Look for common translation markers
        markers = ["translation:", "translated:", "in english:", "in soliga:"]
        
        response_lower = response.lower()
        for marker in markers:
            if marker in response_lower:
                idx = response_lower.find(marker)
                # Extract text after marker
                remainder = response[idx + len(marker):].strip()
                # Get first line/sentence
                for end_char in ["\n", ".", "!", "?"]:
                    if end_char in remainder:
                        return remainder[:remainder.find(end_char) + 1].strip()
                return remainder
        
        return None


# Alias for backward compatibility
GenerationAgent = RefinementAgent


# Factory function
def create_refinement_agent(**kwargs) -> RefinementAgent:
    """Create a new Refinement Agent instance."""
    return RefinementAgent(**kwargs)