"""
Audio Agent for capturing and transcribing Soliga speech.
Uses SpeechRecognition library to convert audio to text.
"""

import sys
from typing import Optional, Callable
from pathlib import Path
import time

from src.agents.base_agent import BaseAgent, AgentState, AgentType
from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("audio_agent")


class AudioAgent(BaseAgent):
    """
    Audio Agent for capturing and transcribing speech.
    Supports live microphone input and audio file processing.
    
    Features:
    - Live audio capture from microphone
    - Audio file transcription
    - Language hint for better recognition of Kannada/Soliga
    """
    
    def __init__(
        self,
        agent_id: str = "audio",
        language: str = None,
        energy_threshold: int = 300,
        pause_threshold: float = 0.8,
    ):
        """
        Initialize the Audio Agent.
        
        Args:
            agent_id: Unique identifier
            language: Language code for recognition (e.g., "kn" for Kannada)
            energy_threshold: Minimum audio energy for detection
            pause_threshold: Seconds of silence before phrase end
        """
        super().__init__(
            agent_id=agent_id,
            agent_type=AgentType.AUDIO,
            description="Captures and transcribes Soliga/Kannada speech",
        )
        
        settings = get_settings()
        
        self.language = language or settings.AUDIO_LANGUAGE
        self.energy_threshold = energy_threshold
        self.pause_threshold = pause_threshold
        
        self._recognizer = None
        self._microphone = None
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy initialization of speech recognition."""
        if not self._initialized:
            try:
                import speech_recognition as sr
                
                self._recognizer = sr.Recognizer()
                self._recognizer.energy_threshold = self.energy_threshold
                self._recognizer.pause_threshold = self.pause_threshold
                
                self._initialized = True
                logger.info("Speech recognition initialized")
                
            except ImportError:
                logger.error("SpeechRecognition not installed. Run: pip install SpeechRecognition")
                raise ImportError("SpeechRecognition library required")
    
    def process(self, state: AgentState) -> AgentState:
        """
        Process audio input and add transcribed text to state.
        
        Note: This method expects audio_text to already be set
        (e.g., from capture_audio or transcribe_file).
        
        Args:
            state: Current agent state
        
        Returns:
            Updated state
        """
        # If audio_text is already set, use it as query
        if state.audio_text and not state.query:
            state.query = state.audio_text
            self.log(f"Using audio transcription as query")
        
        return state
    
    def capture_audio(
        self,
        timeout: int = 10,
        phrase_time_limit: int = 30,
    ) -> Optional[str]:
        """
        Capture audio from microphone and transcribe.
        
        Args:
            timeout: Seconds to wait for phrase start
            phrase_time_limit: Maximum phrase length in seconds
        
        Returns:
            Transcribed text or None
        """
        self._ensure_initialized()
        
        import speech_recognition as sr
        
        try:
            with sr.Microphone() as source:
                self.log("Adjusting for ambient noise...")
                self._recognizer.adjust_for_ambient_noise(source, duration=1)
                
                self.log("Listening... (speak now)")
                audio = self._recognizer.listen(
                    source,
                    timeout=timeout,
                    phrase_time_limit=phrase_time_limit,
                )
                
                self.log("Processing audio...")
                return self._transcribe_audio(audio)
                
        except sr.WaitTimeoutError:
            self.log("No speech detected (timeout)", "warning")
            return None
        except Exception as e:
            self.log(f"Audio capture error: {e}", "error")
            return None
    
    def transcribe_file(self, audio_path: str) -> Optional[str]:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to audio file (WAV, FLAC, AIFF)
        
        Returns:
            Transcribed text or None
        """
        self._ensure_initialized()
        
        import speech_recognition as sr
        
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            self.log(f"Audio file not found: {audio_path}", "error")
            return None
        
        try:
            with sr.AudioFile(str(audio_path)) as source:
                audio = self._recognizer.record(source)
                return self._transcribe_audio(audio)
                
        except Exception as e:
            self.log(f"File transcription error: {e}", "error")
            return None
    
    def _transcribe_audio(self, audio) -> Optional[str]:
        """
        Transcribe audio data using Google Speech Recognition.
        
        Args:
            audio: SpeechRecognition AudioData object
        
        Returns:
            Transcribed text or None
        """
        import speech_recognition as sr
        
        # Try Google Speech Recognition (free, no API key needed)
        try:
            # Try with Kannada language code for better Soliga recognition
            text = self._recognizer.recognize_google(
                audio,
                language=self.language,
            )
            self.log(f"Transcribed: {text[:50]}...")
            return text
            
        except sr.UnknownValueError:
            self.log("Speech not understood", "warning")
            return None
        except sr.RequestError as e:
            self.log(f"Speech recognition service error: {e}", "error")
            return None
    
    def listen_continuous(
        self,
        callback: Callable[[str], None],
        stop_phrase: str = "stop listening",
    ) -> None:
        """
        Continuously listen and process speech.
        
        Args:
            callback: Function to call with transcribed text
            stop_phrase: Phrase to stop listening
        """
        self._ensure_initialized()
        
        import speech_recognition as sr
        
        self.log("Starting continuous listening...")
        self.log(f"Say '{stop_phrase}' to stop")
        
        with sr.Microphone() as source:
            self._recognizer.adjust_for_ambient_noise(source, duration=1)
            
            while True:
                try:
                    self.log("Listening...")
                    audio = self._recognizer.listen(source, phrase_time_limit=10)
                    
                    text = self._transcribe_audio(audio)
                    
                    if text:
                        # Check for stop phrase
                        if stop_phrase.lower() in text.lower():
                            self.log("Stop phrase detected, ending")
                            break
                        
                        # Call the callback with transcribed text
                        callback(text)
                        
                except sr.WaitTimeoutError:
                    continue
                except KeyboardInterrupt:
                    self.log("Interrupted by user")
                    break
                except Exception as e:
                    self.log(f"Error in continuous listening: {e}", "error")
                    time.sleep(1)


def create_audio_agent(**kwargs) -> AudioAgent:
    """Create a new Audio Agent instance."""
    return AudioAgent(**kwargs)


# Standalone functions for quick use
def capture_speech(language: str = "kn") -> Optional[str]:
    """
    Quick function to capture and transcribe speech.
    
    Args:
        language: Language code
    
    Returns:
        Transcribed text or None
    """
    agent = AudioAgent(language=language)
    return agent.capture_audio()


def transcribe_audio_file(file_path: str, language: str = "kn") -> Optional[str]:
    """
    Quick function to transcribe an audio file.
    
    Args:
        file_path: Path to audio file
        language: Language code
    
    Returns:
        Transcribed text or None
    """
    agent = AudioAgent(language=language)
    return agent.transcribe_file(file_path)


if __name__ == "__main__":
    # Test audio capture
    print("Audio Agent Test")
    print("=" * 40)
    
    agent = AudioAgent()
    
    print("\nSpeak something in Soliga/Kannada...")
    text = agent.capture_audio(timeout=5)
    
    if text:
        print(f"\nTranscribed: {text}")
    else:
        print("\nNo speech detected or error occurred")
