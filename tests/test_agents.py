"""
Tests for Multi-Agent System components.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agents.base_agent import AgentType, AgentState
from src.agents.router_agent import RouterAgent
from src.agents.ranking_agent import RankingAgent


class TestRouterAgent(unittest.TestCase):
    """Tests for RouterAgent."""
    
    def setUp(self):
        self.router = RouterAgent()
    
    def test_detect_kannada_script(self):
        """Test Kannada/Soliga script detection."""
        kannada_text = "ನಮಸ್ಕಾರ"
        result = self.router._detect_language(kannada_text)
        self.assertEqual(result, "soliga")
    
    def test_detect_english(self):
        """Test English detection."""
        english_text = "Hello, how are you?"
        result = self.router._detect_language(english_text)
        self.assertEqual(result, "english")
    
    def test_is_soliga_helper(self):
        """Test is_soliga helper method."""
        self.assertTrue(self.router.is_soliga("ನಮಸ್ಕಾರ"))
        self.assertFalse(self.router.is_soliga("Hello"))
    
    def test_is_english_helper(self):
        """Test is_english helper method."""
        self.assertTrue(self.router.is_english("Hello world"))
        self.assertFalse(self.router.is_english("ನಮಸ್ಕಾರ"))


class TestRankingAgent(unittest.TestCase):
    """Tests for RankingAgent."""
    
    def setUp(self):
        self.ranker = RankingAgent()
    
    def test_rank_contexts(self):
        """Test context ranking."""
        contexts = [
            {"text": "Context about forests", "score": 0.7},
            {"text": "Context about mountains", "score": 0.9},
            {"text": "Context about rivers", "score": 0.5},
        ]
        ranked = self.ranker.rank(contexts, query="mountains")
        self.assertEqual(len(ranked), len(contexts))
    
    def test_empty_contexts(self):
        """Test handling empty context list."""
        ranked = self.ranker.rank([], query="test")
        self.assertEqual(len(ranked), 0)


class TestAgentState(unittest.TestCase):
    """Tests for AgentState."""
    
    def test_state_initialization(self):
        """Test state initialization."""
        state = AgentState(
            query="test query",
            input_type="text",
        )
        self.assertEqual(state.query, "test query")
        self.assertEqual(state.input_type, "text")
        self.assertIsNone(state.response)
    
    def test_state_with_contexts(self):
        """Test state with contexts."""
        state = AgentState(
            query="test",
            contexts=[{"text": "context1"}],
        )
        self.assertEqual(len(state.contexts), 1)


if __name__ == '__main__':
    unittest.main()