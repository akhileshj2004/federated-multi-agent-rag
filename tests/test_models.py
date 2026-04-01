"""
Tests for Model components.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.fine_tuner import TrainingExample, ParallelTextDataset


class TestTrainingExample(unittest.TestCase):
    """Tests for TrainingExample dataclass."""
    
    def test_basic_creation(self):
        """Test creating a training example."""
        example = TrainingExample(
            input_text="ನಮಸ್ಕಾರ",
            target_text="Hello",
        )
        self.assertEqual(example.input_text, "ನಮಸ್ಕಾರ")
        self.assertEqual(example.target_text, "Hello")
        self.assertIsNone(example.metadata)
    
    def test_with_metadata(self):
        """Test creating example with metadata."""
        example = TrainingExample(
            input_text="test",
            target_text="test",
            metadata={"source": "test_file"},
        )
        self.assertEqual(example.metadata["source"], "test_file")


class TestSarvamLLM(unittest.TestCase):
    """Tests for SarvamLLM wrapper."""
    
    @patch('src.models.sarvam_wrapper.requests.post')
    def test_generate(self, mock_post):
        """Test text generation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Generated text"}
        mock_post.return_value = mock_response
        
        from src.models.sarvam_wrapper import SarvamLLM
        
        llm = SarvamLLM()
        result = llm.generate("Test prompt")
        
        self.assertEqual(result, "Generated text")
    
    @patch('src.models.sarvam_wrapper.requests.post')
    def test_generate_with_system_prompt(self, mock_post):
        """Test generation with system prompt."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Response"}
        mock_post.return_value = mock_response
        
        from src.models.sarvam_wrapper import SarvamLLM
        
        llm = SarvamLLM()
        result = llm.generate("Query", system_prompt="You are a translator")
        
        self.assertIsNotNone(result)


class TestLoRAFineTuner(unittest.TestCase):
    """Tests for LoRA fine-tuner (unit tests without model loading)."""
    
    def test_config_initialization(self):
        """Test fine-tuner initializes with config."""
        from src.models.fine_tuner import LoRAFineTuner
        
        tuner = LoRAFineTuner(model_name="test-model")
        
        self.assertEqual(tuner.model_name, "test-model")
        self.assertIsNone(tuner.model)
        self.assertIsNone(tuner.peft_model)
    
    def test_create_dataset_structure(self):
        """Test dataset creation (without tokenizer)."""
        # Test TrainingExample creation for dataset
        examples = [
            TrainingExample(input_text="soliga1", target_text="english1"),
            TrainingExample(input_text="soliga2", target_text="english2"),
        ]
        
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0].input_text, "soliga1")


if __name__ == '__main__':
    unittest.main()