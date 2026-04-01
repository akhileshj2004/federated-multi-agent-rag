"""
Simple integration tests that don't require PyTorch.
Tests basic component functionality.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestLanguageDetection(unittest.TestCase):
    """Test language detection without full agent imports."""
    
    def test_kannada_script_detection(self):
        """Test Kannada Unicode range detection."""
        KANNADA_RANGE = (0x0C80, 0x0CFF)
        
        def get_kannada_ratio(text):
            if not text:
                return 0.0
            kannada_count = sum(
                1 for char in text
                if KANNADA_RANGE[0] <= ord(char) <= KANNADA_RANGE[1]
            )
            total_chars = sum(1 for char in text if not char.isspace())
            return kannada_count / total_chars if total_chars > 0 else 0.0
        
        # Test Kannada text
        kannada = "ನಮಸ್ಕಾರ"
        self.assertGreater(get_kannada_ratio(kannada), 0.5)
        
        # Test English text
        english = "Hello world"
        self.assertEqual(get_kannada_ratio(english), 0.0)
    
    def test_mixed_text(self):
        """Test mixed language detection."""
        KANNADA_RANGE = (0x0C80, 0x0CFF)
        
        def detect_language(text):
            if not text:
                return "unknown"
            kannada_count = sum(
                1 for char in text
                if KANNADA_RANGE[0] <= ord(char) <= KANNADA_RANGE[1]
            )
            total_chars = sum(1 for char in text if not char.isspace())
            ratio = kannada_count / total_chars if total_chars else 0
            
            if ratio > 0.5:
                return "soliga"
            elif ratio < 0.1:
                return "english"
            else:
                return "mixed"
        
        self.assertEqual(detect_language("Hello world"), "english")
        self.assertEqual(detect_language("ನಮಸ್ಕಾರ"), "soliga")


class TestConfigImports(unittest.TestCase):
    """Test configuration module imports."""
    
    def test_settings_import(self):
        """Test settings can be imported."""
        from src.config.settings import get_settings
        settings = get_settings()
        self.assertIsNotNone(settings)
        self.assertTrue(hasattr(settings, 'OLLAMA_MODEL'))
    
    def test_federated_config_import(self):
        """Test federated config can be imported."""
        from src.config.federated_config import (
            get_federated_config,
            LoRAConfig,
            QuantizationConfig,
        )
        config = get_federated_config()
        self.assertIsNotNone(config)
        self.assertIsNotNone(config.lora)
        self.assertEqual(config.lora.r, 8)


class TestAggregators(unittest.TestCase):
    """Test aggregation functions (numpy only)."""
    
    def test_fedavg_math(self):
        """Test FedAvg math manually."""
        import numpy as np
        
        # Two clients with equal samples
        w1 = [np.array([1.0, 2.0]), np.array([3.0])]
        w2 = [np.array([5.0, 6.0]), np.array([7.0])]
        samples = [10, 10]
        total = sum(samples)
        
        # FedAvg: weighted average
        result = []
        for i in range(len(w1)):
            avg = (w1[i] * samples[0] + w2[i] * samples[1]) / total
            result.append(avg)
        
        np.testing.assert_array_almost_equal(result[0], [3.0, 4.0])
        np.testing.assert_array_almost_equal(result[1], [5.0])


class TestParallelData(unittest.TestCase):
    """Test parallel data file handling."""
    
    def test_data_files_exist(self):
        """Check if sample data files exist."""
        data_dir = project_root / "data" / "raw"
        
        if data_dir.exists():
            soliga_file = data_dir / "text_train.soliga"
            english_file = data_dir / "text_train.eng"
            
            if soliga_file.exists() and english_file.exists():
                with open(soliga_file, 'r', encoding='utf-8') as f:
                    soliga_lines = [l.strip() for l in f if l.strip()]
                with open(english_file, 'r', encoding='utf-8') as f:
                    english_lines = [l.strip() for l in f if l.strip()]
                
                self.assertEqual(len(soliga_lines), len(english_lines))
                self.assertGreater(len(soliga_lines), 0)


class TestAPISchemas(unittest.TestCase):
    """Test API schema definitions."""
    
    def test_query_request(self):
        """Test QueryRequest schema."""
        from src.api.schemas import QueryRequest
        
        req = QueryRequest(query="test query", top_k=5)
        self.assertEqual(req.query, "test query")
        self.assertEqual(req.top_k, 5)
    
    def test_ingest_request(self):
        """Test IngestRequest schema."""
        from src.api.schemas import IngestRequest
        
        req = IngestRequest(
            soliga_texts=["text1", "text2"],
            english_texts=["trans1", "trans2"],
        )
        self.assertEqual(len(req.soliga_texts), 2)
        self.assertEqual(len(req.english_texts), 2)


if __name__ == '__main__':
    unittest.main()
