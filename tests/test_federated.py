"""
Tests for Federated Learning components.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.federated.aggregator import (
    FedAvgAggregator,
    FedProxAggregator,
    WeightedMedianAggregator,
    LoRAWeightAggregator,
)
from src.federated.privacy import (
    GradientClipper,
    GaussianNoiseGenerator,
    DifferentialPrivacyManager,
    DPConfig,
)


class TestFedAvgAggregator(unittest.TestCase):
    """Tests for FedAvg aggregation."""
    
    def setUp(self):
        self.aggregator = FedAvgAggregator()
    
    def test_simple_aggregation(self):
        """Test simple weight aggregation."""
        weights = [
            [np.array([1.0, 2.0]), np.array([3.0, 4.0])],
            [np.array([5.0, 6.0]), np.array([7.0, 8.0])],
        ]
        sample_counts = [10, 10]  # Equal samples
        
        result = self.aggregator.aggregate(weights, sample_counts)
        
        np.testing.assert_array_almost_equal(result[0], [3.0, 4.0])
        np.testing.assert_array_almost_equal(result[1], [5.0, 6.0])
    
    def test_weighted_aggregation(self):
        """Test weighted aggregation based on sample counts."""
        weights = [
            [np.array([0.0, 0.0])],
            [np.array([10.0, 10.0])],
        ]
        sample_counts = [10, 90]  # 10% vs 90%
        
        result = self.aggregator.aggregate(weights, sample_counts)
        
        # Should be weighted: 0.1 * 0 + 0.9 * 10 = 9.0
        np.testing.assert_array_almost_equal(result[0], [9.0, 9.0])
    
    def test_empty_weights_error(self):
        """Test error on empty weights."""
        with self.assertRaises(ValueError):
            self.aggregator.aggregate([], [])


class TestWeightedMedianAggregator(unittest.TestCase):
    """Tests for median aggregation."""
    
    def setUp(self):
        self.aggregator = WeightedMedianAggregator()
    
    def test_median_aggregation(self):
        """Test median aggregation."""
        weights = [
            [np.array([1.0, 1.0])],
            [np.array([2.0, 2.0])],
            [np.array([100.0, 100.0])],  # Outlier
        ]
        sample_counts = [10, 10, 10]
        
        result = self.aggregator.aggregate(weights, sample_counts)
        
        # Median should be 2.0, robust to outlier
        np.testing.assert_array_almost_equal(result[0], [2.0, 2.0])


class TestGradientClipper(unittest.TestCase):
    """Tests for gradient clipping."""
    
    def test_no_clipping_needed(self):
        """Test when gradients are within norm."""
        clipper = GradientClipper(max_norm=10.0)
        gradients = [np.array([1.0, 1.0])]  # Norm = sqrt(2) < 10
        
        clipped = clipper.clip_gradients(gradients)
        
        np.testing.assert_array_almost_equal(clipped[0], gradients[0])
        self.assertEqual(clipper.get_clipping_ratio(), 0.0)
    
    def test_clipping_applied(self):
        """Test when clipping is needed."""
        clipper = GradientClipper(max_norm=1.0)
        gradients = [np.array([3.0, 4.0])]  # Norm = 5 > 1
        
        clipped = clipper.clip_gradients(gradients)
        
        # Check norm is now 1.0
        clipped_norm = np.sqrt(np.sum(clipped[0] ** 2))
        self.assertAlmostEqual(clipped_norm, 1.0, places=5)
        self.assertEqual(clipper.get_clipping_ratio(), 1.0)


class TestGaussianNoiseGenerator(unittest.TestCase):
    """Tests for Gaussian noise."""
    
    def test_noise_addition(self):
        """Test that noise is added."""
        generator = GaussianNoiseGenerator(noise_multiplier=0.1)
        gradients = [np.zeros((10,))]
        
        noisy = generator.add_noise(gradients, num_samples=100)
        
        # Should have added noise, so not all zeros
        self.assertFalse(np.allclose(noisy[0], 0.0))


class TestLoRAWeightAggregator(unittest.TestCase):
    """Tests for LoRA weight aggregator."""
    
    def setUp(self):
        self.aggregator = LoRAWeightAggregator(strategy="fedavg")
    
    def test_dict_aggregation(self):
        """Test aggregating weight dictionaries."""
        client_weights = [
            {"lora_A": np.array([1.0, 2.0]), "lora_B": np.array([3.0])},
            {"lora_A": np.array([3.0, 4.0]), "lora_B": np.array([5.0])},
        ]
        sample_counts = [10, 10]
        
        result = self.aggregator.aggregate_lora_weights(client_weights, sample_counts)
        
        self.assertIn("lora_A", result)
        self.assertIn("lora_B", result)
        np.testing.assert_array_almost_equal(result["lora_A"], [2.0, 3.0])


if __name__ == '__main__':
    unittest.main()