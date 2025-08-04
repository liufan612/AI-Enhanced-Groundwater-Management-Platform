"""
Test suite for the AI-Enhanced Groundwater Management Platform.
"""

import sys
import os
import unittest
import numpy as np
import torch
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import ConcentrationTransformer, build_spatiotemporal_graph
from src.losses.imbalanced_losses import ImbalancedRegressionLoss, CombinedConcLoss
from src.metrics.imbalanced_metrics import compute_imbalanced_metrics
from src.models.blitz_conc_gnn import BlitzConcGNN


class TestConcentrationTransformer(unittest.TestCase):
    """Test concentration data transformation."""
    
    def setUp(self):
        """Setup test data."""
        np.random.seed(42)
        # Create imbalanced concentration data
        self.data = np.concatenate([
            np.random.uniform(1e-13, 7.2e-06, 750),  # 75% low
            np.random.uniform(7.2e-06, 0.17, 200),   # 20% medium
            np.random.uniform(0.17, 8.0, 50)         # 5% high
        ])
        
    def test_log_transform(self):
        """Test log transformation."""
        transformer = ConcentrationTransformer(method='log_transform')
        transformer.fit(self.data)
        
        transformed = transformer.transform(self.data)
        reconstructed = transformer.inverse_transform(transformed)
        
        # Check that transformation is working
        self.assertTrue(np.all(np.isfinite(transformed)))
        # For log transform with extreme values, check that the correlation is preserved
        correlation = np.corrcoef(self.data, reconstructed)[0, 1]
        self.assertGreater(correlation, 0.99)  # Very high correlation
        
        # Check that relative errors are reasonable for most values
        relative_errors = np.abs(self.data - reconstructed) / (self.data + 1e-15)
        self.assertLess(np.percentile(relative_errors, 95), 0.05)  # 95% within 5% error
        
    def test_quantile_transforms(self):
        """Test quantile transformations."""
        for method in ['quantile_normal', 'quantile_uniform']:
            with self.subTest(method=method):
                transformer = ConcentrationTransformer(method=method)
                transformer.fit(self.data)
                
                transformed = transformer.transform(self.data)
                reconstructed = transformer.inverse_transform(transformed)
                
                self.assertTrue(np.all(np.isfinite(transformed)))
                # Quantile transforms may not perfectly reconstruct due to smoothing
                correlation = np.corrcoef(self.data, reconstructed)[0, 1]
                self.assertGreater(correlation, 0.95)


class TestImbalancedLosses(unittest.TestCase):
    """Test imbalanced regression loss functions."""
    
    def setUp(self):
        """Setup test data."""
        torch.manual_seed(42)
        self.batch_size = 100
        
        # Create imbalanced targets
        self.targets = torch.zeros(self.batch_size)
        self.targets[:75] = torch.rand(75) * (7.2e-06 - 1e-13) + 1e-13  # Low concentration
        self.targets[75:95] = torch.rand(20) * (0.17 - 7.2e-06) + 7.2e-06  # Medium concentration
        self.targets[95:] = torch.rand(5) * (8.0 - 0.17) + 0.17  # High concentration
        
        # Predictions with some error
        self.predictions = self.targets + 0.1 * torch.randn_like(self.targets)
        
    def test_focal_mse_loss(self):
        """Test focal MSE loss."""
        loss_fn = ImbalancedRegressionLoss(method='focal_mse')
        loss = loss_fn(self.predictions, self.targets)
        
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)
        
    def test_combined_loss(self):
        """Test combined loss function."""
        loss_fn = CombinedConcLoss()
        loss_dict = loss_fn(self.predictions, self.targets)
        
        self.assertIn('total_loss', loss_dict)
        self.assertIn('focal_loss', loss_dict)
        self.assertTrue(torch.isfinite(loss_dict['total_loss']))


class TestImbalancedMetrics(unittest.TestCase):
    """Test imbalanced regression metrics."""
    
    def setUp(self):
        """Setup test data."""
        np.random.seed(42)
        n_samples = 1000
        
        # Create imbalanced true values
        self.y_true = np.zeros(n_samples)
        self.y_true[:750] = np.random.uniform(1e-13, 7.2e-06, 750)
        self.y_true[750:950] = np.random.uniform(7.2e-06, 0.17, 200)
        self.y_true[950:] = np.random.uniform(0.17, 8.0, 50)
        
        # Predictions with different error patterns
        self.y_pred = self.y_true + 0.1 * np.random.randn(n_samples) * self.y_true
        
    def test_compute_imbalanced_metrics(self):
        """Test imbalanced metrics computation."""
        metrics = compute_imbalanced_metrics(self.y_true, self.y_pred)
        
        # Check that all expected metrics are present
        expected_metrics = ['overall_r2', 'overall_rmse', 'overall_mae']
        for metric in expected_metrics:
            self.assertIn(metric, metrics)
            
        # Check that stratified metrics are computed
        self.assertIn('high_r2', metrics)
        self.assertIn('low_r2', metrics)
        
        # Check sample counts add up
        total_samples = metrics['n_low_conc'] + metrics['n_mid_conc'] + metrics['n_high_conc']
        self.assertEqual(total_samples, len(self.y_true))


class TestBlitzConcGNN(unittest.TestCase):
    """Test the BlitzConcGNN model."""
    
    def setUp(self):
        """Setup test data."""
        torch.manual_seed(42)
        self.num_nodes = 50
        self.input_dim = 18
        self.batch_size = 2
        
        # Create test graph data
        self.x = torch.randn(self.num_nodes, self.input_dim)
        self.edge_index = torch.randint(0, self.num_nodes, (2, 100))
        self.y = torch.randn(self.num_nodes)
        
    def test_model_initialization(self):
        """Test model initialization."""
        model = BlitzConcGNN(
            input_dim=self.input_dim,
            hidden_dim=32,
            num_layers=2,
            use_bayesian=False
        )
        
        # Check parameter count
        param_count = sum(p.numel() for p in model.parameters())
        self.assertGreater(param_count, 0)
        
    def test_forward_pass(self):
        """Test forward pass."""
        model = BlitzConcGNN(
            input_dim=self.input_dim,
            hidden_dim=32,
            num_layers=2,
            use_bayesian=False
        )
        model.eval()
        
        with torch.no_grad():
            output = model(self.x, self.edge_index)
            
        self.assertEqual(output.shape, (self.num_nodes,))
        self.assertTrue(torch.all(torch.isfinite(output)))
        
    def test_bayesian_mode(self):
        """Test Bayesian mode with uncertainty estimation."""
        model = BlitzConcGNN(
            input_dim=self.input_dim,
            hidden_dim=32,
            num_layers=2,
            use_bayesian=True
        )
        model.eval()
        
        with torch.no_grad():
            output = model(self.x, self.edge_index)
            
        # Should return tuple of (predictions, uncertainty)
        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 2)
        
        predictions, uncertainty = output
        self.assertEqual(predictions.shape, (self.num_nodes,))
        self.assertEqual(uncertainty.shape, (self.num_nodes,))
        self.assertTrue(torch.all(uncertainty >= 0))  # Uncertainty should be positive


class TestDataIntegration(unittest.TestCase):
    """Test data processing integration."""
    
    def test_build_spatiotemporal_graph(self):
        """Test spatiotemporal graph building."""
        np.random.seed(42)
        
        # Create synthetic data
        n_times, n_nodes = 20, 50
        coordinates = np.random.rand(n_nodes, 2) * 1000
        head_data = np.random.randn(n_times, n_nodes) * 10 + 100
        conc_data = np.random.lognormal(-10, 3, (n_times, n_nodes))
        
        # Create transformer
        transformer = ConcentrationTransformer(method='log_transform')
        transformer.fit(conc_data.flatten())
        
        # Build graph
        graph_data = build_spatiotemporal_graph(
            head_data=head_data,
            conc_data=conc_data,
            coordinates=coordinates,
            concentration_transformer=transformer
        )
        
        # Check structure
        self.assertIn('features', graph_data)
        self.assertIn('targets', graph_data)
        self.assertIn('edge_index', graph_data)
        
        # Check feature dimensions
        if graph_data['features']:
            features = graph_data['features'][0]
            self.assertEqual(features.shape[1], 18)  # 18-dimensional features


def run_tests():
    """Run all tests."""
    print("Running AI-Enhanced Groundwater Management Platform Tests...")
    print("=" * 60)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestConcentrationTransformer,
        TestImbalancedLosses,
        TestImbalancedMetrics,
        TestBlitzConcGNN,
        TestDataIntegration
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("🎉 All tests passed!")
        print("The AI-Enhanced Groundwater Management Platform is ready for training.")
    else:
        print("❌ Some tests failed.")
        print(f"Failures: {len(result.failures)}")
        print(f"Errors: {len(result.errors)}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)