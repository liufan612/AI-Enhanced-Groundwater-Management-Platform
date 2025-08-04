"""
Utility functions for the AI-Enhanced Groundwater Management Platform.
"""

import h5py
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
import torch
from typing import Dict, List, Optional, Tuple, Union


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_synthetic_centers_file(output_path: str, n_nodes: int = 100, grid_size: float = 1000.0):
    """
    Create synthetic centers.h5 file for demonstration.
    
    Args:
        output_path: Path to save the file
        n_nodes: Number of nodes in the grid
        grid_size: Size of the grid in meters
    """
    # Create a regular grid of coordinates
    n_per_side = int(np.sqrt(n_nodes))
    x = np.linspace(0, grid_size, n_per_side)
    y = np.linspace(0, grid_size, n_per_side)
    
    X, Y = np.meshgrid(x, y)
    coordinates = np.column_stack([X.flatten()[:n_nodes], Y.flatten()[:n_nodes]])
    
    # Save to HDF5 file
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('coordinates', data=coordinates)
        f.create_dataset('node_ids', data=np.arange(n_nodes))
        
    print(f"Created synthetic centers file with {n_nodes} nodes at {output_path}")


def validate_installation():
    """
    Validate that all required packages are installed.
    
    Returns:
        True if all packages are available
    """
    required_packages = [
        'torch',
        'torch_geometric', 
        'numpy',
        'pandas',
        'scikit-learn',
        'scipy',
        'h5py',
        'matplotlib',
        'yaml'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'torch_geometric':
                import torch_geometric
            elif package == 'yaml':
                import yaml
            elif package == 'scikit-learn':
                import sklearn
            else:
                __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing required packages: {missing_packages}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    else:
        print("All required packages are installed!")
        return True


def setup_data_files(base_dir: str):
    """
    Setup required data files if they don't exist.
    
    Args:
        base_dir: Base directory of the project
    """
    base_path = Path(base_dir)
    model_dir = base_path / "model"
    
    # Create centers.h5 if it doesn't exist
    centers_file = model_dir / "centers.h5"
    if not centers_file.exists():
        print("Creating synthetic centers.h5 file...")
        create_synthetic_centers_file(str(centers_file))
    
    # Check if observation file exists
    obs_file = base_path / "obs" / "obs.csv"
    if obs_file.exists():
        print(f"Found observation file: {obs_file}")
    else:
        print(f"Warning: Observation file not found at {obs_file}")


def analyze_concentration_distribution(concentrations: np.ndarray) -> Dict[str, float]:
    """
    Analyze concentration data distribution characteristics.
    
    Args:
        concentrations: Concentration data array
        
    Returns:
        Distribution statistics
    """
    concentrations = concentrations.flatten()
    concentrations = concentrations[concentrations > 0]  # Remove zeros
    
    if len(concentrations) == 0:
        return {'error': 'No positive concentration values found'}
    
    stats = {
        'count': len(concentrations),
        'min': np.min(concentrations),
        'max': np.max(concentrations),
        'mean': np.mean(concentrations),
        'median': np.median(concentrations),
        'std': np.std(concentrations),
        'orders_of_magnitude': np.log10(np.max(concentrations)) - np.log10(np.min(concentrations)),
    }
    
    # Percentiles
    percentiles = [25, 50, 75, 90, 95, 99]
    for p in percentiles:
        stats[f'p{p}'] = np.percentile(concentrations, p)
    
    # Distribution characteristics mentioned in problem statement
    low_threshold = 7.2e-06
    high_threshold = 0.17
    
    stats['pct_low'] = np.mean(concentrations <= low_threshold) * 100
    stats['pct_high'] = np.mean(concentrations > high_threshold) * 100
    stats['pct_mid'] = 100 - stats['pct_low'] - stats['pct_high']
    
    return stats


def visualize_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Concentration Prediction Results"
):
    """
    Create visualization of prediction results.
    
    Args:
        y_true: True concentration values
        y_pred: Predicted concentration values  
        save_path: Optional path to save the plot
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(title, fontsize=16)
        
        # 1. Scatter plot - linear scale
        axes[0, 0].scatter(y_true, y_pred, alpha=0.6, s=20)
        axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('True Concentration')
        axes[0, 0].set_ylabel('Predicted Concentration')
        axes[0, 0].set_title('Linear Scale')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Scatter plot - log scale
        # Filter positive values for log scale
        pos_mask = (y_true > 0) & (y_pred > 0)
        if np.sum(pos_mask) > 0:
            y_true_pos = y_true[pos_mask]
            y_pred_pos = y_pred[pos_mask]
            
            axes[0, 1].scatter(y_true_pos, y_pred_pos, alpha=0.6, s=20)
            axes[0, 1].plot([y_true_pos.min(), y_true_pos.max()], 
                           [y_true_pos.min(), y_true_pos.max()], 'r--', lw=2)
            axes[0, 1].set_xscale('log')
            axes[0, 1].set_yscale('log')
            axes[0, 1].set_xlabel('True Concentration (log)')
            axes[0, 1].set_ylabel('Predicted Concentration (log)')
            axes[0, 1].set_title('Log Scale')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Residuals plot
        residuals = y_pred - y_true
        axes[1, 0].scatter(y_true, residuals, alpha=0.6, s=20)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1, 0].set_xlabel('True Concentration')
        axes[1, 0].set_ylabel('Residuals (Pred - True)')
        axes[1, 0].set_title('Residuals Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Distribution comparison
        axes[1, 1].hist(y_true, bins=50, alpha=0.7, label='True', density=True)
        axes[1, 1].hist(y_pred, bins=50, alpha=0.7, label='Predicted', density=True)
        axes[1, 1].set_xlabel('Concentration')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Value Distributions')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()
            
    except ImportError:
        print("Matplotlib/Seaborn not available for plotting")


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    coordinates: Optional[np.ndarray] = None,
    time_indices: Optional[np.ndarray] = None,
    save_path: str = "predictions.csv"
):
    """
    Save predictions to CSV file.
    
    Args:
        y_true: True concentration values
        y_pred: Predicted concentration values
        coordinates: Optional node coordinates
        time_indices: Optional time indices
        save_path: Path to save CSV file
    """
    data = {
        'true_concentration': y_true.flatten(),
        'predicted_concentration': y_pred.flatten(),
    }
    
    if coordinates is not None:
        data['x_coord'] = coordinates[:, 0]
        data['y_coord'] = coordinates[:, 1]
    
    if time_indices is not None:
        data['time_index'] = time_indices
    
    # Add error metrics
    data['absolute_error'] = np.abs(y_pred.flatten() - y_true.flatten())
    data['relative_error'] = data['absolute_error'] / (np.abs(y_true.flatten()) + 1e-10)
    
    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"Predictions saved to {save_path}")


def benchmark_transformations(concentrations: np.ndarray) -> Dict[str, Dict[str, float]]:
    """
    Benchmark different concentration transformation methods.
    
    Args:
        concentrations: Raw concentration data
        
    Returns:
        Dictionary with transformation performance metrics
    """
    from ..data.preprocessing import ConcentrationTransformer
    from sklearn.metrics import r2_score
    
    # Prepare data
    concentrations = concentrations.flatten()
    n_samples = len(concentrations)
    
    # Create synthetic prediction task
    np.random.seed(42)
    train_idx = np.random.choice(n_samples, size=int(0.8 * n_samples), replace=False)
    test_idx = np.setdiff1d(np.arange(n_samples), train_idx)
    
    results = {}
    
    transformation_methods = ['log_transform', 'quantile_normal', 'quantile_uniform', 'box_cox', 'arcsinh']
    
    for method in transformation_methods:
        try:
            # Initialize transformer
            transformer = ConcentrationTransformer(method=method)
            
            # Fit on training data
            transformer.fit(concentrations[train_idx])
            
            # Transform data
            conc_transformed = transformer.transform(concentrations)
            
            # Simple evaluation - measure how well transformation preserves relative ordering
            from scipy.stats import spearmanr
            spearman_corr, _ = spearmanr(concentrations, conc_transformed)
            
            # Measure distribution properties
            transformed_std = np.std(conc_transformed)
            original_std = np.std(concentrations)
            
            results[method] = {
                'spearman_correlation': spearman_corr,
                'std_ratio': transformed_std / original_std,
                'transformed_range': np.max(conc_transformed) - np.min(conc_transformed),
                'success': True
            }
            
        except Exception as e:
            results[method] = {
                'error': str(e),
                'success': False
            }
    
    return results


def test_full_pipeline():
    """Test the complete pipeline with synthetic data."""
    print("Testing full pipeline...")
    
    # Validate installation
    if not validate_installation():
        return
    
    # Test configuration loading
    config_path = "/home/runner/work/AI-Enhanced-Groundwater-Management-Platform/AI-Enhanced-Groundwater-Management-Platform/config.yaml"
    try:
        config = load_config(config_path)
        print("✓ Configuration loaded successfully")
    except Exception as e:
        print(f"✗ Configuration loading failed: {e}")
        return
    
    # Setup data files
    base_dir = "/home/runner/work/AI-Enhanced-Groundwater-Management-Platform/AI-Enhanced-Groundwater-Management-Platform"
    setup_data_files(base_dir)
    
    # Test data processing
    try:
        from ..data.preprocessing import DataProcessor
        processor = DataProcessor(config)
        print("✓ Data processor initialized")
    except Exception as e:
        print(f"✗ Data processor failed: {e}")
        return
    
    # Test model initialization
    try:
        from ..models.blitz_conc_gnn import BlitzConcGNN
        model = BlitzConcGNN()
        print("✓ Model initialized")
    except Exception as e:
        print(f"✗ Model initialization failed: {e}")
        return
    
    # Test loss functions
    try:
        from ..losses.imbalanced_losses import CombinedConcLoss
        loss_fn = CombinedConcLoss()
        print("✓ Loss function initialized")
    except Exception as e:
        print(f"✗ Loss function failed: {e}")
        return
    
    # Test metrics
    try:
        from ..metrics.imbalanced_metrics import compute_imbalanced_metrics
        
        # Synthetic data for testing
        y_true = np.random.lognormal(-10, 3, 100)
        y_pred = y_true + 0.1 * np.random.randn(100)
        
        metrics = compute_imbalanced_metrics(y_true, y_pred)
        print("✓ Metrics computation successful")
        print(f"  Overall R2: {metrics['overall_r2']:.4f}")
    except Exception as e:
        print(f"✗ Metrics computation failed: {e}")
        return
    
    print("\n✓ Full pipeline test completed successfully!")
    print("Ready to start training with: python -m src.training.trainer")


if __name__ == "__main__":
    test_full_pipeline()