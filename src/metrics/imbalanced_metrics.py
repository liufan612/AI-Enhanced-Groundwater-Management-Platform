"""
Enhanced evaluation metrics for imbalanced regression problems.
Provides stratified metrics for concentration prediction with extreme value distribution.
"""

import numpy as np
import torch
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Optional, Union
import warnings


def compute_imbalanced_metrics(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    high_conc_threshold: float = 0.17,
    low_conc_threshold: float = 7.2e-06,
    return_detailed: bool = True
) -> Dict[str, float]:
    """
    Compute stratified evaluation metrics for imbalanced concentration data.
    
    Separates evaluation into low, medium, and high concentration ranges to better
    understand model performance across the extreme value distribution.
    
    Args:
        y_true: True concentration values
        y_pred: Predicted concentration values  
        high_conc_threshold: Threshold for high concentration samples (>0.17)
        low_conc_threshold: Threshold for low concentration samples (≤7.2e-06)
        return_detailed: Whether to return detailed per-stratum metrics
        
    Returns:
        Dictionary containing overall and stratified metrics
    """
    # Convert to numpy arrays
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()
        
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Create concentration strata masks
    low_mask = np.abs(y_true) <= low_conc_threshold
    high_mask = np.abs(y_true) > high_conc_threshold
    mid_mask = ~(low_mask | high_mask)
    
    # Overall metrics
    metrics = {
        'overall_r2': _safe_r2_score(y_true, y_pred),
        'overall_rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'overall_mae': mean_absolute_error(y_true, y_pred),
        'overall_mape': _safe_mape(y_true, y_pred),
        'overall_smape': _safe_smape(y_true, y_pred),
    }
    
    # Sample counts
    metrics.update({
        'n_total': len(y_true),
        'n_low_conc': np.sum(low_mask),
        'n_mid_conc': np.sum(mid_mask),
        'n_high_conc': np.sum(high_mask),
        'pct_low_conc': np.sum(low_mask) / len(y_true) * 100,
        'pct_mid_conc': np.sum(mid_mask) / len(y_true) * 100,
        'pct_high_conc': np.sum(high_mask) / len(y_true) * 100,
    })
    
    # Stratified metrics
    if return_detailed:
        # Low concentration metrics (most samples)
        if np.sum(low_mask) > 1:
            metrics.update({
                'low_r2': _safe_r2_score(y_true[low_mask], y_pred[low_mask]),
                'low_rmse': np.sqrt(mean_squared_error(y_true[low_mask], y_pred[low_mask])),
                'low_mae': mean_absolute_error(y_true[low_mask], y_pred[low_mask]),
                'low_mape': _safe_mape(y_true[low_mask], y_pred[low_mask]),
            })
        
        # Medium concentration metrics
        if np.sum(mid_mask) > 1:
            metrics.update({
                'mid_r2': _safe_r2_score(y_true[mid_mask], y_pred[mid_mask]),
                'mid_rmse': np.sqrt(mean_squared_error(y_true[mid_mask], y_pred[mid_mask])),
                'mid_mae': mean_absolute_error(y_true[mid_mask], y_pred[mid_mask]),
                'mid_mape': _safe_mape(y_true[mid_mask], y_pred[mid_mask]),
            })
        
        # High concentration metrics (critical for performance)
        if np.sum(high_mask) > 1:
            metrics.update({
                'high_r2': _safe_r2_score(y_true[high_mask], y_pred[high_mask]),
                'high_rmse': np.sqrt(mean_squared_error(y_true[high_mask], y_pred[high_mask])),
                'high_mae': mean_absolute_error(y_true[high_mask], y_pred[high_mask]),
                'high_mape': _safe_mape(y_true[high_mask], y_pred[high_mask]),
            })
            
    # Weighted metrics (emphasizing high concentration performance)
    high_weight = 2.0  # Higher weight for high concentration samples
    mid_weight = 1.5
    low_weight = 1.0
    
    if np.sum(high_mask) > 0 and np.sum(mid_mask) > 0 and np.sum(low_mask) > 0:
        weights = np.ones_like(y_true)
        weights[low_mask] = low_weight
        weights[mid_mask] = mid_weight  
        weights[high_mask] = high_weight
        
        # Weighted RMSE
        weighted_mse = np.average((y_true - y_pred) ** 2, weights=weights)
        metrics['weighted_rmse'] = np.sqrt(weighted_mse)
        
        # Weighted MAE
        weighted_mae = np.average(np.abs(y_true - y_pred), weights=weights)
        metrics['weighted_mae'] = weighted_mae
    
    return metrics


def compute_concentration_distribution_metrics(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor]
) -> Dict[str, float]:
    """
    Compute metrics specific to concentration distribution characteristics.
    
    Args:
        y_true: True concentration values
        y_pred: Predicted concentration values
        
    Returns:
        Dictionary with distribution-specific metrics
    """
    # Convert to numpy
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()
        
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Remove any zeros or negative values for log-scale analysis
    positive_mask = (y_true > 0) & (y_pred > 0)
    y_true_pos = y_true[positive_mask]
    y_pred_pos = y_pred[positive_mask]
    
    metrics = {}
    
    if len(y_true_pos) > 1:
        # Log-scale metrics (important for concentration spanning many orders of magnitude)
        log_true = np.log10(y_true_pos)
        log_pred = np.log10(y_pred_pos)
        
        metrics.update({
            'log_r2': _safe_r2_score(log_true, log_pred),
            'log_rmse': np.sqrt(mean_squared_error(log_true, log_pred)),
            'log_mae': mean_absolute_error(log_true, log_pred),
        })
        
        # Orders of magnitude error
        log_diff = np.abs(log_true - log_pred)
        metrics.update({
            'mean_order_error': np.mean(log_diff),
            'max_order_error': np.max(log_diff),
            'orders_within_1': np.mean(log_diff <= 1.0) * 100,  # % within 1 order of magnitude
            'orders_within_2': np.mean(log_diff <= 2.0) * 100,  # % within 2 orders of magnitude
        })
    
    # Distribution shape metrics
    try:
        from scipy import stats
        
        # Compare value distributions
        ks_stat, ks_p = stats.ks_2samp(y_true, y_pred)
        metrics.update({
            'ks_statistic': ks_stat,
            'ks_p_value': ks_p,
        })
        
        # Compare quantiles
        quantiles = [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        for q in quantiles:
            true_q = np.quantile(y_true, q)
            pred_q = np.quantile(y_pred, q)
            rel_error = np.abs(true_q - pred_q) / (true_q + 1e-10)
            metrics[f'quantile_{int(q*100)}_rel_error'] = rel_error
            
    except ImportError:
        pass  # scipy not available
    
    return metrics


def _safe_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R2 score with handling for edge cases."""
    try:
        if len(y_true) < 2:
            return 0.0
        if np.var(y_true) == 0:
            return 1.0 if np.allclose(y_true, y_pred) else 0.0
        return r2_score(y_true, y_pred)
    except:
        return 0.0


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
    """Compute Mean Absolute Percentage Error with safe division."""
    try:
        denominator = np.abs(y_true) + epsilon
        return np.mean(np.abs((y_true - y_pred) / denominator)) * 100
    except:
        return float('inf')


def _safe_smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
    """Compute Symmetric Mean Absolute Percentage Error."""
    try:
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
        return np.mean(np.abs(y_true - y_pred) / denominator) * 100
    except:
        return float('inf')


class MetricsTracker:
    """
    Tracks and aggregates metrics during training for imbalanced regression.
    """
    
    def __init__(self, target_r2: float = 0.7):
        """
        Initialize metrics tracker.
        
        Args:
            target_r2: Target R2 score for concentration prediction
        """
        self.target_r2 = target_r2
        self.reset()
        
    def reset(self):
        """Reset accumulated metrics."""
        self.metrics_history = []
        self.best_overall_r2 = -float('inf')
        self.best_high_r2 = -float('inf')
        self.epoch_with_best_r2 = 0
        
    def update(self, metrics: Dict[str, float], epoch: int):
        """
        Update metrics tracking.
        
        Args:
            metrics: Computed metrics dictionary
            epoch: Current epoch number
        """
        # Add epoch to metrics
        metrics_with_epoch = metrics.copy()
        metrics_with_epoch['epoch'] = epoch
        self.metrics_history.append(metrics_with_epoch)
        
        # Track best performance
        current_r2 = metrics.get('overall_r2', 0.0)
        if current_r2 > self.best_overall_r2:
            self.best_overall_r2 = current_r2
            self.epoch_with_best_r2 = epoch
            
        current_high_r2 = metrics.get('high_r2', 0.0) 
        if current_high_r2 > self.best_high_r2:
            self.best_high_r2 = current_high_r2
            
    def get_summary(self) -> Dict[str, float]:
        """Get summary of best metrics achieved."""
        if not self.metrics_history:
            return {}
            
        best_epoch_metrics = self.metrics_history[self.epoch_with_best_r2]
        
        summary = {
            'best_overall_r2': self.best_overall_r2,
            'best_high_r2': self.best_high_r2,
            'epoch_with_best_r2': self.epoch_with_best_r2,
            'target_achieved': self.best_overall_r2 >= self.target_r2,
            'improvement_needed': max(0, self.target_r2 - self.best_overall_r2),
        }
        
        # Add key metrics from best epoch
        for key in ['overall_rmse', 'overall_mae', 'high_r2', 'high_rmse', 'weighted_rmse']:
            if key in best_epoch_metrics:
                summary[f'best_{key}'] = best_epoch_metrics[key]
                
        return summary
        
    def should_stop_early(self, patience: int = 10) -> bool:
        """
        Check if training should stop early based on performance plateau.
        
        Args:
            patience: Number of epochs to wait for improvement
            
        Returns:
            True if should stop early
        """
        if len(self.metrics_history) < patience:
            return False
            
        current_epoch = len(self.metrics_history) - 1
        return (current_epoch - self.epoch_with_best_r2) >= patience


def test_metrics():
    """Test metrics computation with synthetic imbalanced data."""
    
    # Create synthetic imbalanced data
    np.random.seed(42)
    n_samples = 1000
    
    # True concentrations following the described distribution
    y_true = np.zeros(n_samples)
    y_true[:750] = np.random.uniform(1e-13, 7.2e-06, 750)  # 75% low
    y_true[750:950] = np.random.uniform(7.2e-06, 0.17, 200)  # 20% medium  
    y_true[950:] = np.random.uniform(0.17, 8.0, 50)  # 5% high
    
    # Predictions with different error patterns by concentration level
    y_pred = y_true.copy()
    y_pred[:750] += 0.05 * np.random.randn(750) * y_true[:750]  # Low error for low conc
    y_pred[750:950] += 0.1 * np.random.randn(200) * y_true[750:950]  # Medium error  
    y_pred[950:] += 0.15 * np.random.randn(50) * y_true[950:]  # Higher error for high conc
    
    # Compute metrics
    print("Testing Imbalanced Metrics:")
    metrics = compute_imbalanced_metrics(y_true, y_pred)
    
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'r2' in key.lower():
                print(f"{key}: {value:.4f}")
            elif 'pct' in key.lower():
                print(f"{key}: {value:.1f}%")
            else:
                print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    
    print("\nTesting Distribution Metrics:")
    dist_metrics = compute_concentration_distribution_metrics(y_true, y_pred)
    
    for key, value in dist_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
    
    # Test metrics tracker
    print("\nTesting Metrics Tracker:")
    tracker = MetricsTracker(target_r2=0.7)
    
    # Simulate training epochs
    for epoch in range(10):
        # Simulate improving metrics
        simulated_r2 = 0.5 + 0.02 * epoch + 0.01 * np.random.randn()
        epoch_metrics = {'overall_r2': simulated_r2, 'high_r2': simulated_r2 * 0.9}
        tracker.update(epoch_metrics, epoch)
    
    summary = tracker.get_summary()
    print("Training Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    test_metrics()