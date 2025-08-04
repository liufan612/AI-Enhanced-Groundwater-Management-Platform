"""
Specialized loss functions for extremely imbalanced regression problems.
Designed for concentration prediction with 75% near-zero values and 5% significant values.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union, Literal


class ImbalancedRegressionLoss(nn.Module):
    """
    Collection of loss functions designed for extremely imbalanced regression.
    Specifically handles concentration data with extreme value distribution.
    """
    
    def __init__(
        self,
        method: Literal['focal_mse', 'balanced_mse', 'quantile_loss', 'adaptive_wing'] = 'focal_mse',
        alpha: float = 2.0,
        gamma: float = 2.0,
        beta: float = 1.0,
        quantiles: Optional[list] = None,
        reduction: str = 'mean'
    ):
        """
        Initialize imbalanced regression loss.
        
        Args:
            method: Loss function method to use
            alpha: Scaling factor for focal loss
            gamma: Focusing parameter for focal loss  
            beta: Balance parameter for adaptive wing loss
            quantiles: Quantiles for quantile loss [0.1, 0.5, 0.9]
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.method = method
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
        self.quantiles = quantiles or [0.1, 0.5, 0.9]
        self.reduction = reduction
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute loss based on specified method.
        
        Args:
            pred: Predicted values [batch_size, ...]
            target: Target values [batch_size, ...]
            
        Returns:
            Computed loss
        """
        if self.method == 'focal_mse':
            return self._focal_mse_loss(pred, target)
        elif self.method == 'balanced_mse':
            return self._balanced_mse_loss(pred, target)
        elif self.method == 'quantile_loss':
            return self._quantile_loss(pred, target)
        elif self.method == 'adaptive_wing':
            return self._adaptive_wing_loss(pred, target)
        else:
            raise ValueError(f"Unknown loss method: {self.method}")
            
    def _focal_mse_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Focal MSE loss - focuses learning on hard examples (high concentration values).
        
        Loss = alpha * |target|^gamma * (pred - target)^2
        """
        mse = (pred - target) ** 2
        
        # Focus on samples with higher target values (more important for concentration)
        target_magnitude = torch.abs(target) + 1e-8
        focal_weight = self.alpha * torch.pow(target_magnitude, self.gamma)
        
        loss = focal_weight * mse
        
        if self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        else:
            return loss
            
    def _balanced_mse_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Balanced MSE loss - weighs samples inversely to their frequency.
        """
        mse = (pred - target) ** 2
        
        # Define concentration bins for weighting
        target_abs = torch.abs(target)
        low_conc_mask = target_abs <= 7.2e-06  # 75% of data
        high_conc_mask = target_abs > 0.17      # 5% of data
        mid_conc_mask = ~(low_conc_mask | high_conc_mask)  # 20% of data
        
        # Inverse frequency weighting
        weights = torch.ones_like(target)
        weights[low_conc_mask] = 1.0 / 0.75  # Lower weight for frequent values
        weights[mid_conc_mask] = 1.0 / 0.20  # Medium weight
        weights[high_conc_mask] = 1.0 / 0.05  # Higher weight for rare values
        
        loss = weights * mse
        
        if self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        else:
            return loss
            
    def _quantile_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Quantile loss for robust regression across different concentration ranges.
        """
        total_loss = 0.0
        
        for quantile in self.quantiles:
            error = target - pred
            loss_q = torch.where(
                error >= 0,
                quantile * error,
                (quantile - 1) * error
            )
            total_loss += torch.mean(loss_q)
            
        return total_loss / len(self.quantiles)
        
    def _adaptive_wing_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Adaptive wing loss - combines L1 and L2 loss adaptively.
        Good for handling both small and large errors.
        """
        diff = torch.abs(pred - target)
        
        # Adaptive threshold based on target magnitude
        threshold = self.beta * (torch.abs(target) + 1e-8)
        
        # Wing loss formulation
        loss = torch.where(
            diff < threshold,
            threshold * torch.log(1 + diff / threshold),
            diff - threshold + threshold * torch.log(1 + threshold / threshold)
        )
        
        if self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        else:
            return loss


class CombinedConcLoss(nn.Module):
    """
    Combined loss function that integrates multiple loss strategies for concentration prediction.
    Replaces the original ImprovedConcLoss with enhanced strategies for imbalanced data.
    """
    
    def __init__(
        self,
        focal_weight: float = 0.3,
        balanced_weight: float = 0.3,
        quantile_weight: float = 0.2,
        adaptive_wing_weight: float = 0.2,
        huber_delta: float = 1.0
    ):
        """
        Initialize combined concentration loss.
        
        Args:
            focal_weight: Weight for focal MSE loss
            balanced_weight: Weight for balanced MSE loss  
            quantile_weight: Weight for quantile loss
            adaptive_wing_weight: Weight for adaptive wing loss
            huber_delta: Delta parameter for Huber loss baseline
        """
        super().__init__()
        
        # Validate weights sum to 1
        total_weight = focal_weight + balanced_weight + quantile_weight + adaptive_wing_weight
        self.focal_weight = focal_weight / total_weight
        self.balanced_weight = balanced_weight / total_weight
        self.quantile_weight = quantile_weight / total_weight
        self.adaptive_wing_weight = adaptive_wing_weight / total_weight
        
        # Initialize individual loss functions
        self.focal_loss = ImbalancedRegressionLoss(method='focal_mse', alpha=2.0, gamma=0.5)
        self.balanced_loss = ImbalancedRegressionLoss(method='balanced_mse')
        self.quantile_loss = ImbalancedRegressionLoss(method='quantile_loss', quantiles=[0.1, 0.5, 0.9])
        self.adaptive_wing_loss = ImbalancedRegressionLoss(method='adaptive_wing', beta=0.1)
        
        # Baseline Huber loss for stability
        self.huber_loss = nn.HuberLoss(delta=huber_delta)
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Compute combined loss and return breakdown for monitoring.
        
        Args:
            pred: Predicted concentrations [batch_size, ...]
            target: Target concentrations [batch_size, ...]
            
        Returns:
            Dictionary with total loss and individual components
        """
        # Compute individual losses
        focal = self.focal_loss(pred, target)
        balanced = self.balanced_loss(pred, target)
        quantile = self.quantile_loss(pred, target)
        adaptive_wing = self.adaptive_wing_loss(pred, target)
        huber = self.huber_loss(pred, target)
        
        # Combine losses
        total_loss = (
            self.focal_weight * focal +
            self.balanced_weight * balanced +
            self.quantile_weight * quantile +
            self.adaptive_wing_weight * adaptive_wing +
            0.1 * huber  # Small baseline component
        )
        
        return {
            'total_loss': total_loss,
            'focal_loss': focal,
            'balanced_loss': balanced,
            'quantile_loss': quantile,
            'adaptive_wing_loss': adaptive_wing,
            'huber_loss': huber
        }


class ConcentrationLossScheduler:
    """
    Scheduler for dynamically adjusting loss weights during training.
    Focuses more on high-concentration samples as training progresses.
    """
    
    def __init__(
        self,
        loss_fn: CombinedConcLoss,
        schedule_type: str = 'cosine',
        total_epochs: int = 100,
        warmup_epochs: int = 10
    ):
        """
        Initialize loss scheduler.
        
        Args:
            loss_fn: Combined loss function to schedule
            schedule_type: Type of scheduling ('cosine', 'linear', 'step')
            total_epochs: Total training epochs
            warmup_epochs: Number of warmup epochs
        """
        self.loss_fn = loss_fn
        self.schedule_type = schedule_type
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        
        # Store original weights
        self.original_weights = {
            'focal_weight': loss_fn.focal_weight,
            'balanced_weight': loss_fn.balanced_weight,
            'quantile_weight': loss_fn.quantile_weight,
            'adaptive_wing_weight': loss_fn.adaptive_wing_weight
        }
        
    def step(self, epoch: int):
        """
        Update loss weights based on current epoch.
        
        Args:
            epoch: Current training epoch
        """
        if epoch < self.warmup_epochs:
            # During warmup, emphasize balanced learning
            progress = epoch / self.warmup_epochs
            self.loss_fn.balanced_weight = 0.5 - 0.2 * progress
            self.loss_fn.focal_weight = 0.1 + 0.2 * progress
        else:
            # After warmup, gradually shift focus to hard samples
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            
            if self.schedule_type == 'cosine':
                factor = 0.5 * (1 + np.cos(np.pi * progress))
            elif self.schedule_type == 'linear':
                factor = 1 - progress
            else:  # step
                factor = 0.5 if progress < 0.5 else 0.2
                
            # Adjust weights to focus more on focal loss (hard samples)
            self.loss_fn.focal_weight = self.original_weights['focal_weight'] + 0.2 * (1 - factor)
            self.loss_fn.balanced_weight = self.original_weights['balanced_weight'] * factor
            
        # Renormalize weights
        total = (self.loss_fn.focal_weight + self.loss_fn.balanced_weight + 
                self.loss_fn.quantile_weight + self.loss_fn.adaptive_wing_weight)
        
        self.loss_fn.focal_weight /= total
        self.loss_fn.balanced_weight /= total
        self.loss_fn.quantile_weight /= total
        self.loss_fn.adaptive_wing_weight /= total


def test_loss_functions():
    """Test function for loss functions with synthetic imbalanced data."""
    
    # Create synthetic imbalanced concentration data
    torch.manual_seed(42)
    batch_size = 100
    
    # 75% low concentration, 20% medium, 5% high
    targets = torch.zeros(batch_size)
    targets[:75] = torch.uniform(1e-13, 7.2e-06, (75,))  # Low concentration
    targets[75:95] = torch.uniform(7.2e-06, 0.17, (20,))  # Medium concentration  
    targets[95:] = torch.uniform(0.17, 8.0, (5,))  # High concentration
    
    # Predictions with some error
    predictions = targets + 0.1 * torch.randn_like(targets)
    
    # Test individual loss functions
    print("Testing Imbalanced Regression Losses:")
    
    for method in ['focal_mse', 'balanced_mse', 'quantile_loss', 'adaptive_wing']:
        loss_fn = ImbalancedRegressionLoss(method=method)
        loss = loss_fn(predictions, targets)
        print(f"{method}: {loss.item():.6f}")
        
    # Test combined loss
    print("\nTesting Combined Loss:")
    combined_loss = CombinedConcLoss()
    loss_dict = combined_loss(predictions, targets)
    
    for key, value in loss_dict.items():
        print(f"{key}: {value.item():.6f}")
        

if __name__ == "__main__":
    test_loss_functions()