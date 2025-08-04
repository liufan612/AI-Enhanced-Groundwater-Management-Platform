"""
Training pipeline for concentration prediction with imbalanced data.
Integrates new data transformations, loss functions, and evaluation metrics.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from torch.utils.data import random_split
import numpy as np
import yaml
from pathlib import Path
import logging
from typing import Dict, Optional, Tuple
import time
from tqdm import tqdm

# Import our custom modules
from ..data.preprocessing import DataProcessor, ConcentrationTransformer
from ..models.blitz_conc_gnn import BlitzConcGNN, ConcentrationDataset
from ..losses.imbalanced_losses import CombinedConcLoss, ConcentrationLossScheduler
from ..metrics.imbalanced_metrics import compute_imbalanced_metrics, MetricsTracker


class ConcentrationTrainer:
    """
    Main trainer for concentration prediction with enhanced strategies for imbalanced data.
    """
    
    def __init__(self, config_path: str, device: Optional[str] = None):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to configuration file
            device: Device to use for training ('cuda', 'cpu', or None for auto)
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        print(f"Using device: {self.device}")
        
        # Initialize components
        self.data_processor = None
        self.model = None
        self.loss_fn = None
        self.optimizer = None
        self.scheduler = None
        self.metrics_tracker = MetricsTracker(
            target_r2=self.config['eval_config']['target_r2']
        )
        
        # Setup logging
        self._setup_logging()
        
    def _setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare training and validation data loaders.
        
        Returns:
            Training and validation data loaders
        """
        self.logger.info("Preparing data...")
        
        # Initialize data processor
        self.data_processor = DataProcessor(self.config)
        
        # Load and process data
        processed_data = self.data_processor.load_and_process_data()
        graph_data = processed_data['graph_data']
        
        # Create dataset
        dataset = ConcentrationDataset(graph_data)
        
        # Split dataset
        val_split = self.config['training_config']['validation_split']
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size
        
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Create data loaders
        batch_size = self.config['training_config']['batch_size']
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 for compatibility
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")
        
        return train_loader, val_loader
        
    def initialize_model(self):
        """Initialize model, loss function, and optimizer."""
        self.logger.info("Initializing model...")
        
        model_config = self.config['model_config']
        
        # Initialize model
        self.model = BlitzConcGNN(
            input_dim=model_config['input_features'],
            hidden_dim=model_config['hidden_dim'],
            num_layers=model_config['num_layers'],
            attention_heads=model_config['attention_heads'],
            dropout=model_config['dropout'],
            use_bayesian=True
        ).to(self.device)
        
        # Initialize loss function
        loss_weights = self.config['training_config']['loss_weights']
        self.loss_fn = CombinedConcLoss(
            focal_weight=loss_weights['focal_weight'],
            balanced_weight=loss_weights['balanced_weight'],
            quantile_weight=loss_weights['quantile_weight'],
            adaptive_wing_weight=loss_weights['adaptive_wing_weight']
        ).to(self.device)
        
        # Initialize loss scheduler
        self.loss_scheduler = ConcentrationLossScheduler(
            loss_fn=self.loss_fn,
            total_epochs=self.config['training_config']['num_epochs'],
            warmup_epochs=10
        )
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['training_config']['learning_rate'],
            weight_decay=0.01
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config['training_config']['num_epochs'],
            eta_min=1e-6
        )
        
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Training metrics dictionary
        """
        self.model.train()
        
        total_loss = 0.0
        loss_components = {
            'focal_loss': 0.0,
            'balanced_loss': 0.0,
            'quantile_loss': 0.0,
            'adaptive_wing_loss': 0.0,
            'huber_loss': 0.0
        }
        
        all_predictions = []
        all_targets = []
        
        # Update loss weights based on epoch
        self.loss_scheduler.step(epoch)
        
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            batch = batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if hasattr(self.model, 'forward'):
                output = self.model(batch.x, batch.edge_index, batch.batch)
            else:
                # Fallback for simple models
                output = self.model(batch.x, batch.edge_index)
                
            # Extract predictions (handle Bayesian output)
            if isinstance(output, tuple):
                predictions, uncertainty = output
            else:
                predictions = output
                
            # Compute loss
            loss_dict = self.loss_fn(predictions, batch.y)
            loss = loss_dict['total_loss']
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Accumulate metrics
            total_loss += loss.item()
            for key in loss_components:
                if key in loss_dict:
                    loss_components[key] += loss_dict[key].item()
            
            # Store predictions for evaluation
            all_predictions.append(predictions.detach().cpu())
            all_targets.append(batch.y.detach().cpu())
            
        # Compute epoch metrics
        avg_loss = total_loss / len(train_loader)
        for key in loss_components:
            loss_components[key] /= len(train_loader)
            
        # Compute training metrics on concatenated predictions
        all_predictions = torch.cat(all_predictions).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        train_metrics = compute_imbalanced_metrics(
            all_targets, all_predictions,
            high_conc_threshold=self.config['data_config']['concentration_stats']['high_threshold']
        )
        
        # Add loss components to metrics
        train_metrics.update({f"train_{k}": v for k, v in loss_components.items()})
        train_metrics['train_total_loss'] = avg_loss
        
        return train_metrics
        
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate model performance.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Validation metrics dictionary
        """
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_uncertainties = []
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(self.device)
                
                # Forward pass
                output = self.model(batch.x, batch.edge_index, 
                                  batch.batch if hasattr(batch, 'batch') else None)
                
                # Extract predictions and uncertainty
                if isinstance(output, tuple):
                    predictions, uncertainty = output
                    all_uncertainties.append(uncertainty.detach().cpu())
                else:
                    predictions = output
                    
                # Compute loss
                loss_dict = self.loss_fn(predictions, batch.y)
                total_loss += loss_dict['total_loss'].item()
                
                # Store predictions
                all_predictions.append(predictions.detach().cpu())
                all_targets.append(batch.y.detach().cpu())
        
        # Compute validation metrics
        avg_loss = total_loss / len(val_loader)
        
        all_predictions = torch.cat(all_predictions).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        val_metrics = compute_imbalanced_metrics(
            all_targets, all_predictions,
            high_conc_threshold=self.config['data_config']['concentration_stats']['high_threshold']
        )
        
        # Add uncertainty metrics if available
        if all_uncertainties:
            all_uncertainties = torch.cat(all_uncertainties).numpy()
            val_metrics['mean_uncertainty'] = np.mean(all_uncertainties)
            val_metrics['uncertainty_std'] = np.std(all_uncertainties)
        
        val_metrics['val_loss'] = avg_loss
        
        return val_metrics
        
    def train(self, save_path: str = "best_concentration_model.pt"):
        """
        Main training loop.
        
        Args:
            save_path: Path to save best model
        """
        self.logger.info("Starting training...")
        
        # Prepare data and model
        train_loader, val_loader = self.prepare_data()
        self.initialize_model()
        
        # Training configuration
        num_epochs = self.config['training_config']['num_epochs']
        patience = self.config['training_config']['early_stopping_patience']
        
        best_r2 = -float('inf')
        epochs_without_improvement = 0
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Train epoch
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Update learning rate
            self.scheduler.step()
            
            # Combine metrics
            epoch_metrics = {**train_metrics, **val_metrics}
            epoch_metrics['epoch'] = epoch
            epoch_metrics['lr'] = self.scheduler.get_last_lr()[0]
            
            # Update metrics tracker
            self.metrics_tracker.update(val_metrics, epoch)
            
            # Check for improvement
            current_r2 = val_metrics.get('overall_r2', 0.0)
            if current_r2 > best_r2:
                best_r2 = current_r2
                epochs_without_improvement = 0
                
                # Save best model
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'config': self.config,
                    'epoch': epoch,
                    'metrics': val_metrics
                }, save_path)
                
                self.logger.info(f"New best model saved with R2: {best_r2:.4f}")
            else:
                epochs_without_improvement += 1
                
            # Log progress
            epoch_time = time.time() - start_time
            self.logger.info(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"Time: {epoch_time:5.1f}s | "
                f"Train R2: {train_metrics.get('overall_r2', 0.0):.4f} | "
                f"Val R2: {current_r2:.4f} | "
                f"High R2: {val_metrics.get('high_r2', 0.0):.4f} | "
                f"LR: {self.scheduler.get_last_lr()[0]:.1e}"
            )
            
            # Early stopping
            if epochs_without_improvement >= patience:
                self.logger.info(f"Early stopping after {epochs_without_improvement} epochs without improvement")
                break
                
        # Training summary
        summary = self.metrics_tracker.get_summary()
        self.logger.info("Training completed!")
        self.logger.info(f"Best overall R2: {summary['best_overall_r2']:.4f}")
        self.logger.info(f"Best high concentration R2: {summary['best_high_r2']:.4f}")
        self.logger.info(f"Target achieved: {summary['target_achieved']}")
        
        if not summary['target_achieved']:
            self.logger.info(f"Improvement needed: {summary['improvement_needed']:.4f}")
            
        return summary


def main():
    """Main training function."""
    
    # Configuration path
    config_path = "/home/runner/work/AI-Enhanced-Groundwater-Management-Platform/AI-Enhanced-Groundwater-Management-Platform/config.yaml"
    
    # Initialize trainer
    trainer = ConcentrationTrainer(config_path)
    
    # Start training
    summary = trainer.train()
    
    print("\nTraining Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()