"""
Simplified BlitzConcGNN model for concentration prediction.
Designed for 18-dimensional input features with single encoding path.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
import math
from typing import Optional, Union, Tuple


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism for graph neural networks.
    """
    
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        """
        Initialize multi-head attention.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply multi-head attention.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Optional attention mask
            
        Returns:
            Attention output
        """
        batch_size, seq_len, _ = x.size()
        
        # Compute Q, K, V
        q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores.masked_fill_(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, v)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        # Output projection and residual connection
        output = self.w_o(context)
        return self.layer_norm(x + self.dropout(output))


class FeatureEncoder(nn.Module):
    """
    Single-path feature encoder for 18-dimensional input features.
    """
    
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        """
        Initialize feature encoder.
        
        Args:
            input_dim: Input feature dimension (18)
            hidden_dim: Hidden layer dimension
            num_layers: Number of encoding layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Encoding layers
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim)
            ) for _ in range(num_layers)
        ])
        
        # Feature importance weighting
        self.feature_attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, input_dim),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input features.
        
        Args:
            x: Input features [batch_size, input_dim]
            
        Returns:
            Encoded features [batch_size, hidden_dim]
        """
        # Feature importance weighting
        feature_weights = self.feature_attention(x)
        x_weighted = x * feature_weights
        
        # Input projection
        h = self.input_proj(x_weighted)
        
        # Apply encoding layers with residual connections
        for layer in self.layers:
            h_new = layer(h)
            h = h + h_new  # Residual connection
            
        return h


class BlitzConcGNN(nn.Module):
    """
    Simplified Bayesian Graph Neural Network for concentration prediction.
    
    Features:
    - Single encoding path for 18-dimensional features
    - Attention mechanism for important feature/spatial relationships
    - Residual connections for stable training
    - Simplified architecture without complex multi-branch fusion
    """
    
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_gnn_layers: int = 2,
        attention_heads: int = 4,
        dropout: float = 0.1,
        use_bayesian: bool = False
    ):
        """
        Initialize BlitzConcGNN model.
        
        Args:
            input_dim: Input feature dimension (18)
            hidden_dim: Hidden layer dimension
            num_layers: Number of encoding layers
            num_gnn_layers: Number of GNN layers
            attention_heads: Number of attention heads
            dropout: Dropout probability
            use_bayesian: Whether to use Bayesian layers (for uncertainty)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_bayesian = use_bayesian
        
        # Feature encoder
        self.feature_encoder = FeatureEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        
        # Graph convolution layers
        self.gnn_layers = nn.ModuleList()
        for i in range(num_gnn_layers):
            if i == 0:
                self.gnn_layers.append(GATConv(
                    hidden_dim, hidden_dim, heads=attention_heads, dropout=dropout
                ))
            else:
                self.gnn_layers.append(GATConv(
                    hidden_dim * attention_heads, hidden_dim, 
                    heads=attention_heads, dropout=dropout
                ))
                
        # Attention mechanism for global context
        self.global_attention = MultiHeadAttention(
            d_model=hidden_dim * attention_heads,
            num_heads=attention_heads,
            dropout=dropout
        )
        
        # Output layers
        final_dim = hidden_dim * attention_heads
        self.output_layers = nn.Sequential(
            nn.Linear(final_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)  # Single output for concentration
        )
        
        # Bayesian uncertainty estimation (optional)
        if use_bayesian:
            self.uncertainty_head = nn.Sequential(
                nn.Linear(final_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Softplus()  # Ensure positive uncertainty
            )
        
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through the model.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge connectivity [2, num_edges]
            batch: Batch assignment for nodes (for batched graphs)
            
        Returns:
            Concentration predictions, optionally with uncertainty
        """
        # Encode input features
        h = self.feature_encoder(x)
        
        # Apply GNN layers with residual connections
        for i, gnn_layer in enumerate(self.gnn_layers):
            h_new = gnn_layer(h, edge_index)
            h_new = F.relu(h_new)
            
            # Residual connection (adjust dimensions if needed)
            if i == 0:
                h = h_new
            else:
                h = h + h_new
                
        # Global attention for capturing long-range dependencies
        if batch is not None:
            # Group by batch for attention
            unique_batches = torch.unique(batch)
            h_attended = torch.zeros_like(h)
            
            for b in unique_batches:
                mask = batch == b
                h_batch = h[mask].unsqueeze(0)  # [1, num_nodes_in_batch, hidden_dim]
                h_batch_attended = self.global_attention(h_batch).squeeze(0)
                h_attended[mask] = h_batch_attended
                
            h = h_attended
        else:
            # Single graph case
            h = self.global_attention(h.unsqueeze(0)).squeeze(0)
        
        # Output prediction
        concentration_pred = self.output_layers(h).squeeze(-1)
        
        # Return with uncertainty if Bayesian
        if self.use_bayesian:
            uncertainty = self.uncertainty_head(h).squeeze(-1)
            return concentration_pred, uncertainty
        else:
            return concentration_pred
    
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        num_samples: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prediction with uncertainty estimation using Monte Carlo dropout.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            batch: Batch assignment
            num_samples: Number of MC samples
            
        Returns:
            Mean prediction and uncertainty (std)
        """
        self.train()  # Enable dropout for MC sampling
        
        predictions = []
        for _ in range(num_samples):
            with torch.no_grad():
                pred = self.forward(x, edge_index, batch)
                if isinstance(pred, tuple):
                    pred = pred[0]  # Take mean if Bayesian
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        mean_pred = torch.mean(predictions, dim=0)
        std_pred = torch.std(predictions, dim=0)
        
        self.eval()  # Back to eval mode
        
        return mean_pred, std_pred


class ConcentrationDataset(torch.utils.data.Dataset):
    """
    Dataset class for concentration prediction with graph data.
    """
    
    def __init__(self, graph_data: dict, transform_targets: bool = True):
        """
        Initialize dataset.
        
        Args:
            graph_data: Graph data dictionary from preprocessing
            transform_targets: Whether targets are already transformed
        """
        self.features = graph_data['features']
        self.targets = graph_data['targets']
        self.edge_index = torch.tensor(graph_data['edge_index'], dtype=torch.long)
        self.time_indices = graph_data['time_indices']
        self.transform_targets = transform_targets
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        """
        Get a single graph sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Graph data object
        """
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        
        return Data(
            x=x,
            edge_index=self.edge_index,
            y=y,
            time_idx=self.time_indices[idx]
        )


def test_model():
    """Test the BlitzConcGNN model with synthetic data."""
    
    # Create synthetic graph data
    num_nodes = 100
    input_dim = 18
    
    # Random features and edge connectivity
    x = torch.randn(num_nodes, input_dim)
    edge_index = torch.randint(0, num_nodes, (2, 200))  # Random edges
    
    # Initialize model
    model = BlitzConcGNN(
        input_dim=input_dim,
        hidden_dim=64,
        num_layers=3,
        attention_heads=4,
        use_bayesian=True
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        output = model(x, edge_index)
        
        if isinstance(output, tuple):
            pred, uncertainty = output
            print(f"Predictions shape: {pred.shape}")
            print(f"Uncertainty shape: {uncertainty.shape}")
            print(f"Mean prediction: {pred.mean().item():.6f}")
            print(f"Mean uncertainty: {uncertainty.mean().item():.6f}")
        else:
            print(f"Predictions shape: {output.shape}")
            print(f"Mean prediction: {output.mean().item():.6f}")
    
    # Test uncertainty estimation
    mean_pred, std_pred = model.predict_with_uncertainty(x, edge_index, num_samples=5)
    print(f"MC uncertainty - Mean: {std_pred.mean().item():.6f}, Max: {std_pred.max().item():.6f}")


if __name__ == "__main__":
    test_model()