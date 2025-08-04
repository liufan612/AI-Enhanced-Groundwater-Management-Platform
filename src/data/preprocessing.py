"""
Data preprocessing and transformation modules for groundwater concentration data.
Handles extremely imbalanced concentration distributions spanning 13 orders of magnitude.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import QuantileTransformer, PowerTransformer
from sklearn.base import BaseEstimator, TransformerMixin
import warnings
from typing import Optional, Union, Literal


class ConcentrationTransformer(BaseEstimator, TransformerMixin):
    """
    Transformer for highly imbalanced concentration data spanning multiple orders of magnitude.
    
    Supports multiple transformation methods optimized for concentration data where:
    - 75% of data are near 0 (≤7.2e-06)
    - Only 5% have significant values (>0.17)
    - Data spans ~13 orders of magnitude (1e-13 to 8.0)
    """
    
    def __init__(
        self, 
        method: Literal['log_transform', 'quantile_normal', 'quantile_uniform', 'box_cox', 'arcsinh'] = 'log_transform',
        epsilon: float = 1e-12,
        clip_outliers: bool = True,
        outlier_percentile: float = 99.9
    ):
        """
        Initialize concentration transformer.
        
        Args:
            method: Transformation method to use
            epsilon: Small constant to avoid log(0)
            clip_outliers: Whether to clip extreme outliers
            outlier_percentile: Percentile threshold for outlier clipping
        """
        self.method = method
        self.epsilon = epsilon
        self.clip_outliers = clip_outliers
        self.outlier_percentile = outlier_percentile
        
        # Fitted parameters
        self.fitted_ = False
        self.data_min_ = None
        self.data_max_ = None
        self.outlier_threshold_ = None
        self.transformer_ = None
        self.lambda_ = None  # For Box-Cox
        
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """
        Fit transformer to concentration data.
        
        Args:
            X: Concentration data array
            y: Ignored, for sklearn compatibility
            
        Returns:
            self: Fitted transformer
        """
        X = np.asarray(X).flatten()
        
        # Store data statistics
        self.data_min_ = np.min(X)
        self.data_max_ = np.max(X)
        
        # Calculate outlier threshold if needed
        if self.clip_outliers:
            self.outlier_threshold_ = np.percentile(X, self.outlier_percentile)
            
        # Initialize method-specific transformers
        if self.method == 'quantile_normal':
            self.transformer_ = QuantileTransformer(
                output_distribution='normal',
                n_quantiles=min(1000, len(X)),
                subsample=min(100000, len(X))
            )
            # Fit on preprocessed data
            X_prep = self._preprocess(X)
            self.transformer_.fit(X_prep.reshape(-1, 1))
            
        elif self.method == 'quantile_uniform':
            self.transformer_ = QuantileTransformer(
                output_distribution='uniform',
                n_quantiles=min(1000, len(X)),
                subsample=min(100000, len(X))
            )
            X_prep = self._preprocess(X)
            self.transformer_.fit(X_prep.reshape(-1, 1))
            
        elif self.method == 'box_cox':
            # Find optimal lambda for Box-Cox transformation
            X_prep = self._preprocess(X)
            X_positive = X_prep + np.abs(np.min(X_prep)) + self.epsilon
            try:
                _, self.lambda_ = stats.boxcox(X_positive)
            except:
                self.lambda_ = 0.0  # Fallback to log transform
                
        self.fitted_ = True
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform concentration data.
        
        Args:
            X: Concentration data to transform
            
        Returns:
            Transformed data
        """
        if not self.fitted_:
            raise ValueError("Transformer must be fitted before transform")
            
        X = np.asarray(X)
        original_shape = X.shape
        X_flat = X.flatten()
        
        # Apply transformation based on method
        if self.method == 'log_transform':
            X_transformed = self._log_transform(X_flat)
        elif self.method == 'quantile_normal':
            X_prep = self._preprocess(X_flat)
            X_transformed = self.transformer_.transform(X_prep.reshape(-1, 1)).flatten()
        elif self.method == 'quantile_uniform':
            X_prep = self._preprocess(X_flat)
            X_transformed = self.transformer_.transform(X_prep.reshape(-1, 1)).flatten()
        elif self.method == 'box_cox':
            X_transformed = self._box_cox_transform(X_flat)
        elif self.method == 'arcsinh':
            X_transformed = self._arcsinh_transform(X_flat)
        else:
            raise ValueError(f"Unknown transformation method: {self.method}")
            
        return X_transformed.reshape(original_shape)
        
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inverse transform data back to original scale.
        
        Args:
            X: Transformed data
            
        Returns:
            Data in original scale
        """
        if not self.fitted_:
            raise ValueError("Transformer must be fitted before inverse_transform")
            
        X = np.asarray(X)
        original_shape = X.shape
        X_flat = X.flatten()
        
        # Apply inverse transformation
        if self.method == 'log_transform':
            X_orig = self._inverse_log_transform(X_flat)
        elif self.method == 'quantile_normal':
            X_prep = self.transformer_.inverse_transform(X_flat.reshape(-1, 1)).flatten()
            X_orig = self._inverse_preprocess(X_prep)
        elif self.method == 'quantile_uniform':
            X_prep = self.transformer_.inverse_transform(X_flat.reshape(-1, 1)).flatten()
            X_orig = self._inverse_preprocess(X_prep)
        elif self.method == 'box_cox':
            X_orig = self._inverse_box_cox_transform(X_flat)
        elif self.method == 'arcsinh':
            X_orig = self._inverse_arcsinh_transform(X_flat)
        else:
            raise ValueError(f"Unknown transformation method: {self.method}")
            
        return X_orig.reshape(original_shape)
        
    def _preprocess(self, X: np.ndarray) -> np.ndarray:
        """Apply basic preprocessing before main transformation."""
        X_prep = X.copy()
        
        # Clip outliers if specified
        if self.clip_outliers and self.outlier_threshold_ is not None:
            X_prep = np.clip(X_prep, None, self.outlier_threshold_)
            
        return X_prep
        
    def _inverse_preprocess(self, X: np.ndarray) -> np.ndarray:
        """Inverse of basic preprocessing."""
        return X.copy()
        
    def _log_transform(self, X: np.ndarray) -> np.ndarray:
        """Log transformation with epsilon for zero handling."""
        X_prep = self._preprocess(X)
        return np.log(X_prep + self.epsilon)
        
    def _inverse_log_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse log transformation."""
        result = np.exp(X) - self.epsilon
        return np.maximum(result, 0)  # Ensure non-negative values
        
    def _arcsinh_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse hyperbolic sine transformation (handles negative values well)."""
        X_prep = self._preprocess(X)
        return np.arcsinh(X_prep / self.epsilon)
        
    def _inverse_arcsinh_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse arcsinh transformation."""
        return np.sinh(X) * self.epsilon
        
    def _box_cox_transform(self, X: np.ndarray) -> np.ndarray:
        """Box-Cox transformation."""
        X_prep = self._preprocess(X)
        X_positive = X_prep + np.abs(np.min(X_prep)) + self.epsilon
        
        if self.lambda_ == 0:
            return np.log(X_positive)
        else:
            return (np.power(X_positive, self.lambda_) - 1) / self.lambda_
            
    def _inverse_box_cox_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse Box-Cox transformation."""
        if self.lambda_ == 0:
            X_positive = np.exp(X)
        else:
            X_positive = np.power(self.lambda_ * X + 1, 1 / self.lambda_)
            
        return X_positive - self.epsilon - np.abs(self.data_min_)


def build_spatiotemporal_graph(
    head_data: np.ndarray,
    conc_data: np.ndarray,
    coordinates: np.ndarray,
    time_steps: int = 3,
    concentration_transformer: Optional[ConcentrationTransformer] = None,
    neighbor_radius: float = 1000.0
) -> dict:
    """
    Build spatiotemporal graph with integrated concentration data transformation.
    
    Creates 18-dimensional features: 14 base + 2 head (t-1, t-2) + 2 concentration (t-1, t-2)
    
    Args:
        head_data: Hydraulic head data [time, nodes]
        conc_data: Concentration data [time, nodes] 
        coordinates: Node coordinates [nodes, 2]
        time_steps: Number of temporal steps to include
        concentration_transformer: Optional transformer for concentration data
        neighbor_radius: Radius for spatial neighbor identification
        
    Returns:
        Dictionary containing graph data and features
    """
    n_times, n_nodes = head_data.shape
    
    # Transform concentration data if transformer provided
    if concentration_transformer is not None:
        conc_data_transformed = concentration_transformer.transform(conc_data)
    else:
        conc_data_transformed = conc_data
    
    # Build spatial adjacency based on distance
    from scipy.spatial.distance import cdist
    distances = cdist(coordinates, coordinates)
    adjacency = (distances <= neighbor_radius) & (distances > 0)
    edge_index = np.array(np.where(adjacency))
    
    # Build features for each time step
    graph_data = {
        'edge_index': edge_index,
        'coordinates': coordinates,
        'distances': distances,
        'features': [],
        'targets': [],
        'time_indices': []
    }
    
    for t in range(time_steps, n_times):
        # Base features (14 dimensions - example spatial/temporal features)
        base_features = np.column_stack([
            coordinates,  # 2D coordinates (2 features)
            head_data[t],  # Current head (1 feature)
            np.gradient(head_data[t]),  # Head gradient (1 feature)
            coordinates[:, 0] * coordinates[:, 1],  # Spatial interaction (1 feature)
            np.sqrt(coordinates[:, 0]**2 + coordinates[:, 1]**2),  # Distance from origin (1 feature)
            np.full(n_nodes, np.sin(2 * np.pi * t / 365)),  # Seasonal component (1 feature)
            np.full(n_nodes, np.cos(2 * np.pi * t / 365)),  # Seasonal component (1 feature)
            np.full(n_nodes, t),  # Time index (1 feature)
            np.full(n_nodes, t % 30),  # Monthly cycle (1 feature)
            np.full(n_nodes, t % 7),  # Weekly cycle (1 feature)
            np.full(n_nodes, np.std(head_data[max(0, t-30):t+1], axis=0) if t > 0 else 1.0),  # Recent head variability (1 feature)
            np.full(n_nodes, np.mean(head_data[max(0, t-30):t+1], axis=0)),  # Recent head mean (1 feature)
            np.full(n_nodes, np.var(conc_data_transformed[max(0, t-30):t+1], axis=0) if t > 0 else 1.0),  # Recent concentration variability (1 feature)
        ])  # Total: 14 features
        
        # Previous time step features: head (t-1, t-2) and concentration (t-1, t-2)
        prev_features = np.column_stack([
            head_data[t-1],  # Head at t-1
            head_data[t-2] if t >= 2 else np.zeros(n_nodes),  # Head at t-2
            conc_data_transformed[t-1],  # Concentration at t-1
            conc_data_transformed[t-2] if t >= 2 else np.zeros(n_nodes),  # Concentration at t-2
        ])
        
        # Combine to 18-dimensional features
        features = np.column_stack([base_features, prev_features])
        
        graph_data['features'].append(features)
        graph_data['targets'].append(conc_data[t])  # Original scale for targets
        graph_data['time_indices'].append(t)
    
    return graph_data


class DataProcessor:
    """Main data processing class for groundwater management."""
    
    def __init__(self, config: dict):
        """
        Initialize data processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.concentration_transformer = ConcentrationTransformer(
            method='log_transform',  # Default, can be configured
            epsilon=1e-12,
            clip_outliers=True
        )
        
    def load_and_process_data(self) -> dict:
        """
        Load and process all data for training.
        
        Returns:
            Processed data dictionary
        """
        # Load observation data
        obs_data = pd.read_csv(self.config['data_config']['obs_file'])
        
        # Load MODFLOW outputs (simplified example)
        import h5py
        with h5py.File(self.config['data_config']['model_dir'] + '/' + 
                      self.config['data_config']['centers_file'], 'r') as f:
            coordinates = f['coordinates'][:]
            
        # Generate synthetic data for demonstration (replace with actual MODFLOW reading)
        n_nodes = len(coordinates)
        n_times = 100
        
        # Simulate highly imbalanced concentration data
        np.random.seed(42)
        conc_data = np.random.lognormal(-10, 3, (n_times, n_nodes))
        # Make 75% of data very small
        mask_low = np.random.random((n_times, n_nodes)) < 0.75
        conc_data[mask_low] = np.random.uniform(1e-13, 7.2e-06, np.sum(mask_low))
        
        # Simulate head data
        head_data = np.random.normal(100, 10, (n_times, n_nodes))
        
        # Fit and transform concentration data
        self.concentration_transformer.fit(conc_data.flatten())
        
        # Build spatiotemporal graph
        graph_data = build_spatiotemporal_graph(
            head_data=head_data,
            conc_data=conc_data,
            coordinates=coordinates,
            concentration_transformer=self.concentration_transformer
        )
        
        return {
            'graph_data': graph_data,
            'concentration_transformer': self.concentration_transformer,
            'coordinates': coordinates,
            'obs_data': obs_data
        }