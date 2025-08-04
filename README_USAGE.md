# AI-Enhanced Groundwater Management Platform

An advanced machine learning platform for groundwater concentration prediction with specialized handling of extremely imbalanced data. Designed to improve R2 scores from 0.59-0.60 to >0.7 for concentration data spanning 13 orders of magnitude.

## 🚀 Key Features

### Advanced Data Processing
- **ConcentrationTransformer**: 5 transformation methods for extreme value ranges
- **18-dimensional features**: Spatiotemporal feature engineering
- **Imbalance handling**: Purpose-built for 75% near-zero, 5% significant values

### Specialized Loss Functions
- **Focal MSE**: Focus learning on high-concentration samples
- **Balanced MSE**: Inverse frequency weighting
- **Quantile Loss**: Robust regression across concentration ranges
- **Adaptive Wing**: Combined L1/L2 loss with adaptive thresholds

### Enhanced Evaluation
- **Stratified metrics**: Separate evaluation by concentration levels
- **Distribution-aware**: Log-scale R2, order-of-magnitude errors
- **Weighted performance**: Emphasis on critical high-concentration samples

### Simplified Neural Architecture
- **BlitzConcGNN**: Single-path Graph Neural Network
- **Attention mechanisms**: Multi-head attention for spatial relationships
- **Bayesian uncertainty**: Optional uncertainty quantification

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/liufan612/AI-Enhanced-Groundwater-Management-Platform.git
cd AI-Enhanced-Groundwater-Management-Platform

# Install dependencies
pip install -r requirements.txt

# Setup the platform
python main.py setup
```

## 🎯 Quick Start

### 1. Validate Installation
```bash
python main.py validate
```

### 2. Run Tests
```bash
python tests/test_platform.py
```

### 3. Start Training
```bash
python main.py train
```

### 4. Custom Configuration
Edit `config.yaml` to adjust:
- Model architecture parameters
- Loss function weights
- Training hyperparameters
- Data processing options

## 🏗️ Architecture

### Project Structure
```
├── src/
│   ├── data/           # Data preprocessing and transformation
│   ├── models/         # Neural network architectures
│   ├── losses/         # Specialized loss functions
│   ├── metrics/        # Evaluation metrics
│   ├── training/       # Training pipeline
│   └── utils/          # Utility functions
├── tests/              # Comprehensive test suite
├── config.yaml         # Configuration file
├── main.py            # Main entry point
└── requirements.txt   # Dependencies
```

### Data Flow
1. **Raw Data** → ConcentrationTransformer → **Transformed Features**
2. **Graph Construction** → 18-dimensional spatiotemporal features
3. **Model Training** → CombinedConcLoss → **Optimized Weights**
4. **Evaluation** → Stratified metrics → **Performance Assessment**

## 🔧 Configuration

### Model Configuration
```yaml
model_config:
  input_features: 18        # 14 base + 2 head + 2 concentration
  hidden_dim: 64           # Hidden layer dimension
  num_layers: 3            # Number of encoding layers
  attention_heads: 4       # Multi-head attention
  dropout: 0.1            # Dropout probability
```

### Loss Function Weights
```yaml
training_config:
  loss_weights:
    focal_weight: 0.3      # Focus on hard samples
    balanced_weight: 0.3   # Frequency balancing
    quantile_weight: 0.2   # Robust regression
    adaptive_wing_weight: 0.2  # Adaptive thresholding
```

## 📊 Performance Monitoring

### Key Metrics
- **Overall R2**: General prediction accuracy
- **High Concentration R2**: Performance on critical samples (>0.17)
- **Stratified RMSE**: Error analysis by concentration level
- **Order-of-Magnitude Accuracy**: Log-scale prediction precision

### Training Progress
Monitor training with:
- Real-time loss decomposition
- Stratified validation metrics
- Early stopping based on R2 improvement
- Model checkpointing at best performance

## 🧪 Advanced Usage

### Custom Transformations
```python
from src.data.preprocessing import ConcentrationTransformer

# Initialize transformer with custom method
transformer = ConcentrationTransformer(
    method='arcsinh',  # or 'log_transform', 'quantile_normal', etc.
    epsilon=1e-12,
    clip_outliers=True
)

# Fit and transform data
transformer.fit(concentration_data)
transformed_data = transformer.transform(concentration_data)
```

### Custom Loss Functions
```python
from src.losses.imbalanced_losses import ImbalancedRegressionLoss

# Initialize specialized loss
loss_fn = ImbalancedRegressionLoss(
    method='focal_mse',
    alpha=2.0,
    gamma=2.0
)
```

### Uncertainty Estimation
```python
from src.models.blitz_conc_gnn import BlitzConcGNN

# Initialize Bayesian model
model = BlitzConcGNN(use_bayesian=True)

# Get predictions with uncertainty
mean_pred, uncertainty = model.predict_with_uncertainty(
    x, edge_index, num_samples=10
)
```

## 📈 Expected Performance

### Target Metrics
- **Overall R2**: >0.7 (improvement from 0.59-0.60)
- **High Concentration R2**: >0.8
- **Order-of-Magnitude Accuracy**: >90% within 1 order
- **Training Stability**: Consistent convergence in <50 epochs

### Benchmarking
The platform handles:
- 13 orders of magnitude in concentration values
- 75% near-zero samples (≤7.2e-06)
- 5% high-value samples (>0.17)
- Complex spatiotemporal dependencies

## 🔬 Research Applications

### Groundwater Management
- Contaminant plume prediction
- Risk assessment for water supplies
- Remediation strategy optimization
- Long-term monitoring planning

### Machine Learning Research
- Imbalanced regression techniques
- Graph neural networks for spatiotemporal data
- Uncertainty quantification in environmental modeling
- Multi-scale feature engineering

## 🤝 Contributing

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests
python tests/test_platform.py

# Check code style
# Add linting tools as needed
```

### Adding New Components
1. **Transformations**: Extend `ConcentrationTransformer`
2. **Loss Functions**: Add methods to `ImbalancedRegressionLoss`
3. **Metrics**: Enhance `compute_imbalanced_metrics`
4. **Models**: Modify `BlitzConcGNN` architecture

## 📋 Requirements

### System Requirements
- Python 3.8+
- PyTorch 1.12+
- PyTorch Geometric 2.3+
- 8GB+ RAM recommended
- GPU optional (CUDA support included)

### Data Requirements
- MODFLOW simulation outputs
- Hydraulic head time series
- Concentration measurements
- Spatial coordinate data

## 🐛 Troubleshooting

### Common Issues
1. **Memory errors**: Reduce batch size in `config.yaml`
2. **Convergence issues**: Adjust learning rate and loss weights
3. **Data loading errors**: Check file paths in configuration
4. **GPU issues**: Set device to 'cpu' in training arguments

### Performance Optimization
- Use GPU acceleration when available
- Increase batch size for faster training
- Adjust model complexity based on dataset size
- Use early stopping to prevent overfitting

## 📄 License

This project is part of the AI-Enhanced Groundwater Management Platform research initiative.

## 📧 Contact

For questions, issues, or contributions, please open an issue on GitHub or contact the development team.

---

**Built with ❤️ for advancing groundwater management through AI**