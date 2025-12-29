# Uncertainty-Aware Neural Networks for Noisy Data

**Monte Carlo Dropout and Deep Ensembles for Uncertainty Quantification**

## Overview

This project implements uncertainty quantification techniques for deep learning models using CIFAR-10 with synthetic noise corruption. While true Bayesian inference provides principled uncertainty estimates, it is computationally prohibitive for modern deep networks. This implementation explores two practical approximation methods that achieve similar benefits with significantly lower computational cost:

- **Monte Carlo Dropout**: Approximates Bayesian inference by treating dropout as a variational distribution
- **Deep Ensembles**: Captures model uncertainty through multiple independently trained networks
- **Baseline CNN**: Standard deterministic neural network for comparison

The project demonstrates that these approximation methods can effectively quantify both epistemic (model) and aleatoric (data) uncertainty while remaining computationally tractable for real-world applications.

## Technical Implementation

### Motivation for Approximation Methods
True Bayesian neural networks require computing intractable posterior distributions over network weights, making them computationally infeasible for large models. This project implements two efficient approximation methods:

1. **Monte Carlo Dropout**: Treats dropout as approximate variational inference, providing uncertainty estimates with minimal computational overhead
2. **Deep Ensembles**: Captures model uncertainty through ensemble diversity while avoiding expensive posterior sampling

### Architecture
- **Base Model**: Convolutional Neural Network with 3 conv layers and 2 fully connected layers
- **Monte Carlo Dropout**: Maintains dropout during inference with 30 stochastic forward passes
- **Deep Ensemble**: 3 independently trained models with different random initializations

### Training Configuration
- **Dataset**: CIFAR-10 with Gaussian noise (σ=0.1) and 5% label corruption
- **Optimization**: AdamW optimizer with cosine annealing learning rate schedule
- **Infrastructure**: GPU-optimized with distributed training and mixed precision
- **Hardware Requirements**: NVIDIA GPUs with CUDA support (CPU execution not supported)

### Uncertainty Metrics
- **Predictive Entropy**: Measures overall prediction uncertainty
- **Mutual Information**: Captures epistemic (model) uncertainty
- **Variance**: Quantifies prediction variability across samples/models
- **Expected Calibration Error**: Assesses confidence calibration quality

## Results

### Model Performance
| Method | Accuracy | ECE | Brier Score | NLL |
|--------|----------|-----|-------------|-----|
| Baseline | 67.93% | 0.0864 | 0.444 | 1.013 |
| MC Dropout | 67.78% | 0.0300 | 0.435 | 0.971 |
| Deep Ensemble | 67.36% | 0.0488 | 0.439 | 1.015 |

### Uncertainty Quantification Results
- **Calibration Improvement**: 65% reduction in Expected Calibration Error using Monte Carlo Dropout
- **Selective Prediction**: 88.3% accuracy on 70% most certain predictions vs 50.7% on 30% most uncertain
- **Performance Gain**: 14.7% improvement when rejecting uncertain predictions
- **OOD Detection**: 60.6% precision at 95% recall for out-of-distribution samples

### Key Findings
- Monte Carlo Dropout significantly improves model calibration while maintaining accuracy
- Uncertainty-based selective prediction effectively identifies problematic samples
- Deep Ensembles provide robust uncertainty estimates with slight computational overhead
- Both methods successfully decompose epistemic and aleatoric uncertainty components

## Project Structure

```
.
├── models/
│   ├── cnn_model.py          # Base CNN architecture
│   ├── mc_dropout.py         # Monte Carlo Dropout implementation
│   └── ensemble.py           # Deep Ensemble implementation
├── utils/
│   ├── data_loader.py        # CIFAR-10 with noise injection
│   ├── uncertainty_metrics.py # Entropy, MI, variance calculations
│   ├── calibration.py        # ECE, Brier score, reliability diagrams
│   └── visualization.py      # Plotting utilities
├── scripts/
│   └── run_uncertainty_analysis.slurm # Complete training pipeline
├── results/
│   ├── comparison_metrics.json # Performance comparison across methods
│   └── validation_metrics.json # Uncertainty quantification validation
├── train.py                  # Main training script
├── evaluate.py               # Evaluation and uncertainty quantification
├── analyze_results.py        # Comprehensive comparison
├── validate_metrics.py       # Performance validation
├── setup.sh                  # Environment setup
└── prepare_data.py           # Data preparation
```

**Note**: The `checkpoints/`, `logs/`, and `data/` directories are created during runtime and are not included in the repository. The `results/` folder contains sample experimental results from our runs. Model checkpoints and training logs are environment-specific and can be regenerated.

## Usage

### Requirements
- **Hardware**: NVIDIA GPU with CUDA support
- **Software**: PyTorch with CUDA, NumPy, Matplotlib, Scikit-learn

### On TAMU HPRC Grace Cluster
```bash
# Setup environment and download data
./setup.sh

# Run complete analysis
sbatch scripts/run_uncertainty_analysis.slurm
```

### Local GPU Machine
```bash
# Install dependencies
pip install torch torchvision numpy matplotlib seaborn scikit-learn tqdm

# Prepare data
python prepare_data.py

# Train models
python train.py --model baseline --epochs 50
python train.py --model ensemble --n_models 3 --epochs 50

# Evaluate uncertainty methods
python evaluate.py --method mc_dropout --n_samples 30
python evaluate.py --method ensemble --n_models 3

# Generate analysis
python analyze_results.py
```

**Note**: This project requires GPU hardware due to mixed precision training and distributed computing optimizations. CPU execution is not supported.

## Applications

This uncertainty quantification framework is applicable to:
- **Medical Diagnosis**: Identifying cases requiring expert review
- **Autonomous Systems**: Safety-critical decision making under uncertainty
- **Quality Control**: Automated detection of uncertain predictions
- **Active Learning**: Sample selection for labeling efficiency

## References

- Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning
- Lakshminarayanan, B. et al. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles
- Guo, C. et al. (2017). On Calibration of Modern Neural Networks
