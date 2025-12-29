"""
GPU-optimized evaluation script with batch processing for faster inference.
"""

import torch
import argparse
import numpy as np
import os
import time

from models.cnn_model import CIFAR10CNN
from models.mc_dropout import MCDropoutPredictor
from models.ensemble import DeepEnsemble
from utils.data_loader import get_cifar10_loaders, get_ood_loader
from utils.calibration import compute_calibration_metrics, reliability_diagram_data
from utils.uncertainty_metrics import compute_all_uncertainties, identify_uncertain_samples

# Optional visualization imports
try:
    from utils.visualization import (plot_reliability_diagram, plot_uncertainty_distribution,
                                    plot_uncertainty_vs_accuracy, plot_comparison, 
                                    plot_ood_detection)
    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    print("Warning: Visualization not available due to matplotlib dependency issues")


class FastMCDropoutPredictor:
    """
    Optimized MC Dropout predictor with batch processing and mixed precision.
    """
    
    def __init__(self, model, n_samples=30, device='cuda'):
        self.model = model
        self.n_samples = n_samples
        self.device = device
        
    def predict_batch_fast(self, dataloader):
        """
        Fast batch prediction with optimizations.
        """
        self.model.eval()
        self.model.enable_dropout()
        
        all_predictions = []
        all_labels = []
        all_samples = []
        
        print(f'Running MC Dropout with {self.n_samples} samples...')
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(dataloader):
                inputs = inputs.to(self.device, non_blocking=True)
                batch_size = inputs.size(0)
                
                # Pre-allocate tensor for all samples
                batch_predictions = torch.zeros(self.n_samples, batch_size, 10, 
                                              device=self.device, dtype=torch.float16)
                
                # Perform T stochastic forward passes with mixed precision
                for t in range(self.n_samples):
                    with torch.cuda.amp.autocast():
                        logits = self.model(inputs, mc_dropout=True)
                        probs = torch.softmax(logits, dim=1)
                        batch_predictions[t] = probs.half()
                
                # Convert back to float32 and move to CPU
                batch_predictions = batch_predictions.float().cpu()
                all_samples.append(batch_predictions)
                
                # Mean prediction across T samples
                mean_pred = batch_predictions.mean(dim=0)
                all_predictions.append(mean_pred)
                all_labels.append(labels)
                
                if (batch_idx + 1) % 10 == 0:
                    elapsed = time.time() - start_time
                    print(f'Processed {batch_idx + 1} batches in {elapsed:.2f}s')
        
        # Concatenate all batches
        predictions = torch.cat(all_predictions, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        samples = torch.cat(all_samples, dim=1).numpy()  # [T, N, num_classes]
        
        # Compute uncertainty metrics
        uncertainties = self._compute_uncertainties(samples)
        
        total_time = time.time() - start_time
        print(f'MC Dropout completed in {total_time:.2f}s')
        
        return predictions, uncertainties, labels
    
    def _compute_uncertainties(self, samples):
        """Compute uncertainty metrics efficiently."""
        # Mean prediction
        mean_pred = samples.mean(axis=0)
        
        # Vectorized uncertainty computations
        predictive_entropy = -np.sum(mean_pred * np.log(mean_pred + 1e-10), axis=1)
        entropies = -np.sum(samples * np.log(samples + 1e-10), axis=2)
        expected_entropy = entropies.mean(axis=0)
        mutual_information = predictive_entropy - expected_entropy
        variance = samples.var(axis=0).mean(axis=1)
        max_probs = samples.max(axis=2)
        std_max_prob = max_probs.std(axis=0)
        
        return {
            'predictive_entropy': predictive_entropy,
            'expected_entropy': expected_entropy,
            'mutual_information': mutual_information,
            'variance': variance,
            'std_max_prob': std_max_prob,
            'mean_prediction': mean_pred
        }


class FastDeepEnsemble:
    """
    Optimized Deep Ensemble with batch processing.
    """
    
    def __init__(self, models, device='cuda'):
        self.models = models
        self.n_models = len(models)
        self.device = device
        
        for model in self.models:
            model.to(device)
            model.eval()
    
    def predict_batch_fast(self, dataloader):
        """Fast ensemble prediction with optimizations."""
        all_predictions = []
        all_labels = []
        all_samples = []
        
        print(f'Running Deep Ensemble with {self.n_models} models...')
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(dataloader):
                inputs = inputs.to(self.device, non_blocking=True)
                batch_size = inputs.size(0)
                
                # Pre-allocate tensor for ensemble predictions
                batch_predictions = torch.zeros(self.n_models, batch_size, 10,
                                              device=self.device, dtype=torch.float16)
                
                # Get predictions from each ensemble member
                for i, model in enumerate(self.models):
                    with torch.cuda.amp.autocast():
                        logits = model(inputs, mc_dropout=False)
                        probs = torch.softmax(logits, dim=1)
                        batch_predictions[i] = probs.half()
                
                # Convert and move to CPU
                batch_predictions = batch_predictions.float().cpu()
                all_samples.append(batch_predictions)
                
                # Mean prediction across ensemble
                mean_pred = batch_predictions.mean(dim=0)
                all_predictions.append(mean_pred)
                all_labels.append(labels)
                
                if (batch_idx + 1) % 10 == 0:
                    elapsed = time.time() - start_time
                    print(f'Processed {batch_idx + 1} batches in {elapsed:.2f}s')
        
        predictions = torch.cat(all_predictions, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        samples = torch.cat(all_samples, dim=1).numpy()
        
        # Compute uncertainties
        uncertainties = self._compute_uncertainties(samples)
        
        total_time = time.time() - start_time
        print(f'Ensemble prediction completed in {total_time:.2f}s')
        
        return predictions, uncertainties, labels
    
    def _compute_uncertainties(self, samples):
        """Compute uncertainty metrics efficiently."""
        mean_pred = samples.mean(axis=0)
        predictive_entropy = -np.sum(mean_pred * np.log(mean_pred + 1e-10), axis=1)
        entropies = -np.sum(samples * np.log(samples + 1e-10), axis=2)
        expected_entropy = entropies.mean(axis=0)
        mutual_information = predictive_entropy - expected_entropy
        variance = samples.var(axis=0).mean(axis=1)
        max_probs = samples.max(axis=2)
        std_max_prob = max_probs.std(axis=0)
        
        return {
            'predictive_entropy': predictive_entropy,
            'expected_entropy': expected_entropy,
            'mutual_information': mutual_information,
            'variance': variance,
            'std_max_prob': std_max_prob,
            'mean_prediction': mean_pred
        }


def evaluate_mc_dropout_fast(model_path, test_loader, n_samples=30, device='cuda'):
    """Fast MC Dropout evaluation."""
    print(f'\nEvaluating with MC Dropout ({n_samples} samples)...')
    
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    predictor = FastMCDropoutPredictor(model, n_samples=n_samples, device=device)
    predictions, uncertainties, labels = predictor.predict_batch_fast(test_loader)
    
    calibration = compute_calibration_metrics(predictions, labels)
    
    print(f'\nMC Dropout Results:')
    print(f'Accuracy: {calibration["accuracy"]*100:.2f}%')
    print(f'ECE: {calibration["ece"]:.4f}')
    print(f'Brier Score: {calibration["brier_score"]:.4f}')
    
    return {
        'predictions': predictions,
        'uncertainties': uncertainties,
        'labels': labels,
        'calibration': calibration
    }


def evaluate_ensemble_fast(model_paths, test_loader, device='cuda'):
    """Fast Deep Ensemble evaluation."""
    print(f'\nEvaluating Deep Ensemble ({len(model_paths)} models)...')
    
    models = []
    for path in model_paths:
        model = CIFAR10CNN().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        models.append(model)
    
    ensemble = FastDeepEnsemble(models, device=device)
    predictions, uncertainties, labels = ensemble.predict_batch_fast(test_loader)
    
    calibration = compute_calibration_metrics(predictions, labels)
    
    print(f'\nDeep Ensemble Results:')
    print(f'Accuracy: {calibration["accuracy"]*100:.2f}%')
    print(f'ECE: {calibration["ece"]:.4f}')
    print(f'Brier Score: {calibration["brier_score"]:.4f}')
    
    return {
        'predictions': predictions,
        'uncertainties': uncertainties,
        'labels': labels,
        'calibration': calibration
    }


def main():
    parser = argparse.ArgumentParser(description='GPU-optimized uncertainty evaluation')
    parser.add_argument('--method', type=str, default='mc_dropout',
                       choices=['baseline', 'mc_dropout', 'ensemble', 'ood'],
                       help='Evaluation method')
    parser.add_argument('--model_path', type=str, default='checkpoints/baseline_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--n_models', type=int, default=5,
                       help='Number of ensemble models')
    parser.add_argument('--n_samples', type=int, default=30,
                       help='Number of MC Dropout samples')
    parser.add_argument('--batch_size', type=int, default=512,
                       help='Batch size for evaluation')
    parser.add_argument('--noise_level', type=float, default=0.0,
                       help='Test noise level')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load data with optimized settings
    _, test_loader, clean_test_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        noise_level=args.noise_level,
        num_workers=8
    )
    
    start_time = time.time()
    
    # Evaluate based on method
    if args.method == 'mc_dropout':
        results = evaluate_mc_dropout_fast(args.model_path, test_loader, 
                                         args.n_samples, device)
    
    elif args.method == 'ensemble':
        model_paths = [f'checkpoints/ensemble_model_{i}.pth' 
                      for i in range(args.n_models)]
        results = evaluate_ensemble_fast(model_paths, test_loader, device)
    
    total_time = time.time() - start_time
    print(f'\nTotal evaluation time: {total_time:.2f}s')
    
    # Identify uncertain samples
    if 'uncertainties' in results:
        uncertain_idx, threshold = identify_uncertain_samples(
            results['uncertainties'], threshold_percentile=70
        )
        print(f'\nIdentified {len(uncertain_idx)} uncertain samples (30% most uncertain)')
        print(f'Uncertainty threshold: {threshold:.4f}')


if __name__ == '__main__':
    main()