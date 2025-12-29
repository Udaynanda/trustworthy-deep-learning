"""
Comprehensive analysis script comparing all methods.
Generates comparison plots and detailed metrics report.
"""

import torch
import numpy as np
import argparse
import os
import json

from models.cnn_model import CIFAR10CNN
from models.mc_dropout import MCDropoutPredictor
from models.ensemble import DeepEnsemble
from utils.data_loader import get_cifar10_loaders
from utils.calibration import compute_calibration_metrics
from utils.uncertainty_metrics import compute_all_uncertainties, selective_prediction_accuracy

# Optional visualization imports
try:
    from utils.visualization import plot_comparison
    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    print("Warning: Visualization not available due to matplotlib dependency issues")


def analyze_all_methods(baseline_path, ensemble_paths, test_loader, device='cuda'):
    """
    Compare baseline, MC Dropout, and Deep Ensemble.
    
    Returns:
        Dictionary with results for all methods
    """
    results = {}
    
    # 1. Baseline
    print('\n' + '='*60)
    print('Evaluating Baseline Model')
    print('='*60)
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load(baseline_path, map_location=device))
    model.eval()
    
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs, mc_dropout=False)
            probs = torch.softmax(outputs, dim=1)
            all_preds.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())
    
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    
    results['baseline'] = compute_calibration_metrics(preds, labels)
    print(f"Accuracy: {results['baseline']['accuracy']*100:.2f}%")
    print(f"ECE: {results['baseline']['ece']:.4f}")
    
    # 2. MC Dropout
    print('\n' + '='*60)
    print('Evaluating MC Dropout (30 samples)')
    print('='*60)
    mc_predictor = MCDropoutPredictor(model, n_samples=30, device=device)
    mc_preds, mc_unc, mc_labels = mc_predictor.predict(test_loader)
    
    results['mc_dropout'] = compute_calibration_metrics(mc_preds, mc_labels)
    results['mc_dropout']['uncertainties'] = mc_unc
    print(f"Accuracy: {results['mc_dropout']['accuracy']*100:.2f}%")
    print(f"ECE: {results['mc_dropout']['ece']:.4f}")
    
    # 3. Deep Ensemble
    print('\n' + '='*60)
    print(f'Evaluating Deep Ensemble ({len(ensemble_paths)} models)')
    print('='*60)
    models = []
    for path in ensemble_paths:
        m = CIFAR10CNN().to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        models.append(m)
    
    ensemble = DeepEnsemble(models, device=device)
    ens_preds, ens_unc, ens_labels = ensemble.predict(test_loader)
    
    results['ensemble'] = compute_calibration_metrics(ens_preds, ens_labels)
    results['ensemble']['uncertainties'] = ens_unc
    print(f"Accuracy: {results['ensemble']['accuracy']*100:.2f}%")
    print(f"ECE: {results['ensemble']['ece']:.4f}")
    
    # Selective prediction analysis
    print('\n' + '='*60)
    print('Selective Prediction Analysis (70% coverage)')
    print('='*60)
    
    for method in ['mc_dropout', 'ensemble']:
        if 'uncertainties' in results[method]:
            unc = results[method]['uncertainties']
            pred_labels = unc['mean_prediction'].argmax(axis=1)
            acc, _ = selective_prediction_accuracy(
                pred_labels, labels, unc, coverage=0.7
            )
            results[method]['selective_acc_70'] = acc
            print(f"{method.upper()}: {acc*100:.2f}%")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Comprehensive analysis')
    parser.add_argument('--baseline', type=str, 
                       default='checkpoints/baseline_model.pth',
                       help='Path to baseline model')
    parser.add_argument('--n_ensemble', type=int, default=5,
                       help='Number of ensemble models')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--noise_level', type=float, default=0.0)
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Load data
    _, test_loader, _ = get_cifar10_loaders(
        batch_size=args.batch_size,
        noise_level=args.noise_level
    )
    
    # Get ensemble paths
    ensemble_paths = [f'checkpoints/ensemble_model_{i}.pth' 
                     for i in range(args.n_ensemble)]
    
    # Check if models exist
    if not os.path.exists(args.baseline):
        print(f"Error: Baseline model not found at {args.baseline}")
        print("Please train models first using train.py")
        return
    
    # Run analysis
    results = analyze_all_methods(args.baseline, ensemble_paths, 
                                  test_loader, device)
    
    # Print summary
    print('\n' + '='*60)
    print('SUMMARY COMPARISON')
    print('='*60)
    print(f"{'Method':<20} {'Accuracy':<12} {'ECE':<12} {'Brier':<12}")
    print('-'*60)
    
    for method in ['baseline', 'mc_dropout', 'ensemble']:
        acc = results[method]['accuracy'] * 100
        ece = results[method]['ece']
        brier = results[method]['brier_score']
        print(f"{method.upper():<20} {acc:<12.2f} {ece:<12.4f} {brier:<12.4f}")
    
    # Save results
    os.makedirs('results', exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    results_json = {}
    for method, data in results.items():
        results_json[method] = {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in data.items()
            if k not in ['uncertainties', 'bin_data']
        }
    
    with open('results/comparison_metrics.json', 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\nResults saved to results/comparison_metrics.json")
    
    # Generate comparison plots
    if HAS_VISUALIZATION:
        print("\nGenerating comparison plots...")
        for metric in ['ece', 'accuracy', 'brier_score']:
            plot_comparison(results, metric=metric, 
                           save_path=f'results/comparison_{metric}.png')
        print("Comparison plots saved!")
    else:
        print("\nSkipping visualization due to matplotlib dependency issues")


if __name__ == '__main__':
    main()
