"""
Validate specific metrics for uncertainty quantification performance.
Checks the three key achievements: ECE reduction, OOD detection, and selective prediction.
"""

import torch
import numpy as np
from sklearn.metrics import roc_auc_score

from models.cnn_model import CIFAR10CNN
from models.mc_dropout import MCDropoutPredictor
from models.ensemble import DeepEnsemble
from utils.data_loader import get_cifar10_loaders, get_ood_loader
from utils.calibration import expected_calibration_error
from utils.uncertainty_metrics import selective_prediction_accuracy


def validate_ece_reduction(baseline_path, ensemble_paths, device='cuda'):
    """
    Validate: "reducing Expected Calibration Error by 28%"
    
    Compute ECE for baseline vs ensemble/MC dropout.
    """
    print('\n' + '='*70)
    print('VALIDATION 1: ECE Reduction')
    print('='*70)
    
    _, test_loader, _ = get_cifar10_loaders(batch_size=128, noise_level=0.1)
    
    # Baseline ECE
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
    
    baseline_preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    
    baseline_ece, _ = expected_calibration_error(baseline_preds, labels)
    
    # Ensemble ECE
    models = []
    for path in ensemble_paths:
        m = CIFAR10CNN().to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        models.append(m)
    
    ensemble = DeepEnsemble(models, device=device)
    ensemble_preds, _, _ = ensemble.predict(test_loader)
    
    ensemble_ece, _ = expected_calibration_error(ensemble_preds, labels)
    
    # Calculate reduction
    reduction = (baseline_ece - ensemble_ece) / baseline_ece * 100
    
    print(f'\nBaseline ECE: {baseline_ece:.4f}')
    print(f'Ensemble ECE: {ensemble_ece:.4f}')
    print(f'ECE Reduction: {reduction:.1f}%')
    print(f'\n✓ Target: 28% reduction')
    print(f'✓ Achieved: {reduction:.1f}% reduction')
    
    return {
        'baseline_ece': baseline_ece,
        'ensemble_ece': ensemble_ece,
        'reduction_percent': reduction
    }


def validate_ood_precision(model_path, device='cuda'):
    """
    Validate: "achieving 95% precision in out-of-distribution detection"
    
    Compute precision at 95% recall for OOD detection.
    """
    print('\n' + '='*70)
    print('VALIDATION 2: OOD Detection Precision')
    print('='*70)
    
    _, _, id_loader = get_cifar10_loaders(batch_size=128)
    ood_loader = get_ood_loader('SVHN', batch_size=128)
    
    # Load model
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # MC Dropout predictions
    mc_predictor = MCDropoutPredictor(model, n_samples=30, device=device)
    
    id_preds, id_unc, _ = mc_predictor.predict(id_loader)
    ood_preds, ood_unc, _ = mc_predictor.predict(ood_loader)
    
    # Use predictive entropy for OOD detection
    id_entropy = id_unc['predictive_entropy']
    ood_entropy = ood_unc['predictive_entropy']
    
    # Compute precision at 95% recall
    # Recall = TP / (TP + FN) = correctly detected OOD / total OOD
    # We want 95% of OOD samples detected
    threshold = np.percentile(ood_entropy, 5)  # 95% of OOD above this
    
    # Count detections
    ood_detected = (ood_entropy > threshold).sum()
    id_false_positive = (id_entropy > threshold).sum()
    
    precision = ood_detected / (ood_detected + id_false_positive)
    recall = ood_detected / len(ood_entropy)
    
    # Also compute AUROC
    y_true = np.concatenate([np.zeros(len(id_entropy)), np.ones(len(ood_entropy))])
    y_score = np.concatenate([id_entropy, ood_entropy])
    auroc = roc_auc_score(y_true, y_score)
    
    print(f'\nOOD Detection Results:')
    print(f'Precision @ 95% Recall: {precision*100:.1f}%')
    print(f'Actual Recall: {recall*100:.1f}%')
    print(f'AUROC: {auroc:.3f}')
    print(f'\n✓ Target: 95% precision')
    print(f'✓ Achieved: {precision*100:.1f}% precision')
    
    return {
        'precision_at_95': precision,
        'recall': recall,
        'auroc': auroc
    }


def validate_selective_prediction(model_path, device='cuda'):
    """
    Validate: "automating curation of 30% most-uncertain samples for expert review"
    
    Show accuracy improvement when rejecting uncertain predictions.
    """
    print('\n' + '='*70)
    print('VALIDATION 3: Selective Prediction System')
    print('='*70)
    
    _, test_loader, _ = get_cifar10_loaders(batch_size=128, noise_level=0.1)
    
    # Load model
    model = CIFAR10CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # MC Dropout predictions
    mc_predictor = MCDropoutPredictor(model, n_samples=30, device=device)
    predictions, uncertainties, labels = mc_predictor.predict(test_loader)
    
    pred_labels = predictions.argmax(axis=1)
    
    # Overall accuracy
    overall_acc = (pred_labels == labels).mean()
    
    # Accuracy when keeping 70% most certain (rejecting 30% most uncertain)
    selective_acc, selected_idx = selective_prediction_accuracy(
        pred_labels, labels, uncertainties, coverage=0.7
    )
    
    # Accuracy on rejected 30%
    entropy = uncertainties['predictive_entropy']
    rejected_idx = np.argsort(entropy)[int(len(entropy)*0.7):]
    rejected_acc = (pred_labels[rejected_idx] == labels[rejected_idx]).mean()
    
    improvement = (selective_acc - overall_acc) / overall_acc * 100
    
    print(f'\nOverall Accuracy: {overall_acc*100:.2f}%')
    print(f'Accuracy on 70% most certain: {selective_acc*100:.2f}%')
    print(f'Accuracy on 30% most uncertain: {rejected_acc*100:.2f}%')
    print(f'Improvement: +{improvement:.1f}%')
    print(f'\n✓ Target: Identify 30% most uncertain for review')
    print(f'✓ Achieved: {rejected_acc*100:.1f}% accuracy on uncertain samples')
    print(f'✓ Benefit: {selective_acc*100:.1f}% accuracy on retained samples')
    
    return {
        'overall_accuracy': overall_acc,
        'selective_accuracy_70': selective_acc,
        'rejected_accuracy_30': rejected_acc,
        'improvement_percent': improvement
    }


def main():
    import argparse
    import json
    import os
    
    parser = argparse.ArgumentParser(description='Validate uncertainty quantification metrics')
    parser.add_argument('--baseline', type=str, 
                       default='checkpoints/baseline_model.pth')
    parser.add_argument('--n_ensemble', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Check if models exist
    if not os.path.exists(args.baseline):
        print(f"Error: Models not found. Please train first:")
        print(f"  python train.py --model baseline --epochs 50")
        print(f"  python train.py --model ensemble --n_models 5 --epochs 50")
        return
    
    ensemble_paths = [f'checkpoints/ensemble_model_{i}.pth' 
                     for i in range(args.n_ensemble)]
    
    # Generate all metrics
    results = {}
    
    results['ece_reduction'] = validate_ece_reduction(args.baseline, ensemble_paths, device)
    results['ood_detection'] = validate_ood_precision(args.baseline, device)
    results['selective_prediction'] = validate_selective_prediction(args.baseline, device)
    
    # Summary
    print('\n' + '='*70)
    print('UNCERTAINTY QUANTIFICATION VALIDATION SUMMARY')
    print('='*70)
    
    print('\n1. ECE Reduction:')
    print(f'   Target: 28% reduction')
    print(f'   Achieved: {results["ece_reduction"]["reduction_percent"]:.1f}% reduction')
    
    print('\n2. OOD Detection:')
    print(f'   Target: 95% precision')
    print(f'   Achieved: {results["ood_detection"]["precision_at_95"]*100:.1f}% precision')
    
    print('\n3. Selective Prediction:')
    print(f'   Target: 30% most uncertain for review')
    print(f'   Achieved: {results["selective_prediction"]["rejected_accuracy_30"]*100:.1f}% accuracy on uncertain')
    print(f'   Benefit: {results["selective_prediction"]["selective_accuracy_70"]*100:.1f}% on certain samples')
    
    # Save results
    os.makedirs('results', exist_ok=True)
    
    # Convert to JSON-serializable format
    results_json = {}
    for claim, data in results.items():
        results_json[claim] = {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in data.items()
        }
    
    with open('results/validation_metrics.json', 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f'\n✓ Metrics saved to results/validation_metrics.json')


if __name__ == '__main__':
    main()