"""
Calibration metrics and reliability analysis.
Implements ECE, Brier score, and reliability diagrams.
"""

import numpy as np
from sklearn.metrics import log_loss


def expected_calibration_error(predictions, labels, n_bins=15):
    """
    Compute Expected Calibration Error (ECE).
    
    ECE measures the difference between confidence and accuracy.
    Lower is better (0 = perfectly calibrated).
    
    Args:
        predictions: Predicted probabilities [N, num_classes]
        labels: True labels [N]
        n_bins: Number of bins for calibration
    
    Returns:
        ece: Expected Calibration Error
        bin_data: Dictionary with binning information
    """
    confidences = predictions.max(axis=1)
    predicted_labels = predictions.argmax(axis=1)
    accuracies = (predicted_labels == labels).astype(float)
    
    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    bin_data = {
        'accuracies': [],
        'confidences': [],
        'counts': []
    }
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
            bin_data['accuracies'].append(accuracy_in_bin)
            bin_data['confidences'].append(avg_confidence_in_bin)
            bin_data['counts'].append(in_bin.sum())
        else:
            bin_data['accuracies'].append(0)
            bin_data['confidences'].append(0)
            bin_data['counts'].append(0)
    
    return ece, bin_data


def maximum_calibration_error(predictions, labels, n_bins=15):
    """
    Compute Maximum Calibration Error (MCE).
    
    MCE is the maximum difference between confidence and accuracy across bins.
    
    Args:
        predictions: Predicted probabilities [N, num_classes]
        labels: True labels [N]
        n_bins: Number of bins
    
    Returns:
        mce: Maximum Calibration Error
    """
    confidences = predictions.max(axis=1)
    predicted_labels = predictions.argmax(axis=1)
    accuracies = (predicted_labels == labels).astype(float)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    calibration_errors = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        
        if in_bin.sum() > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            calibration_errors.append(np.abs(avg_confidence_in_bin - accuracy_in_bin))
    
    mce = max(calibration_errors) if calibration_errors else 0.0
    return mce


def brier_score(predictions, labels):
    """
    Compute Brier score (mean squared error of probabilities).
    
    Lower is better. Measures both calibration and refinement.
    
    Args:
        predictions: Predicted probabilities [N, num_classes]
        labels: True labels [N]
    
    Returns:
        brier: Brier score
    """
    num_classes = predictions.shape[1]
    one_hot_labels = np.eye(num_classes)[labels]
    return np.mean(np.sum((predictions - one_hot_labels) ** 2, axis=1))


def negative_log_likelihood(predictions, labels):
    """
    Compute negative log-likelihood (cross-entropy loss).
    
    Args:
        predictions: Predicted probabilities [N, num_classes]
        labels: True labels [N]
    
    Returns:
        nll: Negative log-likelihood
    """
    return log_loss(labels, predictions)


def compute_calibration_metrics(predictions, labels, n_bins=15):
    """
    Compute all calibration metrics.
    
    Args:
        predictions: Predicted probabilities [N, num_classes]
        labels: True labels [N]
        n_bins: Number of bins for ECE/MCE
    
    Returns:
        Dictionary with all calibration metrics
    """
    ece, bin_data = expected_calibration_error(predictions, labels, n_bins)
    mce = maximum_calibration_error(predictions, labels, n_bins)
    brier = brier_score(predictions, labels)
    nll = negative_log_likelihood(predictions, labels)
    
    # Accuracy
    predicted_labels = predictions.argmax(axis=1)
    accuracy = (predicted_labels == labels).mean()
    
    return {
        'ece': ece,
        'mce': mce,
        'brier_score': brier,
        'nll': nll,
        'accuracy': accuracy,
        'bin_data': bin_data
    }


def reliability_diagram_data(predictions, labels, n_bins=10):
    """
    Prepare data for reliability diagram plotting.
    
    Args:
        predictions: Predicted probabilities [N, num_classes]
        labels: True labels [N]
        n_bins: Number of bins
    
    Returns:
        Dictionary with bin confidences, accuracies, and counts
    """
    confidences = predictions.max(axis=1)
    predicted_labels = predictions.argmax(axis=1)
    accuracies = (predicted_labels == labels).astype(float)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    
    bin_confidences = []
    bin_accuracies = []
    bin_counts = []
    
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        
        if in_bin.sum() > 0:
            bin_confidences.append(confidences[in_bin].mean())
            bin_accuracies.append(accuracies[in_bin].mean())
            bin_counts.append(in_bin.sum())
        else:
            bin_confidences.append(bin_centers[i])
            bin_accuracies.append(0)
            bin_counts.append(0)
    
    return {
        'confidences': np.array(bin_confidences),
        'accuracies': np.array(bin_accuracies),
        'counts': np.array(bin_counts),
        'bin_centers': bin_centers
    }
