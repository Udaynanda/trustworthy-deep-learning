"""
Uncertainty quantification metrics.
Computes predictive entropy, mutual information, and variance-based measures.
"""

import numpy as np


def predictive_entropy(predictions):
    """
    Compute predictive entropy (total uncertainty).
    
    H[y|x,D] = -sum(p(y|x,D) * log(p(y|x,D)))
    
    Args:
        predictions: Mean predictions [N, num_classes]
    
    Returns:
        entropy: Predictive entropy [N]
    """
    return -np.sum(predictions * np.log(predictions + 1e-10), axis=1)


def expected_entropy(samples):
    """
    Compute expected entropy (aleatoric uncertainty).
    
    E[H[y|x,theta]] = E[-sum(p(y|x,theta) * log(p(y|x,theta)))]
    
    Args:
        samples: Predictions from T samples [T, N, num_classes]
    
    Returns:
        expected_ent: Expected entropy [N]
    """
    entropies = -np.sum(samples * np.log(samples + 1e-10), axis=2)  # [T, N]
    return entropies.mean(axis=0)


def mutual_information(predictions, samples):
    """
    Compute mutual information (epistemic uncertainty).
    
    I[y;theta|x,D] = H[y|x,D] - E[H[y|x,theta]]
    
    Args:
        predictions: Mean predictions [N, num_classes]
        samples: Predictions from T samples [T, N, num_classes]
    
    Returns:
        mi: Mutual information [N]
    """
    pred_ent = predictive_entropy(predictions)
    exp_ent = expected_entropy(samples)
    return pred_ent - exp_ent


def variation_ratio(predictions):
    """
    Compute variation ratio (1 - frequency of most common prediction).
    
    Args:
        predictions: Mean predictions [N, num_classes]
    
    Returns:
        vr: Variation ratio [N]
    """
    max_prob = predictions.max(axis=1)
    return 1 - max_prob


def confidence_interval(samples, confidence=0.95):
    """
    Compute confidence intervals for predictions.
    
    Args:
        samples: Predictions from T samples [T, N, num_classes]
        confidence: Confidence level (default 0.95)
    
    Returns:
        lower, upper: Lower and upper bounds [N, num_classes]
    """
    alpha = (1 - confidence) / 2
    lower = np.percentile(samples, alpha * 100, axis=0)
    upper = np.percentile(samples, (1 - alpha) * 100, axis=0)
    return lower, upper


def compute_all_uncertainties(predictions, samples=None):
    """
    Compute all uncertainty metrics.
    
    Args:
        predictions: Mean predictions [N, num_classes]
        samples: Optional predictions from T samples [T, N, num_classes]
    
    Returns:
        Dictionary with all uncertainty metrics
    """
    uncertainties = {
        'predictive_entropy': predictive_entropy(predictions),
        'variation_ratio': variation_ratio(predictions),
        'max_probability': predictions.max(axis=1),
        'predicted_class': predictions.argmax(axis=1)
    }
    
    if samples is not None:
        uncertainties['expected_entropy'] = expected_entropy(samples)
        uncertainties['mutual_information'] = mutual_information(predictions, samples)
        uncertainties['variance'] = samples.var(axis=0).mean(axis=1)
        uncertainties['std_max_prob'] = samples.max(axis=2).std(axis=0)
    
    return uncertainties


def identify_uncertain_samples(uncertainties, threshold_percentile=70):
    """
    Identify most uncertain samples based on predictive entropy.
    
    Args:
        uncertainties: Dictionary with uncertainty metrics
        threshold_percentile: Percentile threshold for uncertainty
    
    Returns:
        uncertain_idx: Indices of uncertain samples
        threshold: Uncertainty threshold used
    """
    entropy = uncertainties['predictive_entropy']
    threshold = np.percentile(entropy, threshold_percentile)
    uncertain_idx = np.where(entropy >= threshold)[0]
    return uncertain_idx, threshold


def selective_prediction_accuracy(predictions, labels, uncertainties, 
                                  coverage=0.7):
    """
    Compute accuracy when rejecting most uncertain predictions.
    
    Args:
        predictions: Predicted class labels [N]
        labels: True labels [N]
        uncertainties: Dictionary with uncertainty metrics
        coverage: Fraction of samples to keep (0.7 = keep 70% most certain)
    
    Returns:
        accuracy: Accuracy on selected samples
        selected_idx: Indices of selected samples
    """
    entropy = uncertainties['predictive_entropy']
    n_select = int(len(predictions) * coverage)
    
    # Select samples with lowest uncertainty
    selected_idx = np.argsort(entropy)[:n_select]
    
    correct = (predictions[selected_idx] == labels[selected_idx]).sum()
    accuracy = correct / n_select
    
    return accuracy, selected_idx
