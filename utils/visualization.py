"""
Visualization utilities for uncertainty analysis.
Plots reliability diagrams, uncertainty distributions, and sample comparisons.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.gridspec import GridSpec


sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)


def plot_reliability_diagram(bin_data, title='Reliability Diagram', save_path=None):
    """
    Plot reliability diagram showing calibration.
    
    Args:
        bin_data: Dictionary with confidences, accuracies, counts
        title: Plot title
        save_path: Optional path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    confidences = bin_data['confidences']
    accuracies = bin_data['accuracies']
    counts = bin_data['counts']
    
    # Reliability diagram
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
    ax1.bar(confidences, accuracies, width=0.06, alpha=0.7, 
            edgecolor='black', label='Model')
    ax1.set_xlabel('Confidence', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Confidence histogram
    ax2.bar(confidences, counts, width=0.06, alpha=0.7, 
            edgecolor='black', color='steelblue')
    ax2.set_xlabel('Confidence', fontsize=12)
    ax2.set_ylabel('Number of Samples', fontsize=12)
    ax2.set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_uncertainty_distribution(uncertainties, labels=None, save_path=None):
    """
    Plot distributions of different uncertainty metrics.
    
    Args:
        uncertainties: Dictionary with uncertainty metrics
        labels: Optional true labels for correct/incorrect split
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = ['predictive_entropy', 'mutual_information', 
               'variance', 'std_max_prob']
    titles = ['Predictive Entropy\n(Total Uncertainty)', 
              'Mutual Information\n(Epistemic Uncertainty)',
              'Variance', 'Std of Max Probability']
    
    for ax, metric, title in zip(axes.flat, metrics, titles):
        if metric in uncertainties:
            values = uncertainties[metric]
            
            if labels is not None and 'predicted_class' in uncertainties:
                # Split by correct/incorrect predictions
                predictions = uncertainties['predicted_class']
                correct = predictions == labels
                
                ax.hist(values[correct], bins=50, alpha=0.6, 
                       label='Correct', color='green', density=True)
                ax.hist(values[~correct], bins=50, alpha=0.6, 
                       label='Incorrect', color='red', density=True)
                ax.legend()
            else:
                ax.hist(values, bins=50, alpha=0.7, color='steelblue', 
                       edgecolor='black')
            
            ax.set_xlabel(title, fontsize=11)
            ax.set_ylabel('Density', fontsize=11)
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('Uncertainty Metrics Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_uncertainty_vs_accuracy(uncertainties, labels, save_path=None):
    """
    Plot accuracy as a function of uncertainty threshold.
    
    Args:
        uncertainties: Dictionary with uncertainty metrics
        labels: True labels
        save_path: Optional path to save figure
    """
    predictions = uncertainties['predicted_class']
    entropy = uncertainties['predictive_entropy']
    
    # Sort by entropy
    sorted_idx = np.argsort(entropy)
    sorted_predictions = predictions[sorted_idx]
    sorted_labels = labels[sorted_idx]
    
    # Compute cumulative accuracy
    coverages = np.linspace(0.1, 1.0, 50)
    accuracies = []
    
    for coverage in coverages:
        n_samples = int(len(predictions) * coverage)
        selected = sorted_predictions[:n_samples]
        selected_labels = sorted_labels[:n_samples]
        acc = (selected == selected_labels).mean()
        accuracies.append(acc)
    
    plt.figure(figsize=(10, 6))
    plt.plot(coverages * 100, np.array(accuracies) * 100, 
             linewidth=2, marker='o', markersize=4)
    plt.axhline(y=(predictions == labels).mean() * 100, 
                color='r', linestyle='--', label='Overall Accuracy')
    plt.xlabel('Coverage (%)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Selective Prediction: Accuracy vs Coverage', 
              fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_sample_predictions(images, predictions, uncertainties, labels, 
                           n_samples=10, save_path=None):
    """
    Visualize sample predictions with uncertainty scores.
    
    Args:
        images: Input images [N, C, H, W]
        predictions: Predicted probabilities [N, num_classes]
        uncertainties: Dictionary with uncertainty metrics
        labels: True labels [N]
        n_samples: Number of samples to plot
        save_path: Optional path to save figure
    """
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Select samples with varying uncertainty
    entropy = uncertainties['predictive_entropy']
    idx = np.linspace(0, len(entropy) - 1, n_samples, dtype=int)
    idx = np.argsort(entropy)[idx]
    
    fig = plt.figure(figsize=(15, 3 * ((n_samples + 4) // 5)))
    gs = GridSpec(((n_samples + 4) // 5), 5, figure=fig)
    
    for i, sample_idx in enumerate(idx):
        ax = fig.add_subplot(gs[i // 5, i % 5])
        
        # Denormalize image
        img = images[sample_idx].transpose(1, 2, 0)
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        img = img * std + mean
        img = np.clip(img, 0, 1)
        
        ax.imshow(img)
        ax.axis('off')
        
        pred_class = predictions[sample_idx].argmax()
        true_class = labels[sample_idx]
        confidence = predictions[sample_idx].max()
        unc = entropy[sample_idx]
        
        color = 'green' if pred_class == true_class else 'red'
        title = f"Pred: {class_names[pred_class]}\n"
        title += f"True: {class_names[true_class]}\n"
        title += f"Conf: {confidence:.2f} | Unc: {unc:.2f}"
        
        ax.set_title(title, fontsize=9, color=color, fontweight='bold')
    
    plt.suptitle('Sample Predictions with Uncertainty', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparison(results_dict, metric='ece', save_path=None):
    """
    Compare multiple methods on a given metric.
    
    Args:
        results_dict: Dictionary mapping method names to results
        metric: Metric to compare ('ece', 'accuracy', 'brier_score')
        save_path: Optional path to save figure
    """
    methods = list(results_dict.keys())
    values = [results_dict[m][metric] for m in methods]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, values, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Color bars
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(methods)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    plt.ylabel(metric.upper(), fontsize=12)
    plt.title(f'Method Comparison: {metric.upper()}', 
              fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (method, value) in enumerate(zip(methods, values)):
        plt.text(i, value, f'{value:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_ood_detection(id_uncertainties, ood_uncertainties, save_path=None):
    """
    Plot uncertainty distributions for in-distribution vs OOD data.
    
    Args:
        id_uncertainties: Uncertainties for in-distribution data
        ood_uncertainties: Uncertainties for OOD data
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Predictive entropy
    ax = axes[0]
    ax.hist(id_uncertainties['predictive_entropy'], bins=50, alpha=0.6,
            label='In-Distribution', color='blue', density=True)
    ax.hist(ood_uncertainties['predictive_entropy'], bins=50, alpha=0.6,
            label='Out-of-Distribution', color='red', density=True)
    ax.set_xlabel('Predictive Entropy', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('OOD Detection via Entropy', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Max probability
    ax = axes[1]
    ax.hist(id_uncertainties['max_probability'], bins=50, alpha=0.6,
            label='In-Distribution', color='blue', density=True)
    ax.hist(ood_uncertainties['max_probability'], bins=50, alpha=0.6,
            label='Out-of-Distribution', color='red', density=True)
    ax.set_xlabel('Max Probability', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('OOD Detection via Confidence', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
