"""Utilities package for data loading, metrics, and visualization."""

from .data_loader import get_cifar10_loaders, get_ood_loader, NoisyCIFAR10
from .calibration import (compute_calibration_metrics, expected_calibration_error,
                          brier_score, reliability_diagram_data)
from .uncertainty_metrics import (compute_all_uncertainties, predictive_entropy,
                                  mutual_information, identify_uncertain_samples)

# Visualization imports are optional to avoid matplotlib dependency issues
try:
    from .visualization import (plot_reliability_diagram, plot_uncertainty_distribution,
                               plot_uncertainty_vs_accuracy, plot_comparison,
                               plot_ood_detection)
    _HAS_VISUALIZATION = True
except ImportError:
    _HAS_VISUALIZATION = False

__all__ = [
    'get_cifar10_loaders', 'get_ood_loader', 'NoisyCIFAR10',
    'compute_calibration_metrics', 'expected_calibration_error',
    'brier_score', 'reliability_diagram_data',
    'compute_all_uncertainties', 'predictive_entropy',
    'mutual_information', 'identify_uncertain_samples'
]

if _HAS_VISUALIZATION:
    __all__.extend([
        'plot_reliability_diagram', 'plot_uncertainty_distribution',
        'plot_uncertainty_vs_accuracy', 'plot_comparison', 'plot_ood_detection'
    ])
