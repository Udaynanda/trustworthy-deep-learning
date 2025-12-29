"""
Monte Carlo Dropout implementation for uncertainty quantification.
Performs multiple stochastic forward passes to estimate predictive distribution.
"""

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class MCDropoutPredictor:
    """
    Monte Carlo Dropout predictor for uncertainty estimation.
    
    Performs T stochastic forward passes with dropout enabled,
    collecting predictions to estimate epistemic uncertainty.
    """
    
    def __init__(self, model, n_samples=30, device='cuda'):
        """
        Args:
            model: Neural network with dropout layers
            n_samples: Number of stochastic forward passes (T)
            device: Device to run inference on
        """
        self.model = model
        self.n_samples = n_samples
        self.device = device
        
    def predict(self, dataloader, return_logits=False):
        """
        Perform MC Dropout prediction on a dataset.
        
        Args:
            dataloader: DataLoader for input data
            return_logits: If True, return logits instead of probabilities
        
        Returns:
            predictions: Mean predictions [N, num_classes]
            uncertainties: Dictionary with uncertainty metrics
            labels: Ground truth labels [N]
        """
        self.model.eval()
        self.model.enable_dropout()  # Keep dropout active
        
        all_predictions = []
        all_labels = []
        all_samples = []  # Store all T predictions for each input
        
        with torch.no_grad():
            for inputs, labels in tqdm(dataloader, desc="MC Dropout Inference"):
                inputs = inputs.to(self.device)
                batch_predictions = []
                
                # Perform T stochastic forward passes
                for _ in range(self.n_samples):
                    logits = self.model(inputs, mc_dropout=True)
                    if return_logits:
                        batch_predictions.append(logits.cpu())
                    else:
                        probs = F.softmax(logits, dim=1)
                        batch_predictions.append(probs.cpu())
                
                # Stack predictions: [T, batch_size, num_classes]
                batch_predictions = torch.stack(batch_predictions)
                all_samples.append(batch_predictions)
                
                # Mean prediction across T samples
                mean_pred = batch_predictions.mean(dim=0)
                all_predictions.append(mean_pred)
                all_labels.append(labels)
        
        # Concatenate all batches
        predictions = torch.cat(all_predictions, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        samples = torch.cat(all_samples, dim=1).numpy()  # [T, N, num_classes]
        
        # Compute uncertainty metrics
        uncertainties = self._compute_uncertainties(samples)
        
        return predictions, uncertainties, labels
    
    def _compute_uncertainties(self, samples):
        """
        Compute various uncertainty metrics from MC samples.
        
        Args:
            samples: Predictions from T forward passes [T, N, num_classes]
        
        Returns:
            Dictionary with uncertainty metrics
        """
        # Mean prediction
        mean_pred = samples.mean(axis=0)  # [N, num_classes]
        
        # Predictive entropy (total uncertainty)
        predictive_entropy = -np.sum(mean_pred * np.log(mean_pred + 1e-10), axis=1)
        
        # Expected entropy (aleatoric uncertainty)
        entropies = -np.sum(samples * np.log(samples + 1e-10), axis=2)  # [T, N]
        expected_entropy = entropies.mean(axis=0)  # [N]
        
        # Mutual information (epistemic uncertainty)
        mutual_information = predictive_entropy - expected_entropy
        
        # Variance over predictions
        variance = samples.var(axis=0).mean(axis=1)  # [N]
        
        # Standard deviation of max probability
        max_probs = samples.max(axis=2)  # [T, N]
        std_max_prob = max_probs.std(axis=0)  # [N]
        
        return {
            'predictive_entropy': predictive_entropy,
            'expected_entropy': expected_entropy,
            'mutual_information': mutual_information,
            'variance': variance,
            'std_max_prob': std_max_prob,
            'mean_prediction': mean_pred
        }
    
    def predict_single(self, input_tensor):
        """
        Predict with uncertainty for a single input.
        
        Args:
            input_tensor: Single input [1, C, H, W] or [C, H, W]
        
        Returns:
            mean_pred: Mean prediction probabilities
            uncertainty_dict: Uncertainty metrics for this input
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        
        input_tensor = input_tensor.to(self.device)
        self.model.eval()
        self.model.enable_dropout()
        
        predictions = []
        with torch.no_grad():
            for _ in range(self.n_samples):
                logits = self.model(input_tensor, mc_dropout=True)
                probs = F.softmax(logits, dim=1)
                predictions.append(probs.cpu())
        
        predictions = torch.stack(predictions).squeeze().numpy()  # [T, num_classes]
        mean_pred = predictions.mean(axis=0)
        
        # Compute uncertainties
        pred_entropy = -np.sum(mean_pred * np.log(mean_pred + 1e-10))
        variance = predictions.var(axis=0).mean()
        std_max = predictions.max(axis=1).std()
        
        uncertainty_dict = {
            'predictive_entropy': pred_entropy,
            'variance': variance,
            'std_max_prob': std_max
        }
        
        return mean_pred, uncertainty_dict
