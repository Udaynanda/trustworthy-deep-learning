"""
Deep Ensemble implementation for uncertainty quantification.
Trains multiple models with different initializations and aggregates predictions.
"""

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class DeepEnsemble:
    """
    Deep Ensemble for robust uncertainty estimation.
    
    Maintains multiple independently trained models and aggregates
    their predictions to capture both epistemic and aleatoric uncertainty.
    """
    
    def __init__(self, models, device='cuda'):
        """
        Args:
            models: List of trained neural network models
            device: Device to run inference on
        """
        self.models = models
        self.n_models = len(models)
        self.device = device
        
        # Move all models to device and set to eval mode
        for model in self.models:
            model.to(device)
            model.eval()
    
    def predict(self, dataloader, return_logits=False):
        """
        Perform ensemble prediction on a dataset.
        
        Args:
            dataloader: DataLoader for input data
            return_logits: If True, return logits instead of probabilities
        
        Returns:
            predictions: Mean predictions across ensemble [N, num_classes]
            uncertainties: Dictionary with uncertainty metrics
            labels: Ground truth labels [N]
        """
        all_predictions = []
        all_labels = []
        all_samples = []  # Store predictions from each model
        
        with torch.no_grad():
            for inputs, labels in tqdm(dataloader, desc="Ensemble Inference"):
                inputs = inputs.to(self.device)
                batch_predictions = []
                
                # Get predictions from each ensemble member
                for model in self.models:
                    logits = model(inputs, mc_dropout=False)
                    if return_logits:
                        batch_predictions.append(logits.cpu())
                    else:
                        probs = F.softmax(logits, dim=1)
                        batch_predictions.append(probs.cpu())
                
                # Stack predictions: [n_models, batch_size, num_classes]
                batch_predictions = torch.stack(batch_predictions)
                all_samples.append(batch_predictions)
                
                # Mean prediction across ensemble
                mean_pred = batch_predictions.mean(dim=0)
                all_predictions.append(mean_pred)
                all_labels.append(labels)
        
        # Concatenate all batches
        predictions = torch.cat(all_predictions, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        samples = torch.cat(all_samples, dim=1).numpy()  # [n_models, N, num_classes]
        
        # Compute uncertainty metrics
        uncertainties = self._compute_uncertainties(samples)
        
        return predictions, uncertainties, labels
    
    def _compute_uncertainties(self, samples):
        """
        Compute uncertainty metrics from ensemble predictions.
        
        Args:
            samples: Predictions from ensemble members [n_models, N, num_classes]
        
        Returns:
            Dictionary with uncertainty metrics
        """
        # Mean prediction
        mean_pred = samples.mean(axis=0)  # [N, num_classes]
        
        # Predictive entropy (total uncertainty)
        predictive_entropy = -np.sum(mean_pred * np.log(mean_pred + 1e-10), axis=1)
        
        # Expected entropy (aleatoric uncertainty)
        entropies = -np.sum(samples * np.log(samples + 1e-10), axis=2)  # [n_models, N]
        expected_entropy = entropies.mean(axis=0)  # [N]
        
        # Mutual information (epistemic uncertainty)
        mutual_information = predictive_entropy - expected_entropy
        
        # Variance over predictions
        variance = samples.var(axis=0).mean(axis=1)  # [N]
        
        # Standard deviation of max probability
        max_probs = samples.max(axis=2)  # [n_models, N]
        std_max_prob = max_probs.std(axis=0)  # [N]
        
        # Disagreement: variance of predicted class
        predicted_classes = samples.argmax(axis=2)  # [n_models, N]
        disagreement = np.array([len(np.unique(predicted_classes[:, i])) 
                                for i in range(predicted_classes.shape[1])])
        
        return {
            'predictive_entropy': predictive_entropy,
            'expected_entropy': expected_entropy,
            'mutual_information': mutual_information,
            'variance': variance,
            'std_max_prob': std_max_prob,
            'disagreement': disagreement,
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
        
        predictions = []
        with torch.no_grad():
            for model in self.models:
                logits = model(input_tensor, mc_dropout=False)
                probs = F.softmax(logits, dim=1)
                predictions.append(probs.cpu())
        
        predictions = torch.stack(predictions).squeeze().numpy()  # [n_models, num_classes]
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
    
    @classmethod
    def load_ensemble(cls, model_class, model_paths, device='cuda', **model_kwargs):
        """
        Load ensemble from saved model checkpoints.
        
        Args:
            model_class: Class of the model architecture
            model_paths: List of paths to saved model weights
            device: Device to load models on
            **model_kwargs: Arguments for model initialization
        
        Returns:
            DeepEnsemble instance
        """
        models = []
        for path in model_paths:
            model = model_class(**model_kwargs)
            model.load_state_dict(torch.load(path, map_location=device))
            models.append(model)
        
        return cls(models, device=device)
