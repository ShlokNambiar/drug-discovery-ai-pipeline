"""
Evaluation metrics for drug discovery models.
"""

import numpy as np
import torch
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    accuracy_score
)
from scipy.stats import pearsonr, spearmanr
from typing import Dict, Optional


def compute_regression_metrics(y_true: np.ndarray, 
                               y_pred: np.ndarray,
                               prefix: str = "") -> Dict[str, float]:
    """
    Compute regression metrics.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        prefix: Prefix for metric names
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    metrics[f"{prefix}rmse"] = rmse
    
    # MAE
    mae = mean_absolute_error(y_true, y_pred)
    metrics[f"{prefix}mae"] = mae
    
    # R²
    r2 = r2_score(y_true, y_pred)
    metrics[f"{prefix}r2"] = r2
    
    # Pearson correlation
    if len(y_true) > 1:
        pearson_corr, pearson_p = pearsonr(y_true.flatten(), y_pred.flatten())
        metrics[f"{prefix}pearson"] = pearson_corr
        metrics[f"{prefix}pearson_p"] = pearson_p
    
    # Spearman correlation
    if len(y_true) > 1:
        spearman_corr, spearman_p = spearmanr(y_true.flatten(), y_pred.flatten())
        metrics[f"{prefix}spearman"] = spearman_corr
        metrics[f"{prefix}spearman_p"] = spearman_p
    
    return metrics


def compute_classification_metrics(y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   y_prob: Optional[np.ndarray] = None,
                                   prefix: str = "") -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        y_true: Ground truth labels (binary)
        y_pred: Predicted labels (binary)
        y_prob: Predicted probabilities (optional, for AUROC/AUPRC)
        prefix: Prefix for metric names
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    metrics[f"{prefix}accuracy"] = accuracy
    
    # AUROC and AUPRC (if probabilities provided)
    if y_prob is not None:
        try:
            # Handle multi-label case
            if len(y_true.shape) > 1 and y_true.shape[1] > 1:
                # Compute per-task metrics
                aurocs = []
                auprcs = []
                
                for i in range(y_true.shape[1]):
                    # Skip if all labels are the same
                    if len(np.unique(y_true[:, i])) > 1:
                        auroc = roc_auc_score(y_true[:, i], y_prob[:, i])
                        auprc = average_precision_score(y_true[:, i], y_prob[:, i])
                        aurocs.append(auroc)
                        auprcs.append(auprc)
                
                if aurocs:
                    metrics[f"{prefix}auroc"] = np.mean(aurocs)
                    metrics[f"{prefix}auprc"] = np.mean(auprcs)
            else:
                # Single task
                if len(np.unique(y_true)) > 1:
                    auroc = roc_auc_score(y_true, y_prob)
                    auprc = average_precision_score(y_true, y_prob)
                    metrics[f"{prefix}auroc"] = auroc
                    metrics[f"{prefix}auprc"] = auprc
        except Exception as e:
            print(f"Warning: Could not compute AUROC/AUPRC: {e}")
    
    return metrics


def compute_binding_affinity_metrics(y_true: torch.Tensor,
                                     y_pred: torch.Tensor) -> Dict[str, float]:
    """
    Compute metrics specific to binding affinity prediction.
    
    Args:
        y_true: Ground truth affinity scores
        y_pred: Predicted affinity scores
        
    Returns:
        Dictionary of metrics
    """
    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()
    
    return compute_regression_metrics(y_true_np, y_pred_np)


def compute_admet_metrics(toxicity_true: torch.Tensor,
                         toxicity_pred: torch.Tensor,
                         toxicity_prob: torch.Tensor,
                         solubility_true: torch.Tensor,
                         solubility_pred: torch.Tensor,
                         permeability_true: torch.Tensor,
                         permeability_pred: torch.Tensor) -> Dict[str, float]:
    """
    Compute metrics for ADMET prediction.
    
    Args:
        toxicity_true: Ground truth toxicity labels
        toxicity_pred: Predicted toxicity labels
        toxicity_prob: Predicted toxicity probabilities
        solubility_true: Ground truth solubility
        solubility_pred: Predicted solubility
        permeability_true: Ground truth permeability
        permeability_pred: Predicted permeability
        
    Returns:
        Dictionary of all metrics
    """
    metrics = {}
    
    # Convert to numpy
    toxicity_true_np = toxicity_true.detach().cpu().numpy()
    toxicity_pred_np = (toxicity_pred > 0.5).float().detach().cpu().numpy()
    toxicity_prob_np = toxicity_prob.detach().cpu().numpy()
    
    solubility_true_np = solubility_true.detach().cpu().numpy()
    solubility_pred_np = solubility_pred.detach().cpu().numpy()
    
    permeability_true_np = permeability_true.detach().cpu().numpy()
    permeability_pred_np = permeability_pred.detach().cpu().numpy()
    
    # Toxicity metrics
    tox_metrics = compute_classification_metrics(
        toxicity_true_np,
        toxicity_pred_np,
        toxicity_prob_np,
        prefix="toxicity_"
    )
    metrics.update(tox_metrics)
    
    # Solubility metrics
    sol_metrics = compute_regression_metrics(
        solubility_true_np,
        solubility_pred_np,
        prefix="solubility_"
    )
    metrics.update(sol_metrics)
    
    # Permeability metrics
    perm_metrics = compute_regression_metrics(
        permeability_true_np,
        permeability_pred_np,
        prefix="permeability_"
    )
    metrics.update(perm_metrics)
    
    return metrics

