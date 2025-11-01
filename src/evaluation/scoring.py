"""
Combined scoring pipeline for drug candidate ranking.
"""

import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class DrugCandidate:
    """Data class for drug candidate."""
    smiles: str
    protein_seq: str
    binding_affinity: float
    toxicity_prob: np.ndarray
    solubility: float
    permeability: float
    combined_score: float = 0.0


class CombinedScorer:
    """
    Combined scoring system for drug candidates.
    
    Computes a final score based on:
    - Binding affinity (higher is better for KIBA, but we want lower binding energy)
    - Toxicity (lower is better)
    - Solubility (higher is better)
    - Permeability (higher is better)
    """
    
    def __init__(self,
                 alpha: float = 0.7,
                 beta: float = 0.3,
                 affinity_range: Tuple[float, float] = (0, 15),
                 toxicity_threshold: float = 0.5):
        """
        Args:
            alpha: Weight for binding affinity (0-1)
            beta: Weight for toxicity penalty (0-1)
            affinity_range: Expected range of affinity scores for normalization
            toxicity_threshold: Threshold for toxicity classification
        """
        self.alpha = alpha
        self.beta = beta
        self.affinity_range = affinity_range
        self.toxicity_threshold = toxicity_threshold
    
    def normalize_affinity(self, affinity: float) -> float:
        """
        Normalize affinity score to [0, 1].
        Lower affinity (stronger binding) gets higher score.
        
        Args:
            affinity: Raw affinity score
            
        Returns:
            Normalized score (0-1)
        """
        min_val, max_val = self.affinity_range
        # Invert so lower affinity = higher score
        normalized = 1 - (affinity - min_val) / (max_val - min_val)
        return np.clip(normalized, 0, 1)
    
    def compute_toxicity_score(self, toxicity_probs: np.ndarray) -> float:
        """
        Compute toxicity score from multi-task probabilities.
        
        Args:
            toxicity_probs: Array of toxicity probabilities [num_tasks]
            
        Returns:
            Aggregated toxicity score (0-1, lower is better)
        """
        # Average toxicity probability across all tasks
        avg_toxicity = np.mean(toxicity_probs)
        return avg_toxicity
    
    def compute_admet_score(self,
                           solubility: float,
                           permeability: float) -> float:
        """
        Compute ADMET score from solubility and permeability.
        
        Args:
            solubility: Solubility value
            permeability: Permeability value
            
        Returns:
            ADMET score (0-1, higher is better)
        """
        # Normalize solubility (typical range: -5 to 2)
        sol_norm = (solubility + 5) / 7
        sol_norm = np.clip(sol_norm, 0, 1)
        
        # Normalize permeability (typical range: -8 to -4)
        perm_norm = (permeability + 8) / 4
        perm_norm = np.clip(perm_norm, 0, 1)
        
        # Combine
        admet_score = (sol_norm + perm_norm) / 2
        return admet_score
    
    def compute_combined_score(self,
                              affinity: float,
                              toxicity_probs: np.ndarray,
                              solubility: float,
                              permeability: float) -> float:
        """
        Compute final combined score.
        
        Score = alpha * normalized_affinity - beta * toxicity + gamma * admet
        
        Args:
            affinity: Binding affinity score
            toxicity_probs: Toxicity probabilities
            solubility: Solubility value
            permeability: Permeability value
            
        Returns:
            Combined score (higher is better)
        """
        # Normalize components
        affinity_score = self.normalize_affinity(affinity)
        toxicity_score = self.compute_toxicity_score(toxicity_probs)
        admet_score = self.compute_admet_score(solubility, permeability)
        
        # Compute combined score
        # Remaining weight goes to ADMET
        gamma = 1 - self.alpha - self.beta
        
        combined = (
            self.alpha * affinity_score -
            self.beta * toxicity_score +
            gamma * admet_score
        )
        
        return combined
    
    def score_candidates(self,
                        candidates: List[Dict]) -> List[DrugCandidate]:
        """
        Score a list of drug candidates.
        
        Args:
            candidates: List of dictionaries containing candidate information
            
        Returns:
            List of DrugCandidate objects with scores
        """
        scored_candidates = []
        
        for cand in candidates:
            score = self.compute_combined_score(
                affinity=cand['binding_affinity'],
                toxicity_probs=cand['toxicity_prob'],
                solubility=cand['solubility'],
                permeability=cand['permeability']
            )
            
            drug_cand = DrugCandidate(
                smiles=cand['smiles'],
                protein_seq=cand.get('protein_seq', ''),
                binding_affinity=cand['binding_affinity'],
                toxicity_prob=cand['toxicity_prob'],
                solubility=cand['solubility'],
                permeability=cand['permeability'],
                combined_score=score
            )
            
            scored_candidates.append(drug_cand)
        
        return scored_candidates


def rank_candidates(candidates: List[DrugCandidate],
                   top_k: int = 20) -> pd.DataFrame:
    """
    Rank drug candidates by combined score.
    
    Args:
        candidates: List of DrugCandidate objects
        top_k: Number of top candidates to return
        
    Returns:
        DataFrame with ranked candidates
    """
    # Sort by combined score (descending)
    sorted_candidates = sorted(
        candidates,
        key=lambda x: x.combined_score,
        reverse=True
    )
    
    # Take top k
    top_candidates = sorted_candidates[:top_k]
    
    # Create DataFrame
    data = []
    for rank, cand in enumerate(top_candidates, 1):
        data.append({
            'rank': rank,
            'smiles': cand.smiles,
            'combined_score': cand.combined_score,
            'binding_affinity': cand.binding_affinity,
            'avg_toxicity': np.mean(cand.toxicity_prob),
            'solubility': cand.solubility,
            'permeability': cand.permeability,
            'num_toxic_endpoints': np.sum(cand.toxicity_prob > 0.5)
        })
    
    df = pd.DataFrame(data)
    return df


def evaluate_predictions(binding_model,
                        admet_model,
                        test_data,
                        device: str = 'cuda',
                        scorer: CombinedScorer = None) -> pd.DataFrame:
    """
    Evaluate models on test data and rank candidates.
    
    Args:
        binding_model: Trained binding affinity model
        admet_model: Trained ADMET model
        test_data: Test dataset
        device: Device to use
        scorer: CombinedScorer instance
        
    Returns:
        DataFrame with ranked candidates
    """
    if scorer is None:
        scorer = CombinedScorer()
    
    binding_model.eval()
    admet_model.eval()
    
    candidates = []
    
    with torch.no_grad():
        for batch in test_data:
            mol_graph = batch['mol_graph'].to(device)
            protein_seq = batch['protein_seq']
            smiles = batch['smiles']
            
            # Predict binding affinity
            affinity_pred = binding_model(mol_graph, protein_seq)
            
            # Predict ADMET
            admet_pred = admet_model.predict(mol_graph)
            
            # Collect candidates
            batch_size = len(smiles)
            for i in range(batch_size):
                candidates.append({
                    'smiles': smiles[i],
                    'protein_seq': protein_seq[i],
                    'binding_affinity': affinity_pred[i].item(),
                    'toxicity_prob': admet_pred['toxicity'][i].cpu().numpy(),
                    'solubility': admet_pred['solubility'][i].item(),
                    'permeability': admet_pred['permeability'][i].item()
                })
    
    # Score and rank
    scored_candidates = scorer.score_candidates(candidates)
    ranked_df = rank_candidates(scored_candidates)
    
    return ranked_df

