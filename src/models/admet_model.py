"""
Multi-task ADMET (Absorption, Distribution, Metabolism, Excretion, Toxicity) Prediction Model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List

from .molecular_encoder import GINEncoder, MPNNEncoder


class ADMETModel(nn.Module):
    """
    Multi-task model for predicting ADMET properties.
    
    Predicts:
    1. Toxicity (12 binary classification tasks from Tox21)
    2. Solubility (regression)
    3. Permeability (regression)
    """
    
    def __init__(self,
                 encoder_type: str = 'gin',
                 input_dim: int = 28,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 encoder_dropout: float = 0.2,
                 head_hidden_dims: List[int] = [512, 256],
                 head_dropout: float = 0.3,
                 num_toxicity_tasks: int = 12):
        """
        Args:
            encoder_type: Type of molecular encoder ('gin' or 'mpnn')
            input_dim: Input dimension for molecular features
            hidden_dim: Hidden dimension for encoder
            num_layers: Number of GNN layers
            encoder_dropout: Dropout for encoder
            head_hidden_dims: Hidden dimensions for task-specific heads
            head_dropout: Dropout for prediction heads
            num_toxicity_tasks: Number of toxicity classification tasks
        """
        super(ADMETModel, self).__init__()
        
        self.num_toxicity_tasks = num_toxicity_tasks
        
        # Shared molecular encoder
        if encoder_type == 'gin':
            self.encoder = GINEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=encoder_dropout,
                pooling='mean'
            )
        elif encoder_type == 'mpnn':
            self.encoder = MPNNEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=encoder_dropout,
                pooling='mean'
            )
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        
        # Task-specific heads
        
        # Toxicity head (multi-label classification)
        self.toxicity_head = self._build_head(
            input_dim=hidden_dim,
            hidden_dims=head_hidden_dims,
            output_dim=num_toxicity_tasks,
            dropout=head_dropout
        )
        
        # Solubility head (regression)
        self.solubility_head = self._build_head(
            input_dim=hidden_dim,
            hidden_dims=head_hidden_dims,
            output_dim=1,
            dropout=head_dropout
        )
        
        # Permeability head (regression)
        self.permeability_head = self._build_head(
            input_dim=hidden_dim,
            hidden_dims=head_hidden_dims,
            output_dim=1,
            dropout=head_dropout
        )
    
    def _build_head(self,
                    input_dim: int,
                    hidden_dims: List[int],
                    output_dim: int,
                    dropout: float) -> nn.Module:
        """
        Build a task-specific prediction head.
        
        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden dimensions
            output_dim: Output dimension
            dropout: Dropout probability
            
        Returns:
            Sequential model
        """
        layers = []
        current_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(current_dim, output_dim))
        
        return nn.Sequential(*layers)
    
    def forward(self, mol_graph) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            mol_graph: PyG Batch object containing molecular graphs
            
        Returns:
            Dictionary containing predictions for each task:
                - toxicity: [batch_size, num_toxicity_tasks]
                - solubility: [batch_size, 1]
                - permeability: [batch_size, 1]
        """
        # Encode molecule
        mol_emb = self.encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.batch,
            edge_attr=mol_graph.edge_attr if hasattr(mol_graph, 'edge_attr') else None
        )
        
        # Task-specific predictions
        toxicity_logits = self.toxicity_head(mol_emb)
        solubility = self.solubility_head(mol_emb)
        permeability = self.permeability_head(mol_emb)
        
        return {
            'toxicity': toxicity_logits,  # Raw logits for BCE loss
            'solubility': solubility,
            'permeability': permeability
        }
    
    def predict(self, mol_graph) -> Dict[str, torch.Tensor]:
        """
        Make predictions with appropriate activations.
        
        Args:
            mol_graph: PyG Batch object
            
        Returns:
            Dictionary with predictions (probabilities for toxicity)
        """
        outputs = self.forward(mol_graph)
        
        return {
            'toxicity': torch.sigmoid(outputs['toxicity']),  # Probabilities
            'solubility': outputs['solubility'],
            'permeability': outputs['permeability']
        }
    
    def get_embedding(self, mol_graph) -> torch.Tensor:
        """
        Get molecular embeddings.
        
        Args:
            mol_graph: PyG Batch object
            
        Returns:
            Molecular embeddings [batch_size, hidden_dim]
        """
        return self.encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.batch,
            edge_attr=mol_graph.edge_attr if hasattr(mol_graph, 'edge_attr') else None
        )


class ADMETLoss(nn.Module):
    """
    Combined loss for multi-task ADMET prediction.
    """
    
    def __init__(self,
                 toxicity_weight: float = 1.0,
                 solubility_weight: float = 0.5,
                 permeability_weight: float = 0.5):
        """
        Args:
            toxicity_weight: Weight for toxicity loss
            solubility_weight: Weight for solubility loss
            permeability_weight: Weight for permeability loss
        """
        super(ADMETLoss, self).__init__()
        
        self.toxicity_weight = toxicity_weight
        self.solubility_weight = solubility_weight
        self.permeability_weight = permeability_weight
        
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self,
                predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            predictions: Dictionary of predictions from model
            targets: Dictionary of ground truth values
            
        Returns:
            Dictionary containing total loss and individual losses
        """
        # Toxicity loss (multi-label classification)
        toxicity_loss = self.bce_loss(
            predictions['toxicity'],
            targets['toxicity']
        )
        
        # Solubility loss (regression)
        solubility_loss = self.mse_loss(
            predictions['solubility'],
            targets['solubility']
        )
        
        # Permeability loss (regression)
        permeability_loss = self.mse_loss(
            predictions['permeability'],
            targets['permeability']
        )
        
        # Combined loss
        total_loss = (
            self.toxicity_weight * toxicity_loss +
            self.solubility_weight * solubility_loss +
            self.permeability_weight * permeability_loss
        )
        
        return {
            'total': total_loss,
            'toxicity': toxicity_loss,
            'solubility': solubility_loss,
            'permeability': permeability_loss
        }

