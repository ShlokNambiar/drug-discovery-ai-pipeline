"""
Drug-Target Binding Affinity Prediction Model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict

from .molecular_encoder import GINEncoder, MPNNEncoder
from .protein_encoder import ProteinEncoder


class BindingAffinityModel(nn.Module):
    """
    Model for predicting drug-target binding affinity.
    
    Combines molecular graph encoder and protein sequence encoder,
    then predicts binding affinity score.
    """
    
    def __init__(self,
                 mol_encoder_type: str = 'gin',
                 mol_input_dim: int = 28,
                 mol_hidden_dim: int = 256,
                 mol_num_layers: int = 4,
                 mol_dropout: float = 0.2,
                 protein_model_name: str = "facebook/esm2_t6_8M_UR50D",
                 protein_freeze: bool = True,
                 hidden_dims: List[int] = [512, 256, 128],
                 dropout: float = 0.3,
                 batch_norm: bool = True):
        """
        Args:
            mol_encoder_type: Type of molecular encoder ('gin' or 'mpnn')
            mol_input_dim: Input dimension for molecular features
            mol_hidden_dim: Hidden dimension for molecular encoder
            mol_num_layers: Number of GNN layers
            mol_dropout: Dropout for molecular encoder
            protein_model_name: Pretrained protein model name
            protein_freeze: Whether to freeze protein encoder
            hidden_dims: Hidden dimensions for prediction head
            dropout: Dropout probability for prediction head
            batch_norm: Whether to use batch normalization
        """
        super(BindingAffinityModel, self).__init__()
        
        # Molecular encoder
        if mol_encoder_type == 'gin':
            self.mol_encoder = GINEncoder(
                input_dim=mol_input_dim,
                hidden_dim=mol_hidden_dim,
                num_layers=mol_num_layers,
                dropout=mol_dropout,
                pooling='mean'
            )
        elif mol_encoder_type == 'mpnn':
            self.mol_encoder = MPNNEncoder(
                input_dim=mol_input_dim,
                hidden_dim=mol_hidden_dim,
                num_layers=mol_num_layers,
                dropout=mol_dropout,
                pooling='mean'
            )
        else:
            raise ValueError(f"Unknown molecular encoder type: {mol_encoder_type}")
        
        # Protein encoder
        self.protein_encoder = ProteinEncoder(
            model_name=protein_model_name,
            freeze=protein_freeze,
            pooling='mean'
        )
        
        # Combined embedding dimension
        combined_dim = mol_hidden_dim + self.protein_encoder.embedding_dim
        
        # Prediction head
        layers = []
        input_dim = combined_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        
        # Final prediction layer
        layers.append(nn.Linear(input_dim, 1))
        
        self.predictor = nn.Sequential(*layers)
    
    def forward(self, mol_graph, protein_seq: List[str]) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            mol_graph: PyG Batch object containing molecular graphs
            protein_seq: List of protein sequences
            
        Returns:
            Predicted binding affinity scores [batch_size, 1]
        """
        # Encode molecule
        mol_emb = self.mol_encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.batch,
            edge_attr=mol_graph.edge_attr if hasattr(mol_graph, 'edge_attr') else None
        )
        
        # Encode protein
        protein_emb = self.protein_encoder(protein_seq)
        
        # Concatenate embeddings
        combined_emb = torch.cat([mol_emb, protein_emb], dim=1)
        
        # Predict affinity
        affinity = self.predictor(combined_emb)
        
        return affinity
    
    def get_embeddings(self, mol_graph, protein_seq: List[str]) -> Dict[str, torch.Tensor]:
        """
        Get intermediate embeddings for analysis.
        
        Args:
            mol_graph: PyG Batch object
            protein_seq: List of protein sequences
            
        Returns:
            Dictionary containing molecular, protein, and combined embeddings
        """
        mol_emb = self.mol_encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.batch,
            edge_attr=mol_graph.edge_attr if hasattr(mol_graph, 'edge_attr') else None
        )
        
        protein_emb = self.protein_encoder(protein_seq)
        
        combined_emb = torch.cat([mol_emb, protein_emb], dim=1)
        
        return {
            'molecular': mol_emb,
            'protein': protein_emb,
            'combined': combined_emb
        }


class AttentionBindingAffinityModel(nn.Module):
    """
    Enhanced binding affinity model with cross-attention between
    molecular and protein representations.
    """
    
    def __init__(self,
                 mol_encoder_type: str = 'gin',
                 mol_input_dim: int = 28,
                 mol_hidden_dim: int = 256,
                 mol_num_layers: int = 4,
                 protein_model_name: str = "facebook/esm2_t6_8M_UR50D",
                 protein_freeze: bool = True,
                 num_attention_heads: int = 4,
                 hidden_dims: List[int] = [512, 256, 128],
                 dropout: float = 0.3):
        """
        Args:
            Similar to BindingAffinityModel with additional:
            num_attention_heads: Number of attention heads for cross-attention
        """
        super(AttentionBindingAffinityModel, self).__init__()
        
        # Encoders
        if mol_encoder_type == 'gin':
            self.mol_encoder = GINEncoder(
                input_dim=mol_input_dim,
                hidden_dim=mol_hidden_dim,
                num_layers=mol_num_layers,
                pooling='mean'
            )
        else:
            self.mol_encoder = MPNNEncoder(
                input_dim=mol_input_dim,
                hidden_dim=mol_hidden_dim,
                num_layers=mol_num_layers,
                pooling='mean'
            )
        
        self.protein_encoder = ProteinEncoder(
            model_name=protein_model_name,
            freeze=protein_freeze
        )
        
        # Cross-attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=mol_hidden_dim,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Projection for protein embedding to match molecular dimension
        self.protein_projection = nn.Linear(
            self.protein_encoder.embedding_dim,
            mol_hidden_dim
        )
        
        # Prediction head
        layers = []
        input_dim = mol_hidden_dim * 2  # Concatenate attended features
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, 1))
        self.predictor = nn.Sequential(*layers)
    
    def forward(self, mol_graph, protein_seq: List[str]) -> torch.Tensor:
        """Forward pass with cross-attention."""
        # Encode
        mol_emb = self.mol_encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.batch,
            edge_attr=mol_graph.edge_attr if hasattr(mol_graph, 'edge_attr') else None
        )
        
        protein_emb = self.protein_encoder(protein_seq)
        protein_emb = self.protein_projection(protein_emb)
        
        # Cross-attention (molecule attends to protein)
        mol_emb_unsqueezed = mol_emb.unsqueeze(1)  # [batch, 1, dim]
        protein_emb_unsqueezed = protein_emb.unsqueeze(1)  # [batch, 1, dim]
        
        attended_mol, _ = self.cross_attention(
            mol_emb_unsqueezed,
            protein_emb_unsqueezed,
            protein_emb_unsqueezed
        )
        attended_mol = attended_mol.squeeze(1)
        
        # Combine
        combined = torch.cat([mol_emb, attended_mol], dim=1)
        
        # Predict
        affinity = self.predictor(combined)
        
        return affinity

