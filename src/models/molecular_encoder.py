"""
Graph Neural Network encoders for molecular representation learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GATConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.nn import MessagePassing
from typing import Optional


class GINEncoder(nn.Module):
    """
    Graph Isomorphism Network (GIN) encoder for molecules.
    
    GIN is a powerful GNN architecture that can distinguish different graph structures.
    Reference: Xu et al. "How Powerful are Graph Neural Networks?" (ICLR 2019)
    """
    
    def __init__(self,
                 input_dim: int = 28,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 dropout: float = 0.2,
                 pooling: str = 'mean'):
        """
        Args:
            input_dim: Dimension of input node features
            hidden_dim: Hidden dimension for GNN layers
            num_layers: Number of GNN layers
            dropout: Dropout probability
            pooling: Graph pooling method ('mean', 'max', 'sum', 'attention')
        """
        super(GINEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pooling = pooling
        
        # Input projection
        self.node_encoder = nn.Linear(input_dim, hidden_dim)
        
        # GIN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim)
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Attention pooling (if selected)
        if pooling == 'attention':
            self.attention_weights = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, edge_index, batch, edge_attr=None):
        """
        Forward pass.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch assignment vector [num_nodes]
            edge_attr: Edge features (optional)
            
        Returns:
            Graph-level embeddings [batch_size, hidden_dim]
        """
        # Initial node embedding
        x = self.node_encoder(x)
        x = F.relu(x)
        
        # GIN layers with residual connections
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x_new = conv(x, edge_index)
            x_new = bn(x_new)
            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            
            # Residual connection (except first layer)
            if i > 0:
                x = x + x_new
            else:
                x = x_new
        
        # Graph pooling
        if self.pooling == 'mean':
            graph_emb = global_mean_pool(x, batch)
        elif self.pooling == 'max':
            graph_emb = global_max_pool(x, batch)
        elif self.pooling == 'sum':
            graph_emb = global_add_pool(x, batch)
        elif self.pooling == 'attention':
            # Attention-based pooling
            attn_weights = self.attention_weights(x)
            attn_weights = torch.softmax(attn_weights, dim=0)
            graph_emb = global_add_pool(x * attn_weights, batch)
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
        
        return graph_emb


class MPNNEncoder(nn.Module):
    """
    Message Passing Neural Network (MPNN) encoder for molecules.
    
    A flexible message passing architecture with edge features.
    Reference: Gilmer et al. "Neural Message Passing for Quantum Chemistry" (ICML 2017)
    """
    
    def __init__(self,
                 input_dim: int = 28,
                 edge_dim: int = 9,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 dropout: float = 0.2,
                 pooling: str = 'mean'):
        """
        Args:
            input_dim: Dimension of input node features
            edge_dim: Dimension of edge features
            hidden_dim: Hidden dimension
            num_layers: Number of message passing layers
            dropout: Dropout probability
            pooling: Graph pooling method
        """
        super(MPNNEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pooling = pooling
        
        # Node and edge encoders
        self.node_encoder = nn.Linear(input_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        
        # Message passing layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            self.convs.append(
                GATConv(hidden_dim, hidden_dim, heads=4, concat=False, edge_dim=hidden_dim)
            )
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Attention pooling
        if pooling == 'attention':
            self.attention_weights = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, edge_index, batch, edge_attr=None):
        """
        Forward pass.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            batch: Batch assignment vector [num_nodes]
            edge_attr: Edge features [num_edges, edge_dim]
            
        Returns:
            Graph-level embeddings [batch_size, hidden_dim]
        """
        # Encode nodes and edges
        x = self.node_encoder(x)
        x = F.relu(x)
        
        if edge_attr is not None:
            edge_attr = self.edge_encoder(edge_attr)
            edge_attr = F.relu(edge_attr)
        
        # Message passing
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x_new = conv(x, edge_index, edge_attr=edge_attr)
            x_new = bn(x_new)
            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            
            # Residual connection
            if i > 0:
                x = x + x_new
            else:
                x = x_new
        
        # Graph pooling
        if self.pooling == 'mean':
            graph_emb = global_mean_pool(x, batch)
        elif self.pooling == 'max':
            graph_emb = global_max_pool(x, batch)
        elif self.pooling == 'sum':
            graph_emb = global_add_pool(x, batch)
        elif self.pooling == 'attention':
            attn_weights = self.attention_weights(x)
            attn_weights = torch.softmax(attn_weights, dim=0)
            graph_emb = global_add_pool(x * attn_weights, batch)
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
        
        return graph_emb


class AttentionPooling(nn.Module):
    """Attention-based graph pooling layer."""
    
    def __init__(self, hidden_dim: int):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, batch):
        """
        Args:
            x: Node features [num_nodes, hidden_dim]
            batch: Batch assignment [num_nodes]
            
        Returns:
            Pooled graph features [batch_size, hidden_dim]
        """
        # Compute attention scores
        attn_scores = self.attention(x)  # [num_nodes, 1]
        
        # Softmax over nodes in each graph
        attn_weights = torch.zeros_like(attn_scores)
        for i in range(batch.max().item() + 1):
            mask = (batch == i)
            attn_weights[mask] = F.softmax(attn_scores[mask], dim=0)
        
        # Weighted sum
        weighted_x = x * attn_weights
        graph_emb = global_add_pool(weighted_x, batch)
        
        return graph_emb

