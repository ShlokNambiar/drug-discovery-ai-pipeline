"""
Protein sequence encoder using pretrained ESM2 model.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import List, Optional


class ProteinEncoder(nn.Module):
    """
    Protein sequence encoder using ESM2 (Evolutionary Scale Modeling).
    
    ESM2 is a state-of-the-art protein language model pretrained on millions
    of protein sequences.
    
    Reference: Lin et al. "Evolutionary-scale prediction of atomic-level 
    protein structure with a language model" (Science 2023)
    """
    
    def __init__(self,
                 model_name: str = "facebook/esm2_t6_8M_UR50D",
                 freeze: bool = True,
                 max_length: int = 1024,
                 pooling: str = 'mean'):
        """
        Args:
            model_name: Hugging Face model identifier
            freeze: Whether to freeze the pretrained weights
            max_length: Maximum sequence length
            pooling: Pooling strategy ('mean', 'max', 'cls')
        """
        super(ProteinEncoder, self).__init__()
        
        self.model_name = model_name
        self.freeze = freeze
        self.max_length = max_length
        self.pooling = pooling
        
        # Load pretrained model and tokenizer
        print(f"Loading protein encoder: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Freeze weights if specified
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
            print("Protein encoder weights frozen")
        
        # Get embedding dimension
        self.embedding_dim = self.model.config.hidden_size
    
    def forward(self, sequences: List[str]) -> torch.Tensor:
        """
        Encode protein sequences.
        
        Args:
            sequences: List of protein sequences (amino acid strings)
            
        Returns:
            Protein embeddings [batch_size, embedding_dim]
        """
        # Tokenize sequences
        encoded = self.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Move to same device as model
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        
        # Forward pass
        with torch.set_grad_enabled(not self.freeze):
            outputs = self.model(**encoded)
        
        # Extract embeddings
        last_hidden_state = outputs.last_hidden_state  # [batch, seq_len, hidden_dim]
        
        # Apply pooling
        if self.pooling == 'mean':
            # Mean pooling over sequence length (excluding padding)
            attention_mask = encoded['attention_mask'].unsqueeze(-1)
            embeddings = (last_hidden_state * attention_mask).sum(1) / attention_mask.sum(1)
        elif self.pooling == 'max':
            # Max pooling
            embeddings = last_hidden_state.max(dim=1)[0]
        elif self.pooling == 'cls':
            # Use CLS token (first token)
            embeddings = last_hidden_state[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
        
        return embeddings
    
    def unfreeze(self):
        """Unfreeze the model for fine-tuning."""
        for param in self.model.parameters():
            param.requires_grad = True
        self.freeze = False
        print("Protein encoder unfrozen")
    
    def freeze_model(self):
        """Freeze the model."""
        for param in self.model.parameters():
            param.requires_grad = False
        self.freeze = True
        print("Protein encoder frozen")


class ProteinCNN(nn.Module):
    """
    Alternative protein encoder using 1D CNN on one-hot encoded sequences.
    Lighter weight alternative to transformer-based models.
    """
    
    def __init__(self,
                 embedding_dim: int = 320,
                 num_filters: int = 128,
                 kernel_sizes: List[int] = [3, 5, 7],
                 max_length: int = 1024):
        """
        Args:
            embedding_dim: Output embedding dimension
            num_filters: Number of filters per kernel size
            kernel_sizes: List of kernel sizes for multi-scale features
            max_length: Maximum sequence length
        """
        super(ProteinCNN, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        
        # Amino acid vocabulary (20 standard amino acids + special tokens)
        self.vocab = 'ACDEFGHIKLMNPQRSTVWY'
        self.vocab_size = len(self.vocab) + 2  # +2 for padding and unknown
        
        # Embedding layer
        self.embedding = nn.Embedding(self.vocab_size, 64)
        
        # Multi-scale convolutional layers
        self.convs = nn.ModuleList([
            nn.Conv1d(64, num_filters, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        
        # Batch normalization
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in kernel_sizes
        ])
        
        # Output projection
        total_filters = num_filters * len(kernel_sizes)
        self.fc = nn.Sequential(
            nn.Linear(total_filters, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """Convert amino acid sequence to indices."""
        indices = []
        for aa in sequence[:self.max_length]:
            if aa in self.vocab:
                indices.append(self.vocab.index(aa) + 1)  # +1 for padding at 0
            else:
                indices.append(self.vocab_size - 1)  # Unknown token
        return torch.tensor(indices, dtype=torch.long)
    
    def forward(self, sequences: List[str]) -> torch.Tensor:
        """
        Encode protein sequences.
        
        Args:
            sequences: List of protein sequences
            
        Returns:
            Protein embeddings [batch_size, embedding_dim]
        """
        # Encode sequences
        encoded = [self.encode_sequence(seq) for seq in sequences]
        
        # Pad sequences
        max_len = max(len(seq) for seq in encoded)
        padded = torch.zeros(len(encoded), max_len, dtype=torch.long)
        for i, seq in enumerate(encoded):
            padded[i, :len(seq)] = seq
        
        # Move to device
        device = next(self.parameters()).device
        padded = padded.to(device)
        
        # Embed
        x = self.embedding(padded)  # [batch, seq_len, 64]
        x = x.transpose(1, 2)  # [batch, 64, seq_len]
        
        # Apply convolutions
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            conv_out = conv(x)
            conv_out = bn(conv_out)
            conv_out = torch.relu(conv_out)
            # Global max pooling
            conv_out = torch.max(conv_out, dim=2)[0]
            conv_outputs.append(conv_out)
        
        # Concatenate multi-scale features
        x = torch.cat(conv_outputs, dim=1)
        
        # Project to embedding dimension
        embeddings = self.fc(x)
        
        return embeddings

