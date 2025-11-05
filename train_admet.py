"""
Training script for ADMET prediction model.
"""

import os
import yaml
import torch
import argparse

from src.models import ADMETModel
from src.data import get_admet_loaders
from src.training import ADMETTrainer


def load_config(config_path: str = 'config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    """Main training function."""
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seed
    torch.manual_seed(config['seed'])
    
    # Device configuration
    device = args.device if args.device else config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    
    # Create data loaders
    print("\n" + "="*50)
    print("Loading Data")
    print("="*50)

    train_loader, val_loader, test_loader = get_admet_loaders(
        data_dir=config['data']['admet']['data_dir'],
        batch_size=8,  # Reduced to 8 to avoid memory issues
        num_workers=0,
        download=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Initialize model
    print("\n" + "="*50)
    print("Initializing Model")
    print("="*50)
    
    model = ADMETModel(
        encoder_type=config['molecule_encoder']['model_type'],
        input_dim=78,  # Molecular features are 78-dimensional
        hidden_dim=config['molecule_encoder']['hidden_dim'],
        num_layers=config['molecule_encoder']['num_layers'],
        encoder_dropout=config['molecule_encoder']['dropout'],
        head_hidden_dims=config['admet']['hidden_dims'],
        head_dropout=config['admet']['dropout'],
        num_toxicity_tasks=config['admet']['tasks']['toxicity']['num_classes']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Initialize trainer
    print("\n" + "="*50)
    print("Initializing Trainer")
    print("="*50)
    
    trainer = ADMETTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        learning_rate=config['training']['admet']['learning_rate'],
        weight_decay=config['training']['admet']['weight_decay'],
        toxicity_weight=config['loss_weights']['toxicity'],
        solubility_weight=config['loss_weights']['solubility'],
        permeability_weight=config['loss_weights']['permeability'],
        checkpoint_dir=config['checkpoint']['save_dir'] + '/admet',
        use_wandb=config['logging']['use_wandb'] and not args.no_wandb,
        project_name=config['logging']['project_name'] + '-admet'
    )
    
    # Train model
    print("\n" + "="*50)
    print("Starting Training")
    print("="*50)

    trainer.train(
        num_epochs=10  # Reduced to 10 to train faster and avoid slowdown issues
    )
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train ADMET Model')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--no-wandb', action='store_true',
                       help='Disable Weights & Biases logging')
    
    args = parser.parse_args()
    main(args)

