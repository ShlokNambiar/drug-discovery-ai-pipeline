"""
Training script for binding affinity prediction model.
"""

import os
import yaml
import torch
import argparse
from pathlib import Path

from src.models import BindingAffinityModel
from src.data import get_binding_affinity_loaders
from src.training import BindingAffinityTrainer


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
    
    train_loader, val_loader, test_loader = get_binding_affinity_loaders(
        data_dir=config['data']['binding_affinity']['data_dir'],
        batch_size=config['training']['binding_affinity']['batch_size'],
        num_workers=0,  # Set to 0 for Windows compatibility
        download=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Initialize model
    print("\n" + "="*50)
    print("Initializing Model")
    print("="*50)
    
    model = BindingAffinityModel(
        mol_encoder_type=config['molecule_encoder']['model_type'],
        mol_input_dim=28,  # Based on atom features
        mol_hidden_dim=config['molecule_encoder']['hidden_dim'],
        mol_num_layers=config['molecule_encoder']['num_layers'],
        mol_dropout=config['molecule_encoder']['dropout'],
        protein_model_name=config['protein_encoder']['model_name'],
        protein_freeze=config['protein_encoder']['freeze'],
        hidden_dims=config['binding_affinity']['hidden_dims'],
        dropout=config['binding_affinity']['dropout'],
        batch_norm=config['binding_affinity']['batch_norm']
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
    
    trainer = BindingAffinityTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        learning_rate=config['training']['binding_affinity']['learning_rate'],
        weight_decay=config['training']['binding_affinity']['weight_decay'],
        checkpoint_dir=config['checkpoint']['save_dir'] + '/binding_affinity',
        use_wandb=config['logging']['use_wandb'] and not args.no_wandb,
        project_name=config['logging']['project_name'] + '-binding'
    )
    
    # Train model
    print("\n" + "="*50)
    print("Starting Training")
    print("="*50)
    
    trainer.train(
        num_epochs=args.epochs if args.epochs else config['training']['binding_affinity']['epochs'],
        log_interval=config['logging']['log_interval']
    )
    
    # Test model
    print("\n" + "="*50)
    print("Testing Model")
    print("="*50)
    
    # Load best checkpoint
    best_checkpoint = os.path.join(
        config['checkpoint']['save_dir'],
        'binding_affinity',
        'best.pt'
    )
    
    if os.path.exists(best_checkpoint):
        trainer.load_checkpoint(best_checkpoint)
        test_metrics, predictions, targets, smiles = trainer.test()
        
        print("\nTest Results:")
        print(f"Loss: {test_metrics['loss']:.4f}")
        print(f"RMSE: {test_metrics['rmse']:.4f}")
        print(f"MAE: {test_metrics['mae']:.4f}")
        print(f"R²: {test_metrics['r2']:.4f}")
        print(f"Pearson: {test_metrics.get('pearson', 0):.4f}")
        print(f"Spearman: {test_metrics.get('spearman', 0):.4f}")
        
        # Save predictions
        if config['logging']['save_predictions']:
            import pandas as pd
            pred_df = pd.DataFrame({
                'smiles': smiles,
                'true_affinity': targets.cpu().numpy().flatten(),
                'pred_affinity': predictions.cpu().numpy().flatten()
            })
            pred_path = os.path.join(
                config['checkpoint']['save_dir'],
                'binding_affinity',
                'test_predictions.csv'
            )
            pred_df.to_csv(pred_path, index=False)
            print(f"\nPredictions saved to: {pred_path}")
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Binding Affinity Model')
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

