"""
Train GraphDTA model for drug-target binding affinity prediction.
Uses GINConvNet architecture from GraphDTA (Nguyen et al., 2021)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data, Batch
import numpy as np
from tqdm import tqdm
import yaml
import os

# Import GraphDTA model
from src.models.graphdta_ginconv import GINConvNet
from src.data.datasets import KIBADataset
from src.training.metrics import compute_regression_metrics

def seq_cat(prot):
    """Encode protein sequence to integers."""
    seq_voc = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
    seq_dict = {v:(i+1) for i,v in enumerate(seq_voc)}
    max_seq_len = 1000

    x = np.zeros(max_seq_len, dtype=np.int64)
    for i, ch in enumerate(prot[:max_seq_len]):
        x[i] = seq_dict.get(ch, 0)
    return x

def collate_fn(batch):
    """Custom collate function to convert dict format to PyG Batch."""
    mol_graphs = [item['mol_graph'] for item in batch]
    protein_seqs = [item['protein_seq'] for item in batch]
    affinities = torch.stack([item['affinity'] for item in batch])

    # Create PyG batch
    batch_data = Batch.from_data_list(mol_graphs)

    # Encode protein sequences
    encoded_proteins = np.array([seq_cat(seq) for seq in protein_seqs])
    batch_data.target = torch.LongTensor(encoded_proteins)

    # Add affinities
    batch_data.y = affinities.squeeze()

    return batch_data

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for batch in tqdm(loader, desc="Training"):
        # Move data to device
        batch = batch.to(device)

        # Forward pass
        optimizer.zero_grad()
        output = model(batch)

        # Compute loss
        loss = criterion(output.squeeze(), batch.y)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader, device):
    """Evaluate model."""
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            batch = batch.to(device)
            output = model(batch)

            predictions.extend(output.squeeze().cpu().numpy())
            targets.extend(batch.y.cpu().numpy())

    predictions = np.array(predictions)
    targets = np.array(targets)

    metrics = compute_regression_metrics(targets, predictions)
    return metrics

def main():
    print("=" * 60)
    print("Training GraphDTA Model")
    print("=" * 60)

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Load data
    print("\nLoading KIBA dataset...")
    try:
        train_dataset = KIBADataset(split='train')
        val_dataset = KIBADataset(split='val')
        test_dataset = KIBADataset(split='test')

        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['binding_affinity']['batch_size'],
            shuffle=True,
            num_workers=0,  # Important for RDKit
            collate_fn=collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['binding_affinity']['batch_size'],
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=config['training']['binding_affinity']['batch_size'],
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn
        )

        print(f"✓ Train: {len(train_dataset)} samples")
        print(f"✓ Val: {len(val_dataset)} samples")
        print(f"✓ Test: {len(test_dataset)} samples")

    except Exception as e:
        print(f"✗ Error loading data: {e}")
        print("\nNote: Make sure KIBA dataset is downloaded.")
        print("It will auto-download on first run.")
        return

    # Initialize model
    print("\nInitializing GraphDTA GINConvNet...")
    model = GINConvNet(
        num_features_xd=train_dataset[0]['mol_graph'].x.shape[1],  # Atom features
        n_output=1,  # Regression output
        num_features_xt=26,  # 26 amino acids (A-Z)
        output_dim=128,
        dropout=0.2
    ).to(device)

    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['binding_affinity']['learning_rate']
    )
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )

    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = 20

    num_epochs = min(config['training']['binding_affinity']['epochs'], 100)  # Limit for demo

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 60)

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train Loss: {train_loss:.4f}")

        # Validate
        val_metrics = evaluate(model, val_loader, device)
        print(f"Val RMSE: {val_metrics['rmse']:.4f}")
        print(f"Val MAE: {val_metrics['mae']:.4f}")
        print(f"Val Pearson: {val_metrics['pearson']:.4f}")

        # Learning rate scheduling
        scheduler.step(val_metrics['rmse'])

        # Save best model
        if val_metrics['rmse'] < best_val_loss:
            best_val_loss = val_metrics['rmse']
            patience_counter = 0

            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': val_metrics['rmse'],
                'val_metrics': val_metrics
            }, 'checkpoints/graphdta_best.pt')

            print(f"✓ Saved best model (RMSE: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"\nEarly stopping after {epoch+1} epochs")
                break

    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)

    # Load best model
    checkpoint = torch.load('checkpoints/graphdta_best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = evaluate(model, test_loader, device)

    print(f"\nTest Results:")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  MAE: {test_metrics['mae']:.4f}")
    print(f"  Pearson: {test_metrics['pearson']:.4f}")
    print(f"  Spearman: {test_metrics['spearman']:.4f}")
    print(f"  R²: {test_metrics['r2']:.4f}")

    print("\n✓ Training complete!")
    print(f"✓ Best model saved to: checkpoints/graphdta_best.pt")

    # Save metrics (convert numpy types to Python types for JSON)
    import json
    test_metrics_json = {k: float(v) if hasattr(v, 'item') else v for k, v in test_metrics.items()}
    with open('checkpoints/graphdta_metrics.json', 'w') as f:
        json.dump(test_metrics_json, f, indent=2)

    print("=" * 60)

if __name__ == "__main__":
    main()
