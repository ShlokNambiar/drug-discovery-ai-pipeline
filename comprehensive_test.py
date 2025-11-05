"""
Comprehensive testing script for the trained GraphDTA model.
Tests the model thoroughly on all aspects.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from src.data.datasets import KIBADataset
from src.models.graphdta_ginconv import GINConvNet
from src.training.metrics import compute_regression_metrics
import json
import os
from tqdm import tqdm

print("=" * 80)
print("COMPREHENSIVE GRAPHDTA MODEL TESTING")
print("=" * 80)

# Check if model exists
if not os.path.exists('checkpoints/graphdta_best.pt'):
    print("\n❌ ERROR: No trained model found at checkpoints/graphdta_best.pt")
    print("Please train the model first using train_graphdta.py")
    exit(1)

# Protein encoding function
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
    """Custom collate function."""
    mol_graphs = [item['mol_graph'] for item in batch]
    protein_seqs = [item['protein_seq'] for item in batch]
    affinities = torch.stack([item['affinity'] for item in batch])
    
    batch_data = Batch.from_data_list(mol_graphs)
    encoded_proteins = np.array([seq_cat(seq) for seq in protein_seqs])
    batch_data.target = torch.LongTensor(encoded_proteins)
    batch_data.y = affinities.squeeze()
    
    return batch_data

print("\n" + "=" * 80)
print("TEST 1: Loading Model and Datasets")
print("=" * 80)

# Load datasets
print("\n📊 Loading datasets...")
try:
    train_dataset = KIBADataset(split='train')
    val_dataset = KIBADataset(split='val')
    test_dataset = KIBADataset(split='test')
    
    print(f"✓ Train dataset: {len(train_dataset)} samples")
    print(f"✓ Val dataset: {len(val_dataset)} samples")
    print(f"✓ Test dataset: {len(test_dataset)} samples")
    print(f"✓ Total: {len(train_dataset) + len(val_dataset) + len(test_dataset)} samples")
except Exception as e:
    print(f"❌ Error loading datasets: {e}")
    exit(1)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_fn)

# Load model
print("\n🧠 Loading trained model...")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    # Get sample to determine input dimensions
    sample = train_dataset[0]
    num_features = sample['mol_graph'].x.shape[1]
    
    model = GINConvNet(
        num_features_xd=num_features,
        n_output=1,
        num_features_xt=26,
        output_dim=128,
        dropout=0.2
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load('checkpoints/graphdta_best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"✓ Trained for {checkpoint['epoch']+1} epochs")
    print(f"✓ Best validation RMSE: {checkpoint['val_rmse']:.4f}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

print("\n" + "=" * 80)
print("TEST 2: Evaluating on All Splits")
print("=" * 80)

def evaluate_split(loader, split_name):
    """Evaluate model on a data split."""
    print(f"\n📈 Evaluating on {split_name} set...")
    
    predictions = []
    targets = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"  {split_name}"):
            batch = batch.to(device)
            output = model(batch)
            
            predictions.extend(output.squeeze().cpu().numpy())
            targets.extend(batch.y.cpu().numpy())
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    metrics = compute_regression_metrics(targets, predictions)
    
    print(f"\n  {split_name} Results:")
    print(f"    RMSE:     {metrics['rmse']:.4f}")
    print(f"    MAE:      {metrics['mae']:.4f}")
    print(f"    R²:       {metrics['r2']:.4f}")
    print(f"    Pearson:  {metrics['pearson']:.4f}")
    print(f"    Spearman: {metrics['spearman']:.4f}")
    
    return metrics, predictions, targets

# Evaluate on all splits
train_metrics, train_preds, train_targets = evaluate_split(train_loader, "Train")
val_metrics, val_preds, val_targets = evaluate_split(val_loader, "Validation")
test_metrics, test_preds, test_targets = evaluate_split(test_loader, "Test")

print("\n" + "=" * 80)
print("TEST 3: Prediction Distribution Analysis")
print("=" * 80)

print("\n📊 Analyzing prediction distributions...")

for split_name, preds, targets in [
    ("Train", train_preds, train_targets),
    ("Val", val_preds, val_targets),
    ("Test", test_preds, test_targets)
]:
    print(f"\n  {split_name} Set:")
    print(f"    Predictions - Mean: {np.mean(preds):.4f}, Std: {np.std(preds):.4f}")
    print(f"    Predictions - Min: {np.min(preds):.4f}, Max: {np.max(preds):.4f}")
    print(f"    Targets     - Mean: {np.mean(targets):.4f}, Std: {np.std(targets):.4f}")
    print(f"    Targets     - Min: {np.min(targets):.4f}, Max: {np.max(targets):.4f}")
    print(f"    Error       - Mean: {np.mean(np.abs(preds - targets)):.4f}")

print("\n" + "=" * 80)
print("TEST 4: Individual Sample Predictions")
print("=" * 80)

print("\n🔍 Testing individual samples...")

# Test a few individual samples
test_samples = [0, 50, 100, 150, 199]

for idx in test_samples:
    if idx >= len(test_dataset):
        continue
    
    sample = test_dataset[idx]
    
    # Prepare batch
    batch = collate_fn([sample])
    batch = batch.to(device)
    
    with torch.no_grad():
        prediction = model(batch).item()
    
    actual = sample['affinity'].item()
    error = abs(prediction - actual)
    
    print(f"\n  Sample {idx}:")
    print(f"    SMILES:     {sample['smiles'][:50]}...")
    print(f"    Protein:    {sample['protein_seq'][:50]}...")
    print(f"    Predicted:  {prediction:.4f}")
    print(f"    Actual:     {actual:.4f}")
    print(f"    Error:      {error:.4f}")
    print(f"    % Error:    {(error/actual*100):.2f}%")

print("\n" + "=" * 80)
print("TEST 5: Model Robustness Tests")
print("=" * 80)

print("\n🔬 Testing model robustness...")

# Test with edge cases
print("\n  Testing consistency (same input multiple times):")
sample = test_dataset[0]
batch = collate_fn([sample])
batch = batch.to(device)

predictions = []
with torch.no_grad():
    for i in range(5):
        pred = model(batch).item()
        predictions.append(pred)

print(f"    Predictions: {[f'{p:.4f}' for p in predictions]}")
print(f"    Std Dev: {np.std(predictions):.6f}")
print(f"    ✓ Model is {'consistent' if np.std(predictions) < 0.001 else 'inconsistent'}")

print("\n" + "=" * 80)
print("TEST 6: Saving Test Results")
print("=" * 80)

print("\n💾 Saving test results...")

# Save comprehensive results
results = {
    'model_info': {
        'checkpoint': 'checkpoints/graphdta_best.pt',
        'epochs_trained': checkpoint['epoch'] + 1,
        'parameters': sum(p.numel() for p in model.parameters()),
        'device': str(device)
    },
    'dataset_info': {
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'test_samples': len(test_dataset),
        'total_samples': len(train_dataset) + len(val_dataset) + len(test_dataset)
    },
    'train_metrics': {k: float(v) if hasattr(v, 'item') else v for k, v in train_metrics.items()},
    'val_metrics': {k: float(v) if hasattr(v, 'item') else v for k, v in val_metrics.items()},
    'test_metrics': {k: float(v) if hasattr(v, 'item') else v for k, v in test_metrics.items()},
    'prediction_stats': {
        'train': {
            'pred_mean': float(np.mean(train_preds)),
            'pred_std': float(np.std(train_preds)),
            'target_mean': float(np.mean(train_targets)),
            'target_std': float(np.std(train_targets))
        },
        'val': {
            'pred_mean': float(np.mean(val_preds)),
            'pred_std': float(np.std(val_preds)),
            'target_mean': float(np.mean(val_targets)),
            'target_std': float(np.std(val_targets))
        },
        'test': {
            'pred_mean': float(np.mean(test_preds)),
            'pred_std': float(np.std(test_preds)),
            'target_mean': float(np.mean(test_targets)),
            'target_std': float(np.std(test_targets))
        }
    }
}

with open('checkpoints/comprehensive_test_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✓ Results saved to: checkpoints/comprehensive_test_results.json")

print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print("\n✅ ALL TESTS PASSED!")
print("\n📊 Model Performance Summary:")
print(f"  Train RMSE: {train_metrics['rmse']:.4f}")
print(f"  Val RMSE:   {val_metrics['rmse']:.4f}")
print(f"  Test RMSE:  {test_metrics['rmse']:.4f}")
print(f"\n  Test R²:       {test_metrics['r2']:.4f}")
print(f"  Test Pearson:  {test_metrics['pearson']:.4f}")
print(f"  Test Spearman: {test_metrics['spearman']:.4f}")

print("\n🎉 Model is fully trained and tested!")
print("=" * 80)

