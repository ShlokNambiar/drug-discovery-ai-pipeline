"""
Comprehensive testing script for the trained ADMET model.
Tests the model thoroughly on the test set.
"""

import torch
import numpy as np
import yaml
import os
import json
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

from src.models import ADMETModel
from src.data import get_admet_loaders

print("=" * 80)
print("COMPREHENSIVE ADMET MODEL TESTING")
print("=" * 80)

# Check if model exists
if not os.path.exists('checkpoints/admet/best.pt'):
    print("\n❌ ERROR: No trained model found at checkpoints/admet/best.pt")
    print("Please train the model first using train_admet.py")
    exit(1)

# Load configuration
print("\n" + "="*50)
print("Loading Configuration")
print("="*50)

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Set device
device = torch.device('cpu')
print(f"Using device: {device}")

# Load data
print("\n" + "="*50)
print("Loading Test Data")
print("="*50)

train_loader, val_loader, test_loader = get_admet_loaders(
    data_dir=config['data']['admet']['data_dir'],
    batch_size=8,
    num_workers=0,
    download=False
)

print(f"Test batches: {len(test_loader)}")
print(f"Test samples: {len(test_loader.dataset)}")

# Initialize model
print("\n" + "="*50)
print("Loading Trained Model")
print("="*50)

# Load checkpoint first to check architecture
checkpoint = torch.load('checkpoints/admet/best.pt', map_location=device)

# Check the node_encoder weight shape to determine input_dim
state_dict = checkpoint['model_state_dict']
node_encoder_shape = state_dict['encoder.node_encoder.weight'].shape
input_dim = node_encoder_shape[1]  # Should be 78 based on error

print(f"Detected input_dim: {input_dim}")

# Initialize model with correct architecture
model = ADMETModel(
    encoder_type=config['molecule_encoder']['model_type'],
    input_dim=input_dim,  # Use detected value
    hidden_dim=config['molecule_encoder']['hidden_dim'],
    num_layers=config['molecule_encoder']['num_layers'],
    head_hidden_dims=config['admet']['hidden_dims']
)

# Load checkpoint
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

print(f"✅ Model loaded successfully!")
print(f"Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
best_val_loss = checkpoint.get('best_val_loss', checkpoint.get('val_loss', 0))
print(f"Best validation loss: {best_val_loss:.4f}")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Run testing
print("\n" + "="*50)
print("Running Test Evaluation")
print("="*50)

all_toxicity_preds = []
all_toxicity_targets = []
all_solubility_preds = []
all_solubility_targets = []
all_permeability_preds = []
all_permeability_targets = []

total_loss = 0
num_batches = 0

with torch.no_grad():
    for batch in tqdm(test_loader, desc='Testing'):
        mol_graph = batch['mol_graph'].to(device)
        toxicity = batch['toxicity'].to(device)
        solubility = batch['solubility'].to(device)
        permeability = batch['permeability'].to(device)
        
        # Forward pass
        predictions = model(mol_graph)
        
        # Store predictions and targets
        all_toxicity_preds.append(predictions['toxicity'].cpu().numpy())
        all_toxicity_targets.append(toxicity.cpu().numpy())
        
        all_solubility_preds.append(predictions['solubility'].cpu().numpy())
        all_solubility_targets.append(solubility.cpu().numpy())
        
        all_permeability_preds.append(predictions['permeability'].cpu().numpy())
        all_permeability_targets.append(permeability.cpu().numpy())
        
        num_batches += 1

# Concatenate all predictions
all_toxicity_preds = np.concatenate(all_toxicity_preds, axis=0)
all_toxicity_targets = np.concatenate(all_toxicity_targets, axis=0)
all_solubility_preds = np.concatenate(all_solubility_preds, axis=0)
all_solubility_targets = np.concatenate(all_solubility_targets, axis=0)
all_permeability_preds = np.concatenate(all_permeability_preds, axis=0)
all_permeability_targets = np.concatenate(all_permeability_targets, axis=0)

print(f"\n✅ Testing complete!")
print(f"Processed {num_batches} batches")

# Calculate metrics
print("\n" + "="*50)
print("TOXICITY METRICS (12 tasks)")
print("="*50)

# Calculate AUROC for each toxicity task
toxicity_aurocs = []
for i in range(12):
    task_targets = all_toxicity_targets[:, i]
    task_preds = all_toxicity_preds[:, i]
    
    # Only calculate AUROC if we have both positive and negative samples
    if len(np.unique(task_targets)) > 1:
        try:
            auroc = roc_auc_score(task_targets, task_preds)
            toxicity_aurocs.append(auroc)
        except:
            pass

if toxicity_aurocs:
    mean_auroc = np.mean(toxicity_aurocs)
    print(f"Mean AUROC across tasks: {mean_auroc:.4f} ({mean_auroc*100:.2f}%)")
    print(f"Min AUROC: {np.min(toxicity_aurocs):.4f}")
    print(f"Max AUROC: {np.max(toxicity_aurocs):.4f}")
    print(f"Std AUROC: {np.std(toxicity_aurocs):.4f}")
else:
    mean_auroc = 0.0
    print("⚠️ Could not calculate AUROC (insufficient data)")

print("\n" + "="*50)
print("SOLUBILITY METRICS (Regression)")
print("="*50)

# Filter out NaN values for solubility
valid_mask = ~np.isnan(all_solubility_targets.flatten())
if valid_mask.sum() > 0:
    sol_targets = all_solubility_targets.flatten()[valid_mask]
    sol_preds = all_solubility_preds.flatten()[valid_mask]
    
    sol_mse = mean_squared_error(sol_targets, sol_preds)
    sol_rmse = np.sqrt(sol_mse)
    sol_mae = mean_absolute_error(sol_targets, sol_preds)
    
    try:
        sol_r2 = r2_score(sol_targets, sol_preds)
        sol_pearson, _ = pearsonr(sol_targets, sol_preds)
        sol_spearman, _ = spearmanr(sol_targets, sol_preds)
        
        print(f"RMSE: {sol_rmse:.4f}")
        print(f"MAE: {sol_mae:.4f}")
        print(f"R²: {sol_r2:.4f}")
        print(f"Pearson: {sol_pearson:.4f}")
        print(f"Spearman: {sol_spearman:.4f}")
    except:
        print(f"RMSE: {sol_rmse:.4f}")
        print(f"MAE: {sol_mae:.4f}")
        print("⚠️ Could not calculate correlation metrics")
else:
    print("⚠️ No valid solubility data")

print("\n" + "="*50)
print("PERMEABILITY METRICS (Regression)")
print("="*50)

# Filter out NaN values for permeability
valid_mask = ~np.isnan(all_permeability_targets.flatten())
if valid_mask.sum() > 0:
    perm_targets = all_permeability_targets.flatten()[valid_mask]
    perm_preds = all_permeability_preds.flatten()[valid_mask]
    
    perm_mse = mean_squared_error(perm_targets, perm_preds)
    perm_rmse = np.sqrt(perm_mse)
    perm_mae = mean_absolute_error(perm_targets, perm_preds)
    
    try:
        perm_r2 = r2_score(perm_targets, perm_preds)
        perm_pearson, _ = pearsonr(perm_targets, perm_preds)
        perm_spearman, _ = spearmanr(perm_targets, perm_preds)
        
        print(f"RMSE: {perm_rmse:.4f}")
        print(f"MAE: {perm_mae:.4f}")
        print(f"R²: {perm_r2:.4f}")
        print(f"Pearson: {perm_pearson:.4f}")
        print(f"Spearman: {perm_spearman:.4f}")
    except:
        print(f"RMSE: {perm_rmse:.4f}")
        print(f"MAE: {perm_mae:.4f}")
        print("⚠️ Could not calculate correlation metrics")
else:
    print("⚠️ No valid permeability data")

# Save results
print("\n" + "="*50)
print("Saving Results")
print("="*50)

results = {
    'model_info': {
        'checkpoint': 'checkpoints/admet/best.pt',
        'epoch': checkpoint.get('epoch', 'N/A'),
        'val_loss': float(checkpoint.get('val_loss', 0)),
        'parameters': total_params,
        'device': str(device)
    },
    'dataset_info': {
        'test_samples': len(test_loader.dataset),
        'test_batches': len(test_loader)
    },
    'toxicity_metrics': {
        'mean_auroc': float(mean_auroc),
        'auroc_percentage': float(mean_auroc * 100),
        'num_tasks': len(toxicity_aurocs),
        'min_auroc': float(np.min(toxicity_aurocs)) if toxicity_aurocs else 0,
        'max_auroc': float(np.max(toxicity_aurocs)) if toxicity_aurocs else 0,
        'std_auroc': float(np.std(toxicity_aurocs)) if toxicity_aurocs else 0
    }
}

# Add solubility metrics if available
if valid_mask.sum() > 0:
    results['solubility_metrics'] = {
        'rmse': float(sol_rmse),
        'mae': float(sol_mae)
    }
    try:
        results['solubility_metrics'].update({
            'r2': float(sol_r2),
            'pearson': float(sol_pearson),
            'spearman': float(sol_spearman)
        })
    except:
        pass

# Add permeability metrics if available
valid_mask = ~np.isnan(all_permeability_targets.flatten())
if valid_mask.sum() > 0:
    results['permeability_metrics'] = {
        'rmse': float(perm_rmse),
        'mae': float(perm_mae)
    }
    try:
        results['permeability_metrics'].update({
            'r2': float(perm_r2),
            'pearson': float(perm_pearson),
            'spearman': float(perm_spearman)
        })
    except:
        pass

# Save to JSON
output_file = 'checkpoints/admet_test_results.json'
with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✅ Results saved to {output_file}")

print("\n" + "="*80)
print("TESTING COMPLETE!")
print("="*80)
print(f"\n🎯 MAIN RESULT: AUROC = {mean_auroc*100:.2f}%")
print(f"📊 Total Parameters: {total_params:,}")
print(f"📁 Test Samples: {len(test_loader.dataset)}")
print("="*80)

