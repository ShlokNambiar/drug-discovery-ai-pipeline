"""
Thorough test of the trained GraphDTA model
"""
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from src.data.datasets import KIBADataset
from src.models.graphdta_ginconv import GINConvNet

print("=" * 70)
print("TESTING TRAINED GRAPHDTA MODEL")
print("=" * 70)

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

# 1. Load test dataset
print("\n1. Loading test dataset...")
test_dataset = KIBADataset(split='test')
print(f"   ✓ Test samples: {len(test_dataset)}")

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)
print(f"   ✓ Test batches: {len(test_loader)}")

# 2. Initialize model
print("\n2. Initializing model architecture...")
sample = test_dataset[0]
model = GINConvNet(
    num_features_xd=sample['mol_graph'].x.shape[1],
    n_output=1,
    num_features_xt=26,
    output_dim=128,
    dropout=0.2
)
print(f"   ✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# 3. Load trained weights
print("\n3. Loading trained weights...")
try:
    checkpoint = torch.load('checkpoints/graphdta_best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"   ✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    best_val_loss = checkpoint.get('best_val_loss', 'unknown')
    if isinstance(best_val_loss, (int, float)):
        print(f"   ✓ Best validation loss: {best_val_loss:.4f}")
    else:
        print(f"   ✓ Best validation loss: {best_val_loss}")
except Exception as e:
    print(f"   ✗ Error loading checkpoint: {e}")
    exit(1)

# 4. Test inference on single sample
print("\n4. Testing single sample prediction...")
model.eval()
with torch.no_grad():
    test_sample = test_dataset[0]
    batch = collate_fn([test_sample])
    prediction = model(batch)
    actual = test_sample['affinity'].item()

    print(f"   Drug: {test_sample['smiles'][:50]}...")
    print(f"   Protein: {test_sample['protein_seq'][:30]}...")
    print(f"   Predicted affinity: {prediction.item():.4f}")
    print(f"   Actual affinity: {actual:.4f}")
    print(f"   Error: {abs(prediction.item() - actual):.4f}")

# 5. Test on full test set
print("\n5. Evaluating on full test set...")
model.eval()
predictions = []
targets = []

with torch.no_grad():
    for batch in test_loader:
        output = model(batch)
        predictions.extend(output.squeeze().cpu().numpy())
        targets.extend(batch.y.cpu().numpy())

predictions = np.array(predictions)
targets = np.array(targets)

# Calculate metrics
mse = np.mean((predictions - targets) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(predictions - targets))
pearson = np.corrcoef(predictions, targets)[0, 1]

# Concordance Index
def concordance_index(y_true, y_pred):
    """Calculate concordance index."""
    n = len(y_true)
    concordant = 0
    total = 0

    for i in range(n):
        for j in range(i+1, n):
            if y_true[i] != y_true[j]:
                total += 1
                if (y_true[i] < y_true[j] and y_pred[i] < y_pred[j]) or \
                   (y_true[i] > y_true[j] and y_pred[i] > y_pred[j]):
                    concordant += 1
                elif y_pred[i] == y_pred[j]:
                    concordant += 0.5

    return concordant / total if total > 0 else 0

ci = concordance_index(targets, predictions)

print("\n" + "=" * 70)
print("TEST RESULTS")
print("=" * 70)
print(f"MSE:              {mse:.4f}")
print(f"RMSE:             {rmse:.4f}")
print(f"MAE:              {mae:.4f}")
print(f"Pearson R:        {pearson:.4f}")
print(f"Concordance Index: {ci:.4f} ({ci*100:.1f}%)")
print("=" * 70)

# 6. Test prediction range
print("\n6. Prediction statistics...")
print(f"   Min prediction: {predictions.min():.4f}")
print(f"   Max prediction: {predictions.max():.4f}")
print(f"   Mean prediction: {predictions.mean():.4f}")
print(f"   Std prediction: {predictions.std():.4f}")
print(f"   Min actual: {targets.min():.4f}")
print(f"   Max actual: {targets.max():.4f}")

# 7. Sample predictions
print("\n7. Sample predictions (first 10)...")
print(f"{'Predicted':<12} {'Actual':<12} {'Error':<12}")
print("-" * 40)
for i in range(min(10, len(predictions))):
    error = abs(predictions[i] - targets[i])
    print(f"{predictions[i]:<12.4f} {targets[i]:<12.4f} {error:<12.4f}")

print("\n" + "=" * 70)
print("✓ MODEL TEST COMPLETE!")
print("=" * 70)

# Final verdict
if ci > 0.7:
    print("\n🎉 MODEL IS WORKING WELL!")
    print(f"   Concordance Index {ci:.3f} is good for deployment")
else:
    print("\n⚠️  MODEL NEEDS MORE TRAINING")
    print(f"   Concordance Index {ci:.3f} is below target (0.7+)")
