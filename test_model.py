"""Quick test to see if model loads"""
import torch
from src.data.datasets import KIBADataset

print("Loading dataset...")
train_dataset = KIBADataset(split='train')
print(f"Dataset size: {len(train_dataset)}")

print("\nGetting first sample...")
sample = train_dataset[0]
print(f"Sample keys: {sample.keys()}")
print(f"Mol graph type: {type(sample['mol_graph'])}")
print(f"Mol graph x shape: {sample['mol_graph'].x.shape}")
print(f"Protein seq length: {len(sample['protein_seq'])}")
print(f"Affinity: {sample['affinity']}")

print("\nInitializing model...")
from src.models.graphdta_ginconv import GINConvNet

model = GINConvNet(
    num_features_xd=sample['mol_graph'].x.shape[1],
    n_output=1,
    num_features_xt=26,
    output_dim=128,
    dropout=0.2
)

print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
print("\nSuccess!")

