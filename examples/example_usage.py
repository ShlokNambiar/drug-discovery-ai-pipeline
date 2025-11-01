"""
Example Usage of Drug Discovery Pipeline

This script demonstrates how to use the pipeline for:
1. Loading and preprocessing data
2. Training models
3. Making predictions
4. Ranking drug candidates
"""

import torch
import pandas as pd
from pathlib import Path

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models import BindingAffinityModel, ADMETModel
from src.data import get_binding_affinity_loaders, get_admet_loaders
from src.data.molecular_features import smiles_to_graph
from src.evaluation import CombinedScorer
from torch_geometric.data import Batch


def example_1_data_loading():
    """Example 1: Loading and exploring datasets."""
    print("\n" + "="*60)
    print("Example 1: Data Loading")
    print("="*60)
    
    # Load binding affinity data
    train_loader, val_loader, test_loader = get_binding_affinity_loaders(
        data_dir='./data/binding_affinity',
        batch_size=32,
        download=True
    )
    
    print(f"\nBinding Affinity Dataset:")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Inspect a batch
    batch = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  Molecules: {len(batch['smiles'])}")
    print(f"  Graph nodes: {batch['mol_graph'].num_nodes}")
    print(f"  Graph edges: {batch['mol_graph'].num_edges}")
    print(f"  Example SMILES: {batch['smiles'][0][:50]}...")
    print(f"  Example protein: {batch['protein_seq'][0][:50]}...")
    
    # Load ADMET data
    train_loader, val_loader, test_loader = get_admet_loaders(
        data_dir='./data/admet',
        batch_size=64,
        download=True
    )
    
    print(f"\nADMET Dataset:")
    print(f"  Training batches: {len(train_loader)}")
    
    batch = next(iter(train_loader))
    print(f"\nSample ADMET batch:")
    print(f"  Toxicity tasks: {batch['toxicity'].shape[1]}")
    print(f"  Solubility range: [{batch['solubility'].min():.2f}, {batch['solubility'].max():.2f}]")


def example_2_molecular_features():
    """Example 2: Converting SMILES to molecular graphs."""
    print("\n" + "="*60)
    print("Example 2: Molecular Feature Extraction")
    print("="*60)
    
    # Example molecules
    molecules = {
        "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "Imatinib": "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"
    }
    
    for name, smiles in molecules.items():
        graph = smiles_to_graph(smiles)
        if graph is not None:
            print(f"\n{name}:")
            print(f"  SMILES: {smiles}")
            print(f"  Atoms: {graph.num_nodes}")
            print(f"  Bonds: {graph.num_edges // 2}")  # Divided by 2 for undirected
            print(f"  Feature dimension: {graph.x.shape[1]}")


def example_3_model_prediction():
    """Example 3: Making predictions with trained models."""
    print("\n" + "="*60)
    print("Example 3: Model Prediction")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Initialize models
    print("\nInitializing models...")
    binding_model = BindingAffinityModel(
        mol_encoder_type='gin',
        mol_hidden_dim=256,
        mol_num_layers=4,
        protein_freeze=True
    ).to(device)
    
    admet_model = ADMETModel(
        encoder_type='gin',
        hidden_dim=256,
        num_layers=4
    ).to(device)
    
    # Example prediction
    smiles = "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"
    protein_seq = "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNH"
    
    print(f"\nPredicting for:")
    print(f"  SMILES: {smiles[:50]}...")
    print(f"  Protein: {protein_seq[:50]}...")
    
    # Convert to graph
    mol_graph = smiles_to_graph(smiles)
    batch = Batch.from_data_list([mol_graph]).to(device)
    
    # Predict
    binding_model.eval()
    admet_model.eval()
    
    with torch.no_grad():
        # Binding affinity
        affinity = binding_model(batch, [protein_seq])
        print(f"\nBinding Affinity: {affinity.item():.4f}")
        
        # ADMET
        admet_pred = admet_model.predict(batch)
        print(f"\nADMET Properties:")
        print(f"  Average Toxicity: {admet_pred['toxicity'][0].mean().item():.4f}")
        print(f"  Solubility: {admet_pred['solubility'][0].item():.4f}")
        print(f"  Permeability: {admet_pred['permeability'][0].item():.4f}")


def example_4_candidate_ranking():
    """Example 4: Ranking drug candidates."""
    print("\n" + "="*60)
    print("Example 4: Candidate Ranking")
    print("="*60)
    
    # Create scorer
    scorer = CombinedScorer(alpha=0.7, beta=0.3)
    
    # Example candidates
    candidates = [
        {
            'smiles': 'CC(=O)Oc1ccccc1C(=O)O',
            'binding_affinity': 5.2,
            'toxicity_prob': [0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1],
            'solubility': -1.5,
            'permeability': -5.2
        },
        {
            'smiles': 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
            'binding_affinity': 8.5,
            'toxicity_prob': [0.6, 0.7, 0.5, 0.8, 0.6, 0.7, 0.5, 0.6, 0.7, 0.5, 0.6, 0.7],
            'solubility': 0.5,
            'permeability': -6.0
        },
        {
            'smiles': 'CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5',
            'binding_affinity': 3.8,
            'toxicity_prob': [0.2, 0.3, 0.2, 0.4, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2],
            'solubility': -2.0,
            'permeability': -5.5
        }
    ]
    
    # Convert to numpy arrays
    import numpy as np
    for cand in candidates:
        cand['toxicity_prob'] = np.array(cand['toxicity_prob'])
    
    # Score candidates
    scored_candidates = scorer.score_candidates(candidates)
    
    # Display results
    print("\nCandidate Ranking:")
    print("-" * 60)
    
    # Sort by score
    scored_candidates.sort(key=lambda x: x.combined_score, reverse=True)
    
    for i, cand in enumerate(scored_candidates, 1):
        print(f"\nRank {i}:")
        print(f"  SMILES: {cand.smiles[:50]}...")
        print(f"  Binding Affinity: {cand.binding_affinity:.4f}")
        print(f"  Avg Toxicity: {cand.toxicity_prob.mean():.4f}")
        print(f"  Solubility: {cand.solubility:.4f}")
        print(f"  Permeability: {cand.permeability:.4f}")
        print(f"  Combined Score: {cand.combined_score:.4f}")


def example_5_batch_prediction():
    """Example 5: Batch prediction on multiple molecules."""
    print("\n" + "="*60)
    print("Example 5: Batch Prediction")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Initialize models
    binding_model = BindingAffinityModel().to(device)
    admet_model = ADMETModel().to(device)
    
    binding_model.eval()
    admet_model.eval()
    
    # Batch of molecules
    molecules = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(C)NCC(COc1ccccc1)O"
    ]
    
    protein_seq = "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNH"
    
    print(f"\nPredicting for {len(molecules)} molecules...")
    
    # Convert to graphs
    graphs = [smiles_to_graph(smiles) for smiles in molecules]
    graphs = [g for g in graphs if g is not None]
    
    if graphs:
        batch = Batch.from_data_list(graphs).to(device)
        
        with torch.no_grad():
            # Binding affinity
            affinities = binding_model(batch, [protein_seq] * len(graphs))
            
            # ADMET
            admet_preds = admet_model.predict(batch)
        
        # Display results
        print("\nResults:")
        print("-" * 60)
        
        for i, (smiles, affinity) in enumerate(zip(molecules, affinities)):
            print(f"\nMolecule {i+1}: {smiles}")
            print(f"  Binding Affinity: {affinity.item():.4f}")
            print(f"  Avg Toxicity: {admet_preds['toxicity'][i].mean().item():.4f}")
            print(f"  Solubility: {admet_preds['solubility'][i].item():.4f}")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("Drug Discovery Pipeline - Usage Examples")
    print("="*60)
    
    try:
        example_1_data_loading()
    except Exception as e:
        print(f"\nExample 1 failed: {e}")
    
    try:
        example_2_molecular_features()
    except Exception as e:
        print(f"\nExample 2 failed: {e}")
    
    try:
        example_3_model_prediction()
    except Exception as e:
        print(f"\nExample 3 failed: {e}")
    
    try:
        example_4_candidate_ranking()
    except Exception as e:
        print(f"\nExample 4 failed: {e}")
    
    try:
        example_5_batch_prediction()
    except Exception as e:
        print(f"\nExample 5 failed: {e}")
    
    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()

