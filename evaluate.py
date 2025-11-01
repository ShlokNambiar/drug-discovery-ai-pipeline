"""
Evaluation script for combined drug discovery pipeline.
"""

import os
import yaml
import torch
import argparse
import pandas as pd

from src.models import BindingAffinityModel, ADMETModel
from src.data import get_binding_affinity_loaders
from src.evaluation import CombinedScorer, rank_candidates
from src.data.molecular_features import smiles_to_graph
from torch_geometric.data import Batch
from tqdm import tqdm


def load_config(config_path: str = 'config.yaml'):
    """Load configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_models(config, device='cpu'):
    """Load trained models."""
    
    # Initialize models
    binding_model = BindingAffinityModel(
        mol_encoder_type=config['molecule_encoder']['model_type'],
        mol_hidden_dim=config['molecule_encoder']['hidden_dim'],
        mol_num_layers=config['molecule_encoder']['num_layers'],
        protein_model_name=config['protein_encoder']['model_name'],
        protein_freeze=config['protein_encoder']['freeze'],
        hidden_dims=config['binding_affinity']['hidden_dims']
    )
    
    admet_model = ADMETModel(
        encoder_type=config['molecule_encoder']['model_type'],
        hidden_dim=config['molecule_encoder']['hidden_dim'],
        num_layers=config['molecule_encoder']['num_layers'],
        head_hidden_dims=config['admet']['hidden_dims']
    )
    
    # Load checkpoints
    binding_checkpoint = os.path.join(
        config['checkpoint']['save_dir'],
        'binding_affinity',
        'best.pt'
    )
    
    admet_checkpoint = os.path.join(
        config['checkpoint']['save_dir'],
        'admet',
        'best.pt'
    )
    
    if os.path.exists(binding_checkpoint):
        checkpoint = torch.load(binding_checkpoint, map_location=device)
        binding_model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ Loaded binding affinity model")
    else:
        print("✗ Binding affinity checkpoint not found")
    
    if os.path.exists(admet_checkpoint):
        checkpoint = torch.load(admet_checkpoint, map_location=device)
        admet_model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ Loaded ADMET model")
    else:
        print("✗ ADMET checkpoint not found")
    
    binding_model.to(device)
    admet_model.to(device)
    binding_model.eval()
    admet_model.eval()
    
    return binding_model, admet_model


def evaluate_on_test_set(binding_model, admet_model, test_loader, device, scorer):
    """Evaluate models on test set and rank candidates."""
    
    candidates = []
    
    print("\nEvaluating on test set...")
    
    with torch.no_grad():
        for batch in tqdm(test_loader):
            mol_graph = batch['mol_graph'].to(device)
            protein_seq = batch['protein_seq']
            smiles = batch['smiles']
            
            # Predict binding affinity
            affinity_pred = binding_model(mol_graph, protein_seq)
            
            # Predict ADMET
            admet_pred = admet_model.predict(mol_graph)
            
            # Collect candidates
            batch_size = len(smiles)
            for i in range(batch_size):
                candidates.append({
                    'smiles': smiles[i],
                    'protein_seq': protein_seq[i],
                    'binding_affinity': affinity_pred[i].item(),
                    'toxicity_prob': admet_pred['toxicity'][i].cpu().numpy(),
                    'solubility': admet_pred['solubility'][i].item(),
                    'permeability': admet_pred['permeability'][i].item()
                })
    
    # Score and rank
    print("\nScoring candidates...")
    scored_candidates = scorer.score_candidates(candidates)
    ranked_df = rank_candidates(scored_candidates, top_k=20)
    
    return ranked_df


def predict_single(binding_model, admet_model, smiles, protein_seq, device, scorer):
    """Predict for a single molecule."""
    
    # Convert SMILES to graph
    mol_graph = smiles_to_graph(smiles)
    if mol_graph is None:
        print(f"Error: Could not parse SMILES: {smiles}")
        return None
    
    # Create batch
    mol_graph = mol_graph.to(device)
    batch = Batch.from_data_list([mol_graph])
    
    with torch.no_grad():
        # Predict binding affinity
        affinity = binding_model(batch, [protein_seq])
        
        # Predict ADMET
        admet_pred = admet_model.predict(batch)
    
    # Compute combined score
    combined_score = scorer.compute_combined_score(
        affinity=affinity.item(),
        toxicity_probs=admet_pred['toxicity'][0].cpu().numpy(),
        solubility=admet_pred['solubility'][0].item(),
        permeability=admet_pred['permeability'][0].item()
    )
    
    results = {
        'smiles': smiles,
        'binding_affinity': affinity.item(),
        'avg_toxicity': admet_pred['toxicity'][0].mean().item(),
        'solubility': admet_pred['solubility'][0].item(),
        'permeability': admet_pred['permeability'][0].item(),
        'combined_score': combined_score
    }
    
    return results


def main(args):
    """Main evaluation function."""
    
    # Load configuration
    config = load_config(args.config)
    
    # Device
    device = args.device if args.device else config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    
    print(f"Using device: {device}")
    
    # Load models
    print("\nLoading models...")
    binding_model, admet_model = load_models(config, device)
    
    # Initialize scorer
    scorer = CombinedScorer(
        alpha=config['scoring']['alpha'],
        beta=config['scoring']['beta']
    )
    
    if args.smiles and args.protein:
        # Single prediction
        print("\n" + "="*50)
        print("Single Molecule Prediction")
        print("="*50)
        
        results = predict_single(
            binding_model,
            admet_model,
            args.smiles,
            args.protein,
            device,
            scorer
        )
        
        if results:
            print(f"\nResults for: {args.smiles}")
            print(f"Binding Affinity: {results['binding_affinity']:.4f}")
            print(f"Average Toxicity: {results['avg_toxicity']:.4f}")
            print(f"Solubility: {results['solubility']:.4f}")
            print(f"Permeability: {results['permeability']:.4f}")
            print(f"Combined Score: {results['combined_score']:.4f}")
    
    else:
        # Evaluate on test set
        print("\n" + "="*50)
        print("Test Set Evaluation")
        print("="*50)
        
        _, _, test_loader = get_binding_affinity_loaders(
            data_dir=config['data']['binding_affinity']['data_dir'],
            batch_size=32,
            download=False
        )
        
        ranked_df = evaluate_on_test_set(
            binding_model,
            admet_model,
            test_loader,
            device,
            scorer
        )
        
        print("\n" + "="*50)
        print("Top 20 Drug Candidates")
        print("="*50)
        print(ranked_df.to_string(index=False))
        
        # Save results
        output_path = args.output if args.output else 'ranked_candidates.csv'
        ranked_df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Drug Discovery Pipeline')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--smiles', type=str, default=None,
                       help='SMILES string for single prediction')
    parser.add_argument('--protein', type=str, default=None,
                       help='Protein sequence for single prediction')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path for ranked candidates')
    
    args = parser.parse_args()
    main(args)

