"""
Unified Drug Discovery Pipeline
================================
Uses both GraphDTA and ADMET models to comprehensively evaluate drug candidates.

This script:
1. Loads both trained models (GraphDTA for binding affinity, ADMET for drug properties)
2. Takes drug molecules (SMILES) and protein targets (sequences)
3. Predicts binding affinity, toxicity, solubility, and permeability
4. Generates comprehensive drug candidate reports
"""

import os
import yaml
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from src.models import ADMETModel
from src.models.graphdta_ginconv import GINConvNet
from src.data.molecular_features import smiles_to_graph
from torch_geometric.data import Batch


@dataclass
class DrugPrediction:
    """Container for drug prediction results."""
    drug_smiles: str
    drug_name: str
    target_sequence: str
    target_name: str
    
    # Binding affinity
    binding_affinity: float
    binding_strength: str
    
    # ADMET properties
    toxicity_risk: float  # 0-100%
    toxicity_level: str
    solubility: float
    permeability: float
    
    # Overall assessment
    overall_score: float
    recommendation: str


class DrugDiscoveryPipeline:
    """
    Unified pipeline for drug discovery using GraphDTA and ADMET models.
    """
    
    def __init__(self, 
                 graphdta_checkpoint: str = 'checkpoints/graphdta_best.pt',
                 admet_checkpoint: str = 'checkpoints/admet/best.pt',
                 config_path: str = 'config.yaml',
                 device: str = 'cpu'):
        """
        Initialize the drug discovery pipeline.
        
        Args:
            graphdta_checkpoint: Path to trained GraphDTA model
            admet_checkpoint: Path to trained ADMET model
            config_path: Path to configuration file
            device: Device to run models on ('cpu' or 'cuda')
        """
        self.device = torch.device(device)
        print("="*80)
        print("INITIALIZING DRUG DISCOVERY PIPELINE")
        print("="*80)
        print(f"Device: {self.device}")
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load GraphDTA model
        print("\n📊 Loading GraphDTA Model (Binding Affinity)...")
        self.graphdta_model = self._load_graphdta_model(graphdta_checkpoint)
        print("✅ GraphDTA model loaded successfully!")
        
        # Load ADMET model
        print("\n🧪 Loading ADMET Model (Toxicity, Solubility, Permeability)...")
        self.admet_model = self._load_admet_model(admet_checkpoint)
        print("✅ ADMET model loaded successfully!")
        
        print("\n" + "="*80)
        print("✅ PIPELINE READY FOR DRUG DISCOVERY!")
        print("="*80)
    
    def _load_graphdta_model(self, checkpoint_path: str) -> GINConvNet:
        """Load trained GraphDTA model."""
        # Initialize model with GraphDTA architecture
        model = GINConvNet(
            n_output=1,
            num_features_xd=78,  # Molecular features
            num_features_xt=26,  # Protein features (26 amino acids + 1 padding = 27 total)
            n_filters=32,
            embed_dim=128,
            output_dim=128,
            dropout=0.2
        )

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()

        return model

    def _seq_cat(self, prot: str) -> np.ndarray:
        """Encode protein sequence to integers."""
        seq_voc = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
        seq_dict = {v:(i+1) for i,v in enumerate(seq_voc)}
        max_seq_len = 1000

        x = np.zeros(max_seq_len, dtype=np.int64)
        for i, ch in enumerate(prot[:max_seq_len]):
            x[i] = seq_dict.get(ch, 0)
        return x
    
    def _load_admet_model(self, checkpoint_path: str) -> ADMETModel:
        """Load trained ADMET model."""
        # Load checkpoint first to detect architecture
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint['model_state_dict']
        
        # Detect input_dim from checkpoint
        node_encoder_shape = state_dict['encoder.node_encoder.weight'].shape
        input_dim = node_encoder_shape[1]
        
        # Initialize model
        model = ADMETModel(
            encoder_type=self.config['molecule_encoder']['model_type'],
            input_dim=input_dim,
            hidden_dim=self.config['molecule_encoder']['hidden_dim'],
            num_layers=self.config['molecule_encoder']['num_layers'],
            head_hidden_dims=self.config['admet']['hidden_dims']
        )
        
        # Load checkpoint
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def predict_binding_affinity(self, drug_smiles: str, target_sequence: str) -> float:
        """
        Predict binding affinity between drug and target.

        Args:
            drug_smiles: SMILES string of drug molecule
            target_sequence: Amino acid sequence of target protein

        Returns:
            Predicted KIBA score (lower = stronger binding)
        """
        # Convert drug to graph
        mol_graph = smiles_to_graph(drug_smiles)

        # Convert protein sequence to encoded format
        protein_encoded = self._seq_cat(target_sequence)

        # Create batch
        batch_data = Batch.from_data_list([mol_graph])
        batch_data.target = torch.LongTensor([protein_encoded])
        batch_data = batch_data.to(self.device)

        # Predict
        with torch.no_grad():
            prediction = self.graphdta_model(batch_data)

        return prediction.item()
    
    def predict_admet(self, drug_smiles: str) -> Dict[str, float]:
        """
        Predict ADMET properties of drug molecule.
        
        Args:
            drug_smiles: SMILES string of drug molecule
            
        Returns:
            Dictionary with toxicity, solubility, and permeability predictions
        """
        # Convert drug to graph
        mol_graph = smiles_to_graph(drug_smiles)
        mol_graph = mol_graph.to(self.device)
        
        # Predict
        with torch.no_grad():
            predictions = self.admet_model(mol_graph)
        
        # Extract predictions
        toxicity_probs = torch.sigmoid(predictions['toxicity']).cpu().numpy()[0]  # 12 tasks
        solubility = predictions['solubility'].cpu().item()
        permeability = predictions['permeability'].cpu().item()
        
        # Calculate average toxicity risk
        toxicity_risk = np.mean(toxicity_probs) * 100  # Convert to percentage
        
        return {
            'toxicity_risk': toxicity_risk,
            'toxicity_probs': toxicity_probs,
            'solubility': solubility,
            'permeability': permeability
        }
    
    def evaluate_drug_candidate(self,
                                drug_smiles: str,
                                target_sequence: str,
                                drug_name: str = "Unknown Drug",
                                target_name: str = "Unknown Target") -> DrugPrediction:
        """
        Comprehensive evaluation of a drug candidate.
        
        Args:
            drug_smiles: SMILES string of drug molecule
            target_sequence: Amino acid sequence of target protein
            drug_name: Name of the drug (for reporting)
            target_name: Name of the target (for reporting)
            
        Returns:
            DrugPrediction object with all predictions and assessments
        """
        print(f"\n{'='*80}")
        print(f"EVALUATING: {drug_name} → {target_name}")
        print(f"{'='*80}")
        
        # Predict binding affinity
        print("🔬 Predicting binding affinity...")
        binding_affinity = self.predict_binding_affinity(drug_smiles, target_sequence)
        
        # Interpret binding strength (KIBA scale: 0-15, lower = stronger)
        if binding_affinity < 10:
            binding_strength = "Strong"
        elif binding_affinity < 12:
            binding_strength = "Moderate"
        else:
            binding_strength = "Weak"
        
        # Predict ADMET properties
        print("🧪 Predicting ADMET properties...")
        admet_results = self.predict_admet(drug_smiles)
        
        # Interpret toxicity level
        toxicity_risk = admet_results['toxicity_risk']
        if toxicity_risk < 20:
            toxicity_level = "Low"
        elif toxicity_risk < 50:
            toxicity_level = "Moderate"
        else:
            toxicity_level = "High"
        
        # Calculate overall score (0-100, higher = better)
        # Factors: binding strength (40%), low toxicity (40%), good solubility (10%), good permeability (10%)
        binding_score = max(0, (15 - binding_affinity) / 15 * 100)  # Normalize KIBA to 0-100
        toxicity_score = 100 - toxicity_risk  # Lower toxicity = higher score
        solubility_score = min(100, max(0, (admet_results['solubility'] + 5) / 10 * 100))  # Normalize
        permeability_score = min(100, max(0, (admet_results['permeability'] + 5) / 10 * 100))  # Normalize
        
        overall_score = (
            0.4 * binding_score +
            0.4 * toxicity_score +
            0.1 * solubility_score +
            0.1 * permeability_score
        )
        
        # Generate recommendation
        if overall_score >= 70 and binding_strength in ["Strong", "Moderate"] and toxicity_level == "Low":
            recommendation = "✅ HIGHLY PROMISING - Recommend for further testing"
        elif overall_score >= 50 and toxicity_level != "High":
            recommendation = "⚠️ MODERATE POTENTIAL - Consider with caution"
        else:
            recommendation = "❌ NOT RECOMMENDED - High risk or poor binding"
        
        # Create prediction object
        prediction = DrugPrediction(
            drug_smiles=drug_smiles,
            drug_name=drug_name,
            target_sequence=target_sequence,
            target_name=target_name,
            binding_affinity=binding_affinity,
            binding_strength=binding_strength,
            toxicity_risk=toxicity_risk,
            toxicity_level=toxicity_level,
            solubility=admet_results['solubility'],
            permeability=admet_results['permeability'],
            overall_score=overall_score,
            recommendation=recommendation
        )
        
        return prediction
    
    def print_report(self, prediction: DrugPrediction):
        """Print a comprehensive drug evaluation report."""
        print(f"\n{'='*80}")
        print(f"DRUG DISCOVERY REPORT")
        print(f"{'='*80}")
        print(f"\n📋 DRUG INFORMATION:")
        print(f"   Drug Name: {prediction.drug_name}")
        print(f"   SMILES: {prediction.drug_smiles}")
        print(f"   Target: {prediction.target_name}")
        
        print(f"\n🔬 BINDING AFFINITY PREDICTION:")
        print(f"   KIBA Score: {prediction.binding_affinity:.2f}")
        print(f"   Binding Strength: {prediction.binding_strength}")
        print(f"   Interpretation: {'Lower KIBA = Stronger binding' if prediction.binding_affinity < 12 else 'Weak binding detected'}")
        
        print(f"\n🧪 ADMET PROPERTIES:")
        print(f"   Toxicity Risk: {prediction.toxicity_risk:.1f}% ({prediction.toxicity_level})")
        print(f"   Solubility: {prediction.solubility:.3f}")
        print(f"   Permeability: {prediction.permeability:.3f}")
        
        print(f"\n📊 OVERALL ASSESSMENT:")
        print(f"   Overall Score: {prediction.overall_score:.1f}/100")
        print(f"   Recommendation: {prediction.recommendation}")
        
        print(f"\n{'='*80}\n")


def main():
    """Demo of the drug discovery pipeline."""
    
    # Initialize pipeline
    pipeline = DrugDiscoveryPipeline(device='cpu')
    
    # Example drug candidates and targets
    examples = [
        {
            'drug_name': 'Aspirin',
            'drug_smiles': 'CC(=O)Oc1ccccc1C(=O)O',
            'target_name': 'COX-2 (Cyclooxygenase-2)',
            'target_sequence': 'MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGFYGENCSTPEFLTRIKLFLKPTPNTVHYILTHFKGFWNVVNNIPFLRNAIMSYVLTSRSHLIDSPPTYNADYGYKSWEAFSNLSYYTRALPPVPDDCPTPLGVKGKKQLPDSNEIVEKLLLRRKFIPD'
        },
        {
            'drug_name': 'Ibuprofen',
            'drug_smiles': 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
            'target_name': 'COX-1 (Cyclooxygenase-1)',
            'target_sequence': 'MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGFYGENCSTPEFLTRIKLFLKPTPNTVHYILTHFKGFWNVVNNIPFLRNAIMSYVLTSRSHLIDSPPTYNADYGYKSWEAFSNLSYYTRALPPVPDDCPTPLGVKGKKQLPDSNEIVEKLLLRRKFIPD'
        }
    ]
    
    print("\n" + "="*80)
    print("RUNNING DRUG DISCOVERY PIPELINE - DEMO")
    print("="*80)
    
    # Evaluate each drug candidate
    results = []
    for example in examples:
        prediction = pipeline.evaluate_drug_candidate(
            drug_smiles=example['drug_smiles'],
            target_sequence=example['target_sequence'],
            drug_name=example['drug_name'],
            target_name=example['target_name']
        )
        pipeline.print_report(prediction)
        results.append(prediction)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY OF ALL CANDIDATES")
    print("="*80)
    for pred in results:
        print(f"\n{pred.drug_name} → {pred.target_name}")
        print(f"  Overall Score: {pred.overall_score:.1f}/100")
        print(f"  {pred.recommendation}")
    
    print("\n" + "="*80)
    print("✅ PIPELINE DEMO COMPLETE!")
    print("="*80)


if __name__ == '__main__':
    main()

