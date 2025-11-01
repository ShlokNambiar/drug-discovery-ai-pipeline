"""
Installation test script for Drug Discovery Pipeline.

This script verifies that all dependencies are correctly installed
and the pipeline components are working.
"""

import sys
import importlib


def test_import(module_name, package_name=None):
    """Test if a module can be imported."""
    try:
        importlib.import_module(module_name)
        print(f"✓ {package_name or module_name}")
        return True
    except ImportError as e:
        print(f"✗ {package_name or module_name}: {str(e)}")
        return False


def test_cuda():
    """Test CUDA availability."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available (Device: {torch.cuda.get_device_name(0)})")
            return True
        else:
            print("⚠ CUDA not available (CPU mode will be used)")
            return True
    except Exception as e:
        print(f"✗ CUDA test failed: {str(e)}")
        return False


def test_rdkit():
    """Test RDKit functionality."""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCO")
        if mol is not None:
            print("✓ RDKit working correctly")
            return True
        else:
            print("✗ RDKit: Cannot parse SMILES")
            return False
    except Exception as e:
        print(f"✗ RDKit test failed: {str(e)}")
        return False


def test_transformers():
    """Test Hugging Face Transformers."""
    try:
        from transformers import AutoTokenizer
        # Try to load a small tokenizer
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        print("✓ Transformers working correctly")
        return True
    except Exception as e:
        print(f"⚠ Transformers: {str(e)}")
        print("  (This is okay - models will download on first use)")
        return True


def test_torch_geometric():
    """Test PyTorch Geometric."""
    try:
        from torch_geometric.data import Data
        import torch
        
        # Create a simple graph
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        x = torch.tensor([[1], [2]], dtype=torch.float)
        data = Data(x=x, edge_index=edge_index.t().contiguous())
        
        print("✓ PyTorch Geometric working correctly")
        return True
    except Exception as e:
        print(f"✗ PyTorch Geometric test failed: {str(e)}")
        return False


def test_pipeline_imports():
    """Test pipeline module imports."""
    try:
        from src.data import smiles_to_graph, KIBADataset, Tox21Dataset
        from src.models import BindingAffinityModel, ADMETModel
        from src.training import BindingAffinityTrainer, ADMETTrainer
        from src.evaluation import CombinedScorer
        
        print("✓ All pipeline modules imported successfully")
        return True
    except Exception as e:
        print(f"✗ Pipeline import failed: {str(e)}")
        return False


def test_molecular_conversion():
    """Test SMILES to graph conversion."""
    try:
        from src.data.molecular_features import smiles_to_graph
        
        # Test with a simple molecule (ethanol)
        smiles = "CCO"
        graph = smiles_to_graph(smiles)
        
        if graph is not None:
            print(f"✓ Molecular conversion working (nodes: {graph.num_nodes})")
            return True
        else:
            print("✗ Molecular conversion failed")
            return False
    except Exception as e:
        print(f"✗ Molecular conversion test failed: {str(e)}")
        return False


def test_model_initialization():
    """Test model initialization."""
    try:
        import torch
        from src.models import BindingAffinityModel, ADMETModel
        
        # Test binding affinity model
        binding_model = BindingAffinityModel(
            mol_encoder_type='gin',
            mol_hidden_dim=64,  # Small for testing
            mol_num_layers=2,
            protein_freeze=True
        )
        
        # Test ADMET model
        admet_model = ADMETModel(
            encoder_type='gin',
            hidden_dim=64,
            num_layers=2
        )
        
        print("✓ Models initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Model initialization failed: {str(e)}")
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("Drug Discovery Pipeline - Installation Test")
    print("="*60)
    print()
    
    print("Testing Core Dependencies:")
    print("-" * 60)
    
    results = []
    
    # Core dependencies
    results.append(test_import("torch", "PyTorch"))
    results.append(test_import("torch_geometric", "PyTorch Geometric"))
    results.append(test_import("transformers", "Hugging Face Transformers"))
    results.append(test_import("rdkit", "RDKit"))
    results.append(test_import("numpy", "NumPy"))
    results.append(test_import("pandas", "Pandas"))
    results.append(test_import("sklearn", "Scikit-learn"))
    results.append(test_import("yaml", "PyYAML"))
    results.append(test_import("tqdm", "tqdm"))
    results.append(test_import("streamlit", "Streamlit"))
    
    print()
    print("Testing Optional Dependencies:")
    print("-" * 60)
    
    test_import("wandb", "Weights & Biases")
    test_import("optuna", "Optuna")
    test_import("plotly", "Plotly")
    
    print()
    print("Testing Functionality:")
    print("-" * 60)
    
    results.append(test_cuda())
    results.append(test_rdkit())
    results.append(test_transformers())
    results.append(test_torch_geometric())
    
    print()
    print("Testing Pipeline Components:")
    print("-" * 60)
    
    results.append(test_pipeline_imports())
    results.append(test_molecular_conversion())
    results.append(test_model_initialization())
    
    print()
    print("="*60)
    
    if all(results):
        print("✓ All tests passed! Installation is complete.")
        print()
        print("Next steps:")
        print("  1. Review config.yaml for configuration")
        print("  2. Run: python train_binding_affinity.py --epochs 5")
        print("  3. Run: streamlit run app/streamlit_app.py")
        return 0
    else:
        print("✗ Some tests failed. Please check the errors above.")
        print()
        print("Common solutions:")
        print("  - Install missing packages: pip install -r requirements.txt")
        print("  - Install RDKit: conda install -c conda-forge rdkit")
        print("  - Check CUDA installation if GPU is required")
        return 1


if __name__ == "__main__":
    sys.exit(main())

