"""
Streamlit Dashboard for Drug Discovery Pipeline
"""

import streamlit as st
import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
import plotly.graph_objects as go
import plotly.express as px
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import BindingAffinityModel, ADMETModel
from src.data.molecular_features import smiles_to_graph
from src.evaluation.scoring import CombinedScorer
from torch_geometric.data import Batch


# Page configuration
st.set_page_config(
    page_title="AI Drug Discovery Pipeline",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models(device='cpu'):
    """Load trained models."""
    try:
        # Initialize models
        binding_model = BindingAffinityModel(
            mol_encoder_type='gin',
            mol_hidden_dim=256,
            mol_num_layers=4,
            protein_freeze=True
        )
        
        admet_model = ADMETModel(
            encoder_type='gin',
            hidden_dim=256,
            num_layers=4
        )
        
        # Load checkpoints if available
        binding_checkpoint = './checkpoints/binding_affinity/best.pt'
        admet_checkpoint = './checkpoints/admet/best.pt'
        
        if os.path.exists(binding_checkpoint):
            checkpoint = torch.load(binding_checkpoint, map_location=device)
            binding_model.load_state_dict(checkpoint['model_state_dict'])
            st.sidebar.success("✅ Binding affinity model loaded")
        else:
            st.sidebar.warning("⚠️ Binding affinity model not trained yet")
        
        if os.path.exists(admet_checkpoint):
            checkpoint = torch.load(admet_checkpoint, map_location=device)
            admet_model.load_state_dict(checkpoint['model_state_dict'])
            st.sidebar.success("✅ ADMET model loaded")
        else:
            st.sidebar.warning("⚠️ ADMET model not trained yet")
        
        binding_model.eval()
        admet_model.eval()
        
        return binding_model, admet_model
    
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None


def visualize_molecule(smiles: str):
    """Visualize molecule from SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            st.error("Invalid SMILES string")
            return None
        
        img = Draw.MolToImage(mol, size=(400, 400))
        return img
    except Exception as e:
        st.error(f"Error visualizing molecule: {str(e)}")
        return None


def compute_molecular_properties(smiles: str):
    """Compute molecular properties."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        props = {
            'Molecular Weight': f"{Descriptors.MolWt(mol):.2f}",
            'LogP': f"{Descriptors.MolLogP(mol):.2f}",
            'H-Bond Donors': Descriptors.NumHDonors(mol),
            'H-Bond Acceptors': Descriptors.NumHAcceptors(mol),
            'TPSA': f"{Descriptors.TPSA(mol):.2f}",
            'Rotatable Bonds': Descriptors.NumRotatableBonds(mol),
            'Aromatic Rings': Descriptors.NumAromaticRings(mol)
        }
        return props
    except Exception as e:
        st.error(f"Error computing properties: {str(e)}")
        return None


def predict_binding_affinity(model, smiles: str, protein_seq: str, device='cpu'):
    """Predict binding affinity."""
    try:
        # Convert SMILES to graph
        mol_graph = smiles_to_graph(smiles)
        if mol_graph is None:
            return None
        
        # Create batch
        mol_graph = mol_graph.to(device)
        batch = Batch.from_data_list([mol_graph])
        
        # Predict
        with torch.no_grad():
            affinity = model(batch, [protein_seq])
        
        return affinity.item()
    
    except Exception as e:
        st.error(f"Error predicting binding affinity: {str(e)}")
        return None


def predict_admet(model, smiles: str, device='cpu'):
    """Predict ADMET properties."""
    try:
        # Convert SMILES to graph
        mol_graph = smiles_to_graph(smiles)
        if mol_graph is None:
            return None
        
        # Create batch
        mol_graph = mol_graph.to(device)
        batch = Batch.from_data_list([mol_graph])
        
        # Predict
        with torch.no_grad():
            predictions = model.predict(batch)
        
        results = {
            'toxicity_probs': predictions['toxicity'][0].cpu().numpy(),
            'solubility': predictions['solubility'][0].item(),
            'permeability': predictions['permeability'][0].item()
        }
        
        return results
    
    except Exception as e:
        st.error(f"Error predicting ADMET: {str(e)}")
        return None


def main():
    """Main application."""
    
    # Header
    st.markdown('<p class="main-header">💊 AI-Driven Drug Discovery Pipeline</p>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    This application predicts drug-target binding affinity and ADMET properties 
    using state-of-the-art graph neural networks and protein language models.
    """)
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    st.sidebar.info(f"Device: {device.upper()}")
    
    # Load models
    binding_model, admet_model = load_models(device)
    
    # Scoring parameters
    st.sidebar.subheader("Scoring Parameters")
    alpha = st.sidebar.slider("Affinity Weight (α)", 0.0, 1.0, 0.7, 0.05)
    beta = st.sidebar.slider("Toxicity Penalty (β)", 0.0, 1.0, 0.3, 0.05)
    
    scorer = CombinedScorer(alpha=alpha, beta=beta)
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔬 Single Prediction", "📊 Batch Analysis", "📖 About"])
    
    with tab1:
        st.header("Single Molecule Prediction")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Input")
            
            # Example molecules
            examples = {
                "Imatinib (Gleevec)": "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
                "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
                "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
            }
            
            example_choice = st.selectbox("Select Example", ["Custom"] + list(examples.keys()))
            
            if example_choice == "Custom":
                smiles = st.text_input("SMILES String", 
                                      "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5")
            else:
                smiles = examples[example_choice]
                st.text_input("SMILES String", smiles, disabled=True)
            
            protein_seq = st.text_area(
                "Protein Sequence (FASTA)",
                "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNH",
                height=100
            )
            
            predict_button = st.button("🚀 Predict", type="primary")
        
        with col2:
            st.subheader("Molecule Visualization")
            if smiles:
                img = visualize_molecule(smiles)
                if img:
                    st.image(img, use_container_width=True)
        
        if predict_button and binding_model and admet_model:
            st.divider()
            
            # Molecular properties
            st.subheader("📋 Molecular Properties")
            props = compute_molecular_properties(smiles)
            if props:
                prop_cols = st.columns(4)
                for i, (key, value) in enumerate(props.items()):
                    with prop_cols[i % 4]:
                        st.metric(key, value)
            
            st.divider()
            
            # Predictions
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("🎯 Binding Affinity")
                affinity = predict_binding_affinity(binding_model, smiles, protein_seq, device)
                if affinity is not None:
                    st.metric("Predicted Affinity (KIBA)", f"{affinity:.3f}")
                    st.caption("Lower values indicate stronger binding")
            
            with col2:
                st.subheader("☠️ Toxicity")
                admet_results = predict_admet(admet_model, smiles, device)
                if admet_results:
                    avg_tox = np.mean(admet_results['toxicity_probs'])
                    st.metric("Average Toxicity", f"{avg_tox:.3f}")
                    
                    # Toxicity radar chart
                    fig = go.Figure(data=go.Scatterpolar(
                        r=admet_results['toxicity_probs'],
                        theta=[f'Task {i+1}' for i in range(len(admet_results['toxicity_probs']))],
                        fill='toself'
                    ))
                    fig.update_layout(height=300, margin=dict(l=40, r=40, t=40, b=40))
                    st.plotly_chart(fig, use_container_width=True)
            
            with col3:
                st.subheader("💧 ADMET Properties")
                if admet_results:
                    st.metric("Solubility", f"{admet_results['solubility']:.3f}")
                    st.metric("Permeability", f"{admet_results['permeability']:.3f}")
            
            # Combined score
            if affinity is not None and admet_results is not None:
                st.divider()
                st.subheader("🏆 Combined Score")
                
                combined_score = scorer.compute_combined_score(
                    affinity=affinity,
                    toxicity_probs=admet_results['toxicity_probs'],
                    solubility=admet_results['solubility'],
                    permeability=admet_results['permeability']
                )
                
                st.metric("Final Score", f"{combined_score:.4f}", 
                         help="Higher is better. Combines affinity, toxicity, and ADMET properties.")
    
    with tab2:
        st.header("Batch Analysis")
        st.info("Upload a CSV file with 'smiles' and 'protein_seq' columns for batch prediction.")
        
        uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
        
        if uploaded_file and binding_model and admet_model:
            df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(df)} molecules")
            
            if st.button("Run Batch Prediction"):
                # Placeholder for batch prediction
                st.warning("Batch prediction feature coming soon!")
    
    with tab3:
        st.header("About This Application")
        
        st.markdown("""
        ### 🧬 AI-Driven Drug Discovery Pipeline
        
        This application implements a complete end-to-end drug discovery pipeline using:
        
        **Models:**
        - **Graph Neural Networks (GIN)** for molecular representation
        - **ESM2 Protein Language Model** for protein encoding
        - **Multi-task Learning** for ADMET prediction
        
        **Features:**
        - Drug-Target Binding Affinity Prediction
        - Toxicity Assessment (12 endpoints)
        - Solubility and Permeability Prediction
        - Combined Scoring for Candidate Ranking
        
        **Technologies:**
        - PyTorch & PyTorch Geometric
        - Hugging Face Transformers
        - RDKit for molecular processing
        - Streamlit for interactive UI
        
        **Developed by:** Biomedical Deep Learning Engineer
        """)


if __name__ == "__main__":
    main()

