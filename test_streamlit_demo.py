"""
Quick test to verify Streamlit dashboard works
"""
import streamlit as st
import torch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data.molecular_features import smiles_to_graph
from models.molecular_encoder import GINEncoder
from models.protein_encoder import ProteinEncoder
from models.binding_affinity_model import BindingAffinityModel

st.title("🧬 AI Drug Discovery Pipeline - Demo")

st.markdown("""
### ✅ Installation Complete!

This is a demo to verify the Streamlit dashboard is working.

**Status:**
- ✅ All dependencies installed
- ✅ Models can be initialized
- ⏳ Training in progress (5 epochs completed)
- ⏳ Full training needed for accurate predictions

**Next Steps:**
1. Complete full training (100 epochs) for binding affinity model
2. Train ADMET model (80 epochs)
3. Make real predictions!
""")

st.header("Test Molecular Conversion")

# Test SMILES input
smiles = st.text_input("Enter a SMILES string:", value="CC(=O)Oc1ccccc1C(=O)O")

if st.button("Convert to Graph"):
    try:
        graph = smiles_to_graph(smiles)
        st.success(f"✅ Successfully converted!")
        st.write(f"- **Nodes (atoms)**: {graph.num_nodes}")
        st.write(f"- **Edges (bonds)**: {graph.num_edges}")
        st.write(f"- **Node features**: {graph.x.shape}")
        st.write(f"- **Edge features**: {graph.edge_attr.shape if graph.edge_attr is not None else 'None'}")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

st.header("Test Model Initialization")

if st.button("Initialize Models"):
    with st.spinner("Loading models..."):
        try:
            # Initialize models
            device = torch.device('cpu')
            
            mol_encoder = GINEncoder(
                in_channels=28,
                hidden_channels=256,
                num_layers=4,
                dropout=0.2
            ).to(device)
            
            protein_encoder = ProteinEncoder(
                model_name="facebook/esm2_t6_8M_UR50D",
                freeze=True
            ).to(device)
            
            model = BindingAffinityModel(
                mol_encoder=mol_encoder,
                protein_encoder=protein_encoder,
                hidden_dims=[512, 256, 128],
                dropout=0.3
            ).to(device)
            
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            st.success("✅ Models initialized successfully!")
            st.write(f"- **Total parameters**: {total_params:,}")
            st.write(f"- **Trainable parameters**: {trainable_params:,}")
            st.write(f"- **Device**: {device}")
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)

st.markdown("---")
st.markdown("""
### 📊 Training Progress

To complete the pipeline:

```bash
# Train binding affinity model (2-15 hours on CPU)
python train_binding_affinity.py --epochs 100 --device cpu --no-wandb

# Train ADMET model (1-10 hours on CPU)
python train_admet.py --epochs 80 --device cpu --no-wandb

# Launch full dashboard
streamlit run app/streamlit_app.py
```

**Current Status**: Demo mode - models not trained yet
""")

