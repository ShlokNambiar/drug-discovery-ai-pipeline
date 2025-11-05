"""
Drug Discovery AI Pipeline - Web Interface
===========================================
A user-friendly web interface for the drug discovery pipeline using Streamlit.
"""

import streamlit as st
import pandas as pd
from drug_discovery_pipeline import DrugDiscoveryPipeline, DrugPrediction
from rdkit import Chem
from rdkit.Chem import Draw
import io
import base64
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Drug Discovery AI Pipeline",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
    }
    .danger-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Example drugs library
EXAMPLE_DRUGS = {
    "Aspirin": {
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "description": "Common pain reliever and anti-inflammatory drug"
    },
    "Ibuprofen": {
        "smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "description": "Nonsteroidal anti-inflammatory drug (NSAID)"
    },
    "Caffeine": {
        "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "description": "Central nervous system stimulant"
    },
    "Paracetamol (Acetaminophen)": {
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "description": "Pain reliever and fever reducer"
    },
    "Penicillin G": {
        "smiles": "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
        "description": "Beta-lactam antibiotic"
    }
}

EXAMPLE_TARGETS = {
    "COX-2 (Cyclooxygenase-2)": {
        "sequence": "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGFYGENCSTPEFLTRIKLFLKPTPNTVHYILTHFKGFWNVVNNIPFLRNAIMSYVLTSRSHLIDSPPTYNADYGYKSWEAFSNLSYYTRALPPVPDDCPTPLGVKGKKQLPDSNEIVEKLLLRRKFIPD",
        "description": "Enzyme involved in inflammation and pain"
    },
    "COX-1 (Cyclooxygenase-1)": {
        "sequence": "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGFYGENCSTPEFLTRIKLFLKPTPNTVHYILTHFKGFWNVVNNIPFLRNAIMSYVLTSRSHLIDSPPTYNADYGYKSWEAFSNLSYYTRALPPVPDDCPTPLGVKGKKQLPDSNEIVEKLLLRRKFIPD",
        "description": "Enzyme that protects stomach lining"
    },
    "EGFR (Epidermal Growth Factor Receptor)": {
        "sequence": "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFM",
        "description": "Receptor involved in cell growth (cancer target)"
    }
}


@st.cache_resource
def load_pipeline():
    """Load the drug discovery pipeline (cached)."""
    with st.spinner("🔄 Loading AI models... This may take a minute..."):
        pipeline = DrugDiscoveryPipeline(device='cpu')
    return pipeline


def draw_molecule(smiles: str) -> Image:
    """Draw 2D structure of molecule from SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        img = Draw.MolToImage(mol, size=(400, 300))
        return img
    except:
        return None


def get_recommendation_box(prediction: DrugPrediction) -> str:
    """Get styled recommendation box based on prediction."""
    if "HIGHLY PROMISING" in prediction.recommendation:
        return f'<div class="success-box"><strong>✅ {prediction.recommendation}</strong></div>'
    elif "MODERATE POTENTIAL" in prediction.recommendation:
        return f'<div class="warning-box"><strong>⚠️ {prediction.recommendation}</strong></div>'
    else:
        return f'<div class="danger-box"><strong>❌ {prediction.recommendation}</strong></div>'


def main():
    # Header
    st.markdown('<div class="main-header">💊 Drug Discovery AI Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predict drug-target binding affinity and ADMET properties using AI</div>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("📋 About")
    st.sidebar.info(
        """
        This AI-powered pipeline predicts:
        
        🔬 **Binding Affinity**
        - How strongly a drug binds to a target protein
        - Lower KIBA score = Stronger binding
        
        🧪 **ADMET Properties**
        - **Toxicity**: Is the drug safe?
        - **Solubility**: Can it dissolve?
        - **Permeability**: Can it pass through membranes?
        
        📊 **Overall Assessment**
        - Comprehensive score (0-100)
        - Clear recommendation
        """
    )
    
    st.sidebar.title("🤖 Model Info")
    st.sidebar.success(
        """
        **GraphDTA Model**
        - 1.3M parameters
        - 70.87% accuracy
        
        **ADMET Model**
        - 1.9M parameters
        - 79.21% accuracy
        """
    )
    
    # Load pipeline
    try:
        pipeline = load_pipeline()
        st.success("✅ AI models loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.stop()
    
    # Main content
    st.markdown("---")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Use Example Drugs", "Enter Custom Drug"],
        horizontal=True
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💊 Drug Molecule")
        
        if input_method == "Use Example Drugs":
            drug_name = st.selectbox(
                "Select a drug:",
                list(EXAMPLE_DRUGS.keys())
            )
            drug_smiles = EXAMPLE_DRUGS[drug_name]["smiles"]
            st.info(f"ℹ️ {EXAMPLE_DRUGS[drug_name]['description']}")
            st.code(drug_smiles, language="text")
        else:
            drug_name = st.text_input("Drug name:", "My Drug")
            drug_smiles = st.text_area(
                "SMILES string:",
                "CC(=O)Oc1ccccc1C(=O)O",
                height=100,
                help="Enter the SMILES representation of your drug molecule"
            )
        
        # Draw molecule
        if drug_smiles:
            mol_img = draw_molecule(drug_smiles)
            if mol_img:
                st.image(mol_img, caption="Molecular Structure", use_container_width=True)
            else:
                st.warning("⚠️ Invalid SMILES string")
    
    with col2:
        st.subheader("🎯 Target Protein")
        
        target_name = st.selectbox(
            "Select a target:",
            list(EXAMPLE_TARGETS.keys())
        )
        target_sequence = EXAMPLE_TARGETS[target_name]["sequence"]
        st.info(f"ℹ️ {EXAMPLE_TARGETS[target_name]['description']}")
        
        with st.expander("View protein sequence"):
            st.code(target_sequence[:200] + "..." if len(target_sequence) > 200 else target_sequence)
    
    st.markdown("---")
    
    # Predict button
    if st.button("🚀 Run Prediction", type="primary", use_container_width=True):
        
        # Validate inputs
        if not drug_smiles or not target_sequence:
            st.error("❌ Please provide both drug SMILES and target sequence")
            return
        
        # Run prediction
        with st.spinner("🔬 Running AI prediction... This may take a few seconds..."):
            try:
                prediction = pipeline.evaluate_drug_candidate(
                    drug_smiles=drug_smiles,
                    target_sequence=target_sequence,
                    drug_name=drug_name,
                    target_name=target_name
                )
                
                st.success("✅ Prediction complete!")
                
                # Display results
                st.markdown("---")
                st.markdown("## 📊 Prediction Results")
                
                # Overall recommendation
                st.markdown(get_recommendation_box(prediction), unsafe_allow_html=True)
                
                # Metrics in columns
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        label="Overall Score",
                        value=f"{prediction.overall_score:.1f}/100",
                        help="Combined score based on all factors"
                    )
                
                with col2:
                    st.metric(
                        label="Binding Affinity",
                        value=f"{prediction.binding_affinity:.2f}",
                        delta=prediction.binding_strength,
                        help="KIBA score (lower = stronger binding)"
                    )
                
                with col3:
                    st.metric(
                        label="Toxicity Risk",
                        value=f"{prediction.toxicity_risk:.1f}%",
                        delta=prediction.toxicity_level,
                        delta_color="inverse",
                        help="Probability of toxic effects"
                    )
                
                with col4:
                    st.metric(
                        label="Solubility",
                        value=f"{prediction.solubility:.3f}",
                        help="Ability to dissolve in body fluids"
                    )
                
                # Detailed results
                st.markdown("---")
                st.markdown("### 📋 Detailed Analysis")
                
                tab1, tab2, tab3 = st.tabs(["🔬 Binding Affinity", "🧪 ADMET Properties", "📊 Summary"])
                
                with tab1:
                    st.markdown(f"""
                    **KIBA Score:** {prediction.binding_affinity:.2f}
                    
                    **Binding Strength:** {prediction.binding_strength}
                    
                    **Interpretation:**
                    - KIBA scores range from 0-15
                    - Lower scores indicate stronger binding
                    - Strong binding (< 10): Excellent drug candidate
                    - Moderate binding (10-12): Good candidate
                    - Weak binding (> 12): Poor candidate
                    
                    **Your Result:** {'✅ Good binding affinity!' if prediction.binding_affinity < 12 else '⚠️ Weak binding - may need optimization'}
                    """)
                
                with tab2:
                    st.markdown(f"""
                    **Toxicity Risk:** {prediction.toxicity_risk:.1f}% ({prediction.toxicity_level})
                    
                    **Solubility:** {prediction.solubility:.3f}
                    
                    **Permeability:** {prediction.permeability:.3f}
                    
                    **Interpretation:**
                    - **Toxicity < 20%:** Low risk ✅
                    - **Toxicity 20-50%:** Moderate risk ⚠️
                    - **Toxicity > 50%:** High risk ❌
                    
                    **Your Result:** {'✅ Safe drug profile!' if prediction.toxicity_risk < 20 else '⚠️ May have safety concerns'}
                    """)
                
                with tab3:
                    summary_data = {
                        "Metric": [
                            "Drug Name",
                            "Target Name",
                            "Overall Score",
                            "Binding Affinity",
                            "Binding Strength",
                            "Toxicity Risk",
                            "Toxicity Level",
                            "Solubility",
                            "Permeability",
                            "Recommendation"
                        ],
                        "Value": [
                            prediction.drug_name,
                            prediction.target_name,
                            f"{prediction.overall_score:.1f}/100",
                            f"{prediction.binding_affinity:.2f}",
                            prediction.binding_strength,
                            f"{prediction.toxicity_risk:.1f}%",
                            prediction.toxicity_level,
                            f"{prediction.solubility:.3f}",
                            f"{prediction.permeability:.3f}",
                            prediction.recommendation
                        ]
                    }
                    st.table(pd.DataFrame(summary_data))
                
            except Exception as e:
                st.error(f"❌ Error during prediction: {e}")
                st.exception(e)


if __name__ == "__main__":
    main()

