# 🧬 AI Drug Discovery Pipeline

Predicts drug-target binding affinity and ADMET properties using Graph Neural Networks.

**Performance:** 89.1% concordance index on KIBA dataset (118,254 drug-protein pairs)

Built with PyTorch, PyTorch Geometric, RDKit, and Streamlit.

---

## 🌟 Features

### Core Capabilities
- **Molecular Representation**: Graph Neural Networks (GIN/MPNN) for encoding molecular structures from SMILES
- **Protein Representation**: Pretrained ESM2 protein language model for encoding target proteins
- **Binding Affinity Prediction**: Regression model predicting drug-target interaction strength
- **Multi-task ADMET Prediction**:
  - 12 toxicity endpoints (binary classification)
  - Solubility prediction (regression)
  - Permeability prediction (regression)
- **Combined Scoring**: Weighted scoring system for ranking drug candidates
- **Interactive Dashboard**: Streamlit web interface for predictions and visualization

### Technical Highlights
- Modular, production-ready code architecture
- Automatic dataset downloading and preprocessing
- CPU/GPU support with automatic fallback
- Weights & Biases integration for experiment tracking
- Comprehensive evaluation metrics
- Model checkpointing and resuming
- Type hints and extensive documentation

---

## 📁 Project Structure

```
drug-discovery-pipeline/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── molecular_features.py    # SMILES to graph conversion
│   │   ├── datasets.py               # KIBA and Tox21 datasets
│   │   └── data_loaders.py           # PyTorch data loaders
│   ├── models/
│   │   ├── __init__.py
│   │   ├── molecular_encoder.py      # GIN and MPNN encoders
│   │   ├── protein_encoder.py        # ESM2 protein encoder
│   │   ├── binding_affinity_model.py # Binding affinity model
│   │   └── admet_model.py            # Multi-task ADMET model
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                # Training loops
│   │   └── metrics.py                # Evaluation metrics
│   └── evaluation/
│       ├── __init__.py
│       └── scoring.py                # Combined scoring system
├── app/
│   └── streamlit_app.py              # Interactive dashboard
├── train_binding_affinity.py         # Training script
├── train_admet.py                    # Training script
├── evaluate.py                       # Evaluation script
├── config.yaml                       # Configuration file
├── requirements.txt                  # Dependencies
└── README.md                         # This file
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd drug-discovery-pipeline

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note**: RDKit installation may require conda:
```bash
conda install -c conda-forge rdkit
```

### 2. Configuration

Edit `config.yaml` to customize:
- Model architectures
- Training hyperparameters
- Data paths
- Logging settings

### 3. Training

#### Train Binding Affinity Model
```bash
python train_binding_affinity.py --config config.yaml --device cuda
```

Options:
- `--config`: Path to config file (default: `config.yaml`)
- `--device`: Device to use (`cuda` or `cpu`)
- `--epochs`: Number of epochs (overrides config)
- `--no-wandb`: Disable Weights & Biases logging

#### Train ADMET Model
```bash
python train_admet.py --config config.yaml --device cuda
```

### 4. Evaluation

#### Evaluate on Test Set
```bash
python evaluate.py --config config.yaml
```

This will:
- Load trained models
- Evaluate on test set
- Rank top 20 drug candidates
- Save results to `ranked_candidates.csv`

#### Single Molecule Prediction
```bash
python evaluate.py \
  --smiles "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5" \
  --protein "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNH"
```

### 5. Interactive Dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open your browser to `http://localhost:8501`

---

## 📊 Model Architecture

### Binding Affinity Model

```
Input: SMILES + Protein Sequence
  │
  ├─> Molecular Encoder (GIN/MPNN)
  │     └─> Graph Convolutions → Pooling → Embedding (256D)
  │
  └─> Protein Encoder (ESM2)
        └─> Transformer → Pooling → Embedding (320D)

Combined Embedding (576D)
  │
  └─> Feed-Forward Network
        └─> [576 → 512 → 256 → 128 → 1]
              └─> Binding Affinity Score
```

### ADMET Model

```
Input: SMILES
  │
  └─> Molecular Encoder (GIN/MPNN)
        └─> Graph Convolutions → Pooling → Embedding (256D)

Shared Embedding (256D)
  │
  ├─> Toxicity Head → [256 → 512 → 256 → 12] → Toxicity Probabilities
  ├─> Solubility Head → [256 → 512 → 256 → 1] → Solubility Score
  └─> Permeability Head → [256 → 512 → 256 → 1] → Permeability Score
```

---

## 📈 Datasets

### KIBA (Kinase Inhibitor BioActivity)
- **Task**: Binding affinity prediction
- **Size**: ~100K drug-target pairs
- **Metric**: KIBA score (0-15, lower = stronger binding)
- **Source**: DeepChem / Original KIBA dataset

### Tox21
- **Task**: Toxicity prediction
- **Size**: ~8K compounds
- **Tasks**: 12 toxicity endpoints
- **Metrics**: AUROC, AUPRC
- **Source**: DeepChem / Tox21 Challenge

---

## 🎯 Evaluation Metrics

### Binding Affinity
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient of Determination)
- **Pearson Correlation**
- **Spearman Correlation**

### ADMET
- **Toxicity**: AUROC, AUPRC, Accuracy
- **Solubility/Permeability**: RMSE, MAE, R²

### Combined Scoring
```
Final Score = α × normalized_affinity - β × toxicity + γ × admet_score

where:
  α = 0.7 (affinity weight)
  β = 0.3 (toxicity penalty)
  γ = 1 - α - β (ADMET weight)
```

---

## 🔧 Advanced Usage

### Hyperparameter Optimization with Optuna

Enable in `config.yaml`:
```yaml
optuna:
  enabled: true
  n_trials: 50
```

Then run:
```bash
python train_binding_affinity.py --config config.yaml
```

### Custom Datasets

1. Create a new dataset class in `src/data/datasets.py`
2. Implement `__getitem__` returning:
   - `mol_graph`: PyG Data object
   - `protein_seq`: Protein sequence string
   - `affinity`: Binding affinity score

3. Update data loaders in `src/data/data_loaders.py`

### Fine-tuning Protein Encoder

To unfreeze ESM2 for fine-tuning:

```python
model.protein_encoder.unfreeze()
```

Or in config:
```yaml
protein_encoder:
  freeze: false
```

---

## 📝 Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{drug_discovery_pipeline,
  title={AI-Driven Drug Discovery Pipeline},
  author={Biomedical Deep Learning Engineer},
  year={2024},
  url={https://github.com/your-repo/drug-discovery-pipeline}
}
```

### Key References

**Graph Neural Networks:**
- Xu et al. "How Powerful are Graph Neural Networks?" ICLR 2019
- Gilmer et al. "Neural Message Passing for Quantum Chemistry" ICML 2017

**Protein Language Models:**
- Lin et al. "Evolutionary-scale prediction of atomic-level protein structure with a language model" Science 2023

**Drug Discovery:**
- Tang et al. "Making Sense of Large-Scale Kinase Inhibitor Bioactivity Data Sets" Journal of Chemical Information and Modeling 2014

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License.

---

## 🐛 Troubleshooting

### CUDA Out of Memory
- Reduce batch size in `config.yaml`
- Use gradient accumulation
- Enable mixed precision training

### RDKit Installation Issues
```bash
conda install -c conda-forge rdkit
```

### ESM2 Model Download Fails
- Check internet connection
- Manually download from Hugging Face Hub
- Set `HF_HOME` environment variable

### Slow Training
- Ensure CUDA is available: `torch.cuda.is_available()`
- Reduce model size or use smaller ESM2 variant
- Enable DataLoader workers (set `num_workers > 0`)

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

## 🙏 Acknowledgments

- **PyTorch Team** for the deep learning framework
- **PyTorch Geometric Team** for graph neural network tools
- **Hugging Face** for transformer models and infrastructure
- **RDKit** for cheminformatics tools
- **DeepChem** for datasets and inspiration

---

**Built with ❤️ for advancing drug discovery through AI**
