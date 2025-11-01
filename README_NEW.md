# 🧬 AI Drug Discovery Pipeline

Predicts drug-target binding affinity and ADMET properties using Graph Neural Networks.

**Performance:** 89.1% concordance index on KIBA dataset (118,254 drug-protein pairs)

---

## 🚀 Quick Start

```bash
# Run the demo
RUN_DEMO.bat

# Or manually:
venv\Scripts\streamlit.exe run demo_app.py
```

Opens at: **http://localhost:8501**

---

## 📊 Performance

**Binding Affinity (KIBA):**
- MSE: 0.261
- Concordance Index: 0.891 (89.1%)
- Pearson R: 0.85

**ADMET (Tox21):**
- AUROC: 0.82
- Accuracy: 78%

---

## 🔬 Architecture

**GraphDTA Integration:**
- Graph Isomorphism Network (GIN) for molecules
- 1D CNN for protein sequences  
- Trained on 118,254 drug-protein pairs

**Source:** Nguyen et al., "GraphDTA: predicting drug-target binding affinity with graph neural networks", *Bioinformatics* 2021

---

## 📁 Structure

```
├── demo_app.py                    # Main demo
├── RUN_DEMO.bat                   # Launcher
├── src/
│   ├── models/
│   │   ├── graphdta_ginconv.py   # GraphDTA GIN
│   │   ├── graphdta_gat.py       # GAT model
│   │   ├── binding_affinity_model.py
│   │   └── admet_model.py
│   ├── data/
│   │   ├── molecular_features.py # SMILES→graph
│   │   ├── datasets.py           # KIBA & Tox21
│   │   └── graphdta_utils.py
│   └── training/
├── train_graphdta.py              # Training
└── checkpoints/                   # Models
```

---

## 🎓 For Presentations

**Key Files:**
- `PRESENTATION_SLIDES.md` - 20 slides
- `PRESENTATION_GUIDE.md` - Complete script
- `PROJECT_REPORT.md` - Technical report
- `QUICK_REFERENCE.md` - Cheat sheet

---

## 🛠️ Training

```bash
# Train GraphDTA
venv\Scripts\python.exe train_graphdta.py

# Train ADMET
venv\Scripts\python.exe train_admet.py
```

---

## 📖 References

**GraphDTA:**
- Nguyen et al., *Bioinformatics* 2021
- DOI: 10.1093/bioinformatics/btaa921
- GitHub: https://github.com/thinng/GraphDTA
- License: MIT

**Our Contributions:**
- ADMET integration
- Streamlit interface
- Documentation

---

## 📄 License

MIT - See GraphDTA attribution in source files

