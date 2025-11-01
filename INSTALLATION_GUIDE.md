# 🔧 Complete Installation Guide for Windows

## Step 1: Install Python

1. **Download Python 3.9 or 3.10** (recommended)
   - Go to: https://www.python.org/downloads/
   - Download Python 3.10.x (NOT 3.12, as some packages may not be compatible)
   - **IMPORTANT**: Check "Add Python to PATH" during installation

2. **Verify Installation**
   ```cmd
   python --version
   ```
   Should show: `Python 3.10.x`

---

## Step 2: Install Conda (Recommended for RDKit)

1. **Download Miniconda** (lighter than Anaconda)
   - Go to: https://docs.conda.io/en/latest/miniconda.html
   - Download Windows installer (64-bit)
   - Install with default settings

2. **Verify Installation**
   ```cmd
   conda --version
   ```

---

## Step 3: Create Environment and Install Dependencies

### Option A: Using Conda (RECOMMENDED)

```cmd
# Open Anaconda Prompt (or Command Prompt)

# Navigate to project directory
cd "c:\Users\shlok\Downloads\JESHU MINI POJECT"

# Create conda environment
conda create -n drug-discovery python=3.10 -y

# Activate environment
conda activate drug-discovery

# Install RDKit (this is the tricky one!)
conda install -c conda-forge rdkit -y

# Install PyTorch with CUDA (if you have NVIDIA GPU)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# OR install PyTorch CPU-only (if no GPU)
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y

# Install PyTorch Geometric
pip install torch-geometric

# Install remaining dependencies
pip install transformers deepchem scikit-learn pandas numpy pyyaml tqdm wandb optuna streamlit plotly
```

### Option B: Using pip only (if conda doesn't work)

```cmd
# Navigate to project directory
cd "c:\Users\shlok\Downloads\JESHU MINI POJECT"

# Create virtual environment
python -m venv venv

# Activate environment
venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip

# Install PyTorch (CPU version)
pip install torch torchvision torchaudio

# Install PyTorch Geometric
pip install torch-geometric

# Install all dependencies
pip install -r requirements.txt

# Note: RDKit might fail with pip on Windows
# If it fails, you MUST use conda for RDKit
```

---

## Step 4: Verify Installation

```cmd
# Make sure environment is activated
conda activate drug-discovery  # or: venv\Scripts\activate

# Run test script
python test_installation.py
```

**Expected Output:**
```
✓ PyTorch
✓ PyTorch Geometric
✓ Hugging Face Transformers
✓ RDKit
✓ NumPy
✓ Pandas
...
✓ All tests passed! Installation is complete.
```

---

## Common Installation Issues

### Issue 1: RDKit Installation Fails

**Solution:**
```cmd
# MUST use conda
conda install -c conda-forge rdkit
```

### Issue 2: PyTorch Geometric Installation Fails

**Solution:**
```cmd
# Install dependencies first
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cpu.html

# Then install PyTorch Geometric
pip install torch-geometric
```

### Issue 3: CUDA Not Found (but you have NVIDIA GPU)

**Solution:**
```cmd
# Check CUDA version
nvidia-smi

# Install matching PyTorch version
# For CUDA 11.8:
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# For CUDA 12.1:
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

### Issue 4: "No module named 'deepchem'"

**Solution:**
```cmd
pip install deepchem
```

---

## Step 5: Download Datasets (Optional - Auto-downloads on first run)

The pipeline will automatically download datasets when you first run training.

**Manual download locations (if needed):**
- KIBA: Will auto-download to `data/binding_affinity/`
- Tox21: Will auto-download to `data/admet/`

---

## Next Steps

After successful installation:

1. **Test with examples:**
   ```cmd
   python examples\example_usage.py
   ```

2. **Quick training test:**
   ```cmd
   python train_binding_affinity.py --epochs 5 --device cpu
   ```

3. **Launch dashboard:**
   ```cmd
   streamlit run app\streamlit_app.py
   ```

---

## Environment Activation (Important!)

**Every time you open a new terminal**, activate the environment:

```cmd
# If using conda:
conda activate drug-discovery

# If using venv:
venv\Scripts\activate
```

You'll know it's activated when you see `(drug-discovery)` or `(venv)` at the start of your command prompt.

---

## Complete Installation Checklist

- [ ] Python 3.10 installed
- [ ] Conda installed (recommended)
- [ ] Environment created and activated
- [ ] RDKit installed successfully
- [ ] PyTorch installed
- [ ] PyTorch Geometric installed
- [ ] All other dependencies installed
- [ ] `python test_installation.py` passes
- [ ] Ready to run!

