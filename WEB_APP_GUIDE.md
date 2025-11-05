# 🌐 Web App User Guide

## 🚀 How to Launch the Web Interface

### **Step 1: Navigate to the project directory**
```bash
cd drug-discovery-ai-pipeline
```

### **Step 2: Launch the Streamlit app**
```bash
./venv/bin/streamlit run app.py
```

### **Step 3: Access the web interface**
The app will automatically open in your browser at:
- **Local URL**: http://localhost:8501
- **Network URL**: http://10.0.34.84:8501 (accessible from other devices on your network)

---

## 📖 How to Use the Web Interface

### **1. Choose Input Method**

You have two options:

#### **Option A: Use Example Drugs** (Recommended for first-time users)
- Select from pre-loaded drugs: Aspirin, Ibuprofen, Caffeine, Paracetamol, Penicillin G
- Each example includes a description and valid SMILES string
- Perfect for testing and learning

#### **Option B: Enter Custom Drug**
- Enter your own drug name
- Provide a SMILES string for your molecule
- Great for testing your own drug candidates

### **2. Select Drug Molecule**

**If using examples:**
- Choose a drug from the dropdown menu
- View the drug description
- See the SMILES string
- View the 2D molecular structure

**If entering custom:**
- Type your drug name
- Paste or type the SMILES string
- The molecular structure will be displayed automatically

### **3. Select Target Protein**

Choose from pre-loaded protein targets:
- **COX-2 (Cyclooxygenase-2)**: Inflammation and pain enzyme
- **COX-1 (Cyclooxygenase-1)**: Stomach lining protection enzyme
- **EGFR (Epidermal Growth Factor Receptor)**: Cancer target

Each target includes:
- Description of the protein's function
- Full amino acid sequence (expandable)

### **4. Run Prediction**

Click the **"🚀 Run Prediction"** button to:
- Load both AI models (GraphDTA + ADMET)
- Analyze the drug-target interaction
- Predict ADMET properties
- Generate comprehensive report

**Note**: First prediction may take 30-60 seconds as models load. Subsequent predictions are faster!

### **5. View Results**

The results page shows:

#### **Overall Recommendation**
- ✅ **Highly Promising**: Excellent candidate for further testing
- ⚠️ **Moderate Potential**: Consider with caution
- ❌ **Not Recommended**: High risk or poor binding

#### **Key Metrics** (displayed as cards)
1. **Overall Score** (0-100): Combined assessment
2. **Binding Affinity** (KIBA score): Lower = stronger binding
3. **Toxicity Risk** (%): Lower = safer
4. **Solubility**: Ability to dissolve

#### **Detailed Analysis Tabs**

**Tab 1: 🔬 Binding Affinity**
- KIBA score and interpretation
- Binding strength classification
- Guidance on what the score means

**Tab 2: 🧪 ADMET Properties**
- Toxicity risk percentage and level
- Solubility value
- Permeability value
- Safety assessment

**Tab 3: 📊 Summary**
- Complete table of all predictions
- All metrics in one place
- Easy to copy/export

---

## 🎯 Understanding the Results

### **Binding Affinity (KIBA Score)**

| KIBA Score | Binding Strength | Interpretation |
|------------|------------------|----------------|
| **< 10** | Strong | ✅ Excellent drug candidate |
| **10-12** | Moderate | ⚠️ Good candidate |
| **> 12** | Weak | ❌ Poor candidate |

**Lower KIBA scores = Stronger binding = Better drug candidate**

### **Toxicity Risk**

| Risk % | Level | Interpretation |
|--------|-------|----------------|
| **< 20%** | Low | ✅ Safe drug profile |
| **20-50%** | Moderate | ⚠️ May have safety concerns |
| **> 50%** | High | ❌ Significant safety risks |

### **Overall Score**

| Score | Recommendation | Action |
|-------|----------------|--------|
| **70-100** | Highly Promising | ✅ Recommend for further testing |
| **50-70** | Moderate Potential | ⚠️ Consider with caution |
| **< 50** | Not Recommended | ❌ High risk or poor binding |

---

## 💡 Tips for Best Results

### **For Drug Input:**
- ✅ Use valid SMILES strings (check with RDKit if unsure)
- ✅ Start with example drugs to understand the interface
- ✅ Keep SMILES strings simple and clean
- ❌ Avoid very large molecules (> 100 atoms)

### **For Target Input:**
- ✅ Use the pre-loaded targets for reliable results
- ✅ Ensure protein sequences are valid amino acid sequences
- ✅ Keep sequences under 1000 amino acids for best performance

### **For Interpretation:**
- ✅ Consider all metrics together, not just one
- ✅ Lower binding affinity + low toxicity = best candidates
- ✅ Use the recommendation as a guide, not absolute truth
- ✅ Remember: AI predictions should be validated in the lab

---

## 🔧 Troubleshooting

### **Problem: Web app won't start**

**Solution:**
```bash
# Check if Streamlit is installed
./venv/bin/pip list | grep streamlit

# If not installed, install it
./venv/bin/pip install streamlit pillow

# Try a different port
./venv/bin/streamlit run app.py --server.port 8502
```

### **Problem: Models taking too long to load**

**Solution:**
- First load takes 30-60 seconds (models are cached after)
- Ensure you have at least 2 GB free RAM
- Close other applications to free up memory
- Be patient - it's worth the wait!

### **Problem: Invalid SMILES error**

**Solution:**
- Check your SMILES string for typos
- Use a SMILES validator online
- Try one of the example drugs first
- Ensure no special characters or spaces

### **Problem: Prediction fails**

**Solution:**
- Check that both drug and target are provided
- Ensure SMILES string is valid
- Try refreshing the page
- Check the terminal for error messages

### **Problem: Can't see molecular structure**

**Solution:**
- Ensure RDKit is installed: `./venv/bin/pip install rdkit`
- Check that SMILES string is valid
- Try a simpler molecule first

---

## 📊 Example Predictions

### **Aspirin → COX-2**
- **Binding Affinity**: 10.39 (Moderate)
- **Toxicity Risk**: 3.4% (Low)
- **Overall Score**: 60.9/100
- **Recommendation**: ⚠️ Moderate potential

### **Ibuprofen → COX-1**
- **Binding Affinity**: 10.84 (Moderate)
- **Toxicity Risk**: 1.7% (Low)
- **Overall Score**: 60.4/100
- **Recommendation**: ⚠️ Moderate potential

---

## 🎓 Learning Resources

### **What is SMILES?**
SMILES (Simplified Molecular Input Line Entry System) is a way to represent molecular structures as text strings.

Example: `CC(=O)Oc1ccccc1C(=O)O` = Aspirin

### **What is KIBA?**
KIBA (Kinase Inhibitor Bioactivity) is a scale for measuring drug-target binding affinity. Lower scores indicate stronger binding.

### **What is ADMET?**
- **A**bsorption: Can the drug be absorbed?
- **D**istribution: Can it reach the target?
- **M**etabolism: How is it broken down?
- **E**xcretion: How is it eliminated?
- **T**oxicity: Is it harmful?

---

## 🎉 Have Fun Discovering Drugs!

The web interface makes it easy to:
- ✅ Test different drug-target combinations
- ✅ Compare multiple drug candidates
- ✅ Learn about drug discovery
- ✅ Explore AI in healthcare

**Remember**: These are AI predictions. Always validate results with experimental data before making real-world decisions!

---

## 📞 Need Help?

If you encounter issues:
1. Check this guide's troubleshooting section
2. Review the terminal output for error messages
3. Try the example drugs first to ensure everything works
4. Make sure all dependencies are installed

**Happy drug discovery!** 💊🔬🧪

