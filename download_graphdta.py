"""
Download GraphDTA models and integrate into project.
Source: https://github.com/thinng/GraphDTA (MIT License)
"""

import os
import requests

def download_file(url, save_path):
    """Download a file from URL."""
    print(f"Downloading {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            f.write(response.content)
        print(f"✓ Saved to {save_path}")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def add_attribution(filepath):
    """Add attribution header."""
    header = '''"""
GraphDTA Model - Adapted from https://github.com/thinng/GraphDTA
Paper: Nguyen et al. "GraphDTA: predicting drug-target binding affinity with graph neural networks"
Bioinformatics, 2021. DOI: 10.1093/bioinformatics/btaa921
License: MIT
"""

'''
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if 'GraphDTA' not in content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(header + content)
            print(f"✓ Added attribution to {filepath}")
    except Exception as e:
        print(f"✗ Error adding attribution: {e}")

def main():
    print("=" * 60)
    print("Downloading GraphDTA Models")
    print("=" * 60)
    
    base_url = "https://raw.githubusercontent.com/thinng/GraphDTA/master"
    
    files = {
        "models/ginconv.py": "src/models/graphdta_ginconv.py",
        "models/gat.py": "src/models/graphdta_gat.py",
        "models/gat_gcn.py": "src/models/graphdta_gat_gcn.py",
        "models/gcn.py": "src/models/graphdta_gcn.py",
        "utils.py": "src/data/graphdta_utils.py",
    }
    
    success_count = 0
    for remote, local in files.items():
        url = f"{base_url}/{remote}"
        if download_file(url, local):
            add_attribution(local)
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"✓ Downloaded {success_count}/{len(files)} files successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()

