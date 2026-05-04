import os
import subprocess
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
os.makedirs(DATA_DIR, exist_ok=True)

# 1. Download CodeXGLUE
print("==================================================")
print("1. Downloading CodeXGLUE Dataset")
print("==================================================")
codexglue_zip = os.path.join(DATA_DIR, "codexglue.zip")
if not os.path.exists(os.path.join(DATA_DIR, "function.json")):
    if not os.path.exists(codexglue_zip):
        try:
            import gdown
            print("  Downloading CodeXGLUE zip via gdown...")
            gdown.download(id="1x6hoF7G-tSYxg8AFybggypLZgMGDNHfF", output=codexglue_zip, quiet=False)
        except ImportError:
            print("  [ERROR] gdown not installed. Run: pip install gdown")
    
    if os.path.exists(codexglue_zip):
        print("  Extracting CodeXGLUE...")
        subprocess.run(["unzip", "-q", "-o", codexglue_zip, "-d", DATA_DIR])
        print("  CodeXGLUE extraction complete.")
else:
    print("  CodeXGLUE dataset already exists.")

# 2. Download OSF VDISC Dataset
print("\n==================================================")
print("2. Downloading OSF (VDISC) Dataset")
print("==================================================")
osf_links = {
    "VDISC_train.hdf5": "https://osf.io/download/6fexn/",
    "VDISC_validate.hdf5": "https://osf.io/download/43mzd/",
    "VDISC_test.hdf5": "https://osf.io/download/f9t6z/"
}

for filename, url in osf_links.items():
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        print(f"  Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"    -> Saved to {filepath}")
        except Exception as e:
            print(f"    [ERROR] Failed to download {filename}: {e}")
    else:
        print(f"  {filename} already exists.")

# 3. Kaggle Dataset
print("\n==================================================")
print("3. Handling Kaggle Dataset (CVE Descriptions)")
print("==================================================")
kaggle_csv = os.path.join(DATA_DIR, "CVE_CWE_2025.csv")
if not os.path.exists(kaggle_csv):
    print("  [INFO] The Kaggle dataset (andrewkronser/cve-common-vulnerabilities-and-exposures)")
    print("         contains CVE text descriptions, NOT source code snippets.")
    print("  To download it, you must have kaggle CLI configured (~/.kaggle/kaggle.json).")
    try:
        res = subprocess.run(["kaggle", "datasets", "download", "-d", "andrewkronser/cve-common-vulnerabilities-and-exposures", "-p", DATA_DIR, "--unzip"], capture_output=True, text=True)
        if res.returncode == 0:
            print("  Successfully downloaded Kaggle dataset via CLI.")
        else:
            print("  [SKIP] Kaggle CLI failed or is not configured. Please download manually if needed.")
    except FileNotFoundError:
        print("  [SKIP] 'kaggle' command not found. Please install kaggle API and download manually.")
else:
    print("  Kaggle dataset already exists.")

print("\n==================================================")
print("Data fetching complete. Ready for integration.")
print("==================================================")
