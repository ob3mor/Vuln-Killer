# AI-Powered Vulnerability Detection (ANN-SAST)

> Static Analysis Security Testing module powered by an Artificial Neural Network.
> Classifies source code snippets as **Vulnerable** or **Safe** with confidence scoring.

---

## Pipeline Overview

```
Raw Source Code --> Regex Cleaning --> TF-IDF Vectorization --> 3-Layer ANN --> Vulnerability Score
```

| Component        | Technology                                      |
| ---------------- | ----------------------------------------------- |
| **Preprocessing**| Regex cleaning + TF-IDF (scikit-learn, 3000 features) |
| **Model**        | 3-layer ANN: 512 > 256 > 128 > 1 with BatchNorm & Dropout |
| **Training**     | Adam + EarlyStopping + Class Weighting          |
| **Output**       | Binary classification with confidence `[0.0 - 1.0]` |
| **Datasets**     | CodeXGLUE (Devign) + OSF VDISC (1.27M functions)|

---

## Project Structure

```
.
├── core_engine.py       # Backend: cleaning, vectorization, model, inference
├── presentation.ipynb   # Kaggle notebook for training & live demo
├── test_local.py        # Local testing with PyTorch backend
├── download_data.py     # Automated dataset downloader
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes data & generated artifacts
└── dataset/             # (auto-created by download_data.py)
    ├── function.json        # CodeXGLUE (Devign) dataset
    ├── VDISC_train.hdf5     # OSF VDISC training split
    ├── VDISC_validate.hdf5  # OSF VDISC validation split
    └── VDISC_test.hdf5      # OSF VDISC test split
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/ann-vulnerability-detector.git
cd ann-vulnerability-detector
pip install -r requirements.txt
```

### 2. Download Datasets

```bash
python download_data.py
```

This fetches **CodeXGLUE** and **OSF VDISC** into the `dataset/` folder automatically.

### 3. Run Locally (PyTorch)

```bash
python test_local.py
```

### 4. Run on Kaggle (TensorFlow)

1. Push this repo to GitHub
2. On Kaggle, create a new **Dataset** and connect it to your GitHub repo
3. Create a new **Notebook**, add the dataset you just created
4. Upload or copy `presentation.ipynb` into the notebook
5. The data will be at `/kaggle/input/<dataset-name>/dataset/`
6. Run all cells

---

## Architecture

```
Input (3000 TF-IDF features)
  |
  +-- Dense(512, ReLU) --> BatchNorm --> Dropout(0.4)
  +-- Dense(256, ReLU) --> BatchNorm --> Dropout(0.3)
  +-- Dense(128, ReLU) --> BatchNorm --> Dropout(0.3)
  |
  +-- Dense(1, Sigmoid) --> Output [0.0 - 1.0]
```

| Technique         | Purpose                                    |
| ----------------- | ------------------------------------------ |
| **ReLU**          | Fast convergence, avoids vanishing gradients |
| **BatchNorm**     | Stabilizes and accelerates training        |
| **Dropout**       | Regularization -- prevents overfitting     |
| **He-Uniform**    | Optimal weight initialization for ReLU     |
| **Sigmoid**       | Probability output for binary classification |

---

## Datasets

| Dataset       | Source    | Size             | Description                              |
| ------------- | --------- | ---------------- | ---------------------------------------- |
| **CodeXGLUE** | Microsoft | ~27K functions   | Devign -- C/C++ vulnerability detection  |
| **VDISC**     | DARPA/OSF | ~1.27M functions | 5 CWE labels (119, 120, 469, 476, other) |

---

## Supported Vulnerability Types

- **CWE-119** -- Buffer overflow (write)
- **CWE-120** -- Buffer overflow (copy)
- **CWE-469** -- Pointer misuse
- **CWE-476** -- NULL pointer dereference
- **Command Injection** -- `os.system()`, `subprocess.call()`
- **SQL Injection** -- String-concatenated queries
- **Code Injection** -- `eval()`, `exec()`

---

## License

This project is for academic and educational purposes.

---

*Built as a SAST module for integration with SIEM platforms.*
