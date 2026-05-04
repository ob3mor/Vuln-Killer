"""
=============================================================================
 Core Engine — AI-Powered Vulnerability Detection (SAST Module)
=============================================================================
 Module    : core_engine.py
 Purpose   : Backend logic for the ANN-based vulnerability scanner.
             Provides code cleaning, TF-IDF vectorization, model building,
             training utilities, and inference for binary classification
             of source code (Vulnerable vs. Safe).
 Framework : TensorFlow / Keras
 Usage     : Imported by presentation.ipynb (Kaggle) or any Python driver.
=============================================================================
"""

import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# TensorFlow/Keras imports are deferred to function bodies.
# This allows clean_code(), train_vectorizer(), and generate_synthetic_dataset()
# to work on systems where TensorFlow is not installed (e.g. Python 3.14).
# On Kaggle (Python 3.10), all functions including build_ann_model() work normally.


# ─────────────────────────────────────────────────────────────────────────────
# 1. CODE CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_code(code_str: str) -> str:
    """
    Sanitize raw source code for NLP processing.

    Steps:
        1. Remove multi-line C-style comments   (/* ... */)
        2. Remove single-line C/C++ comments     (// ...)
        3. Remove Python-style comments          (# ...)
        4. Remove string literals                ("..." and '...')
        5. Strip special characters              (keep [a-zA-Z0-9 ])
        6. Collapse whitespace and lowercase

    Args:
        code_str: Raw source code string (C, C++, or Python).

    Returns:
        Cleaned, lowercase, whitespace-normalized string.
    """
    if not isinstance(code_str, str):
        return ""

    # Multi-line comments  /* ... */
    code_str = re.sub(r'/\*.*?\*/', ' ', code_str, flags=re.DOTALL)
    # Single-line comments  // ...
    code_str = re.sub(r'//.*?$', ' ', code_str, flags=re.MULTILINE)
    # Python comments  # ...
    code_str = re.sub(r'#.*?$', ' ', code_str, flags=re.MULTILINE)
    # String literals
    code_str = re.sub(r'"[^"]*"', ' ', code_str)
    code_str = re.sub(r"'[^']*'", ' ', code_str)
    # Special characters → keep only alphanumeric + spaces
    code_str = re.sub(r'[^a-zA-Z0-9\s]', ' ', code_str)
    # Collapse whitespace, lowercase
    code_str = re.sub(r'\s+', ' ', code_str).strip().lower()

    return code_str


# ─────────────────────────────────────────────────────────────────────────────
# 2. TF-IDF VECTORIZER
# ─────────────────────────────────────────────────────────────────────────────

def train_vectorizer(texts: list, max_features: int = 3000) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer on a list of cleaned code strings.

    Configuration:
        - Unigrams + Bigrams (ngram_range=(1,2)) to capture two-word
          patterns like 'strcpy buf' or 'os system'.
        - Sublinear TF (log scaling) for better term weighting.
        - min_df=2 to drop extremely rare tokens.
        - max_df=0.95 to drop tokens present in 95%+ of samples.

    Args:
        texts:        List of cleaned code strings.
        max_features: Maximum vocabulary size.

    Returns:
        Fitted TfidfVectorizer instance.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
    vectorizer.fit(texts)
    return vectorizer


# ─────────────────────────────────────────────────────────────────────────────
# 3. ANN MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_ann_model(input_dim: int):
    """
    Construct and compile a deep ANN for binary vulnerability classification.

    Architecture (Scaled up for large datasets):
        Input(input_dim)
          → Dense(512, ReLU, He-uniform) → BatchNorm → Dropout(0.4)
          → Dense(256, ReLU, He-uniform) → BatchNorm → Dropout(0.3)
          → Dense(128,  ReLU, He-uniform) → BatchNorm → Dropout(0.3)
          → Dense(1,   Sigmoid)

    Design rationale:
        - Increased width to handle 100k+ real-world code snippets.
        - BatchNormalization accelerates convergence and stabilizes training.
        - Dropout at 30-40% prevents overfitting on medium-to-large datasets.
        - He-uniform initialization pairs well with ReLU activations.
        - Sigmoid output gives a probability ∈ [0, 1] for binary classification.

    Args:
        input_dim: Number of input features (must match vectorizer output).

    Returns:
        Compiled Keras Sequential model (Adam optimizer, binary crossentropy).
    """
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        # Hidden Layer 1
        Dense(512, activation='relu', input_dim=input_dim,
              kernel_initializer='he_uniform', name='hidden_1'),
        BatchNormalization(name='bn_1'),
        Dropout(0.4, name='dropout_1'),

        # Hidden Layer 2
        Dense(256, activation='relu',
              kernel_initializer='he_uniform', name='hidden_2'),
        BatchNormalization(name='bn_2'),
        Dropout(0.3, name='dropout_2'),

        # Hidden Layer 3
        Dense(128, activation='relu',
              kernel_initializer='he_uniform', name='hidden_3'),
        BatchNormalization(name='bn_3'),
        Dropout(0.3, name='dropout_3'),

        # Output Layer
        Dense(1, activation='sigmoid', name='output'),
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAINING CALLBACKS
# ─────────────────────────────────────────────────────────────────────────────

def get_callbacks(patience: int = 10):
    """
    Return a list of Keras callbacks for smart training management.

    Includes:
        - EarlyStopping: Stop if val_loss doesn't improve for `patience` epochs,
          then restore the best weights automatically.
        - ReduceLROnPlateau: Halve the learning rate if val_loss stalls for
          patience/2 epochs (minimum 1e-6).

    Args:
        patience: Number of epochs to wait before early stopping.

    Returns:
        List of configured Keras callback instances.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    return [
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 5. INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def predict_vulnerability(model, vectorizer, code_str: str) -> dict:
    """
    Analyze a single code snippet and classify it as vulnerable or safe.

    Pipeline:
        raw code → clean_code() → TF-IDF vector → ANN → probability

    Args:
        model:      Trained Keras model.
        vectorizer: Fitted TfidfVectorizer.
        code_str:   Raw source code string to analyze.

    Returns:
        dict with keys:
            - 'label':      'VULNERABLE' or 'SAFE'
            - 'confidence':  float in [0, 1] (probability of vulnerability)
            - 'cleaned':     the cleaned version of the input code
    """
    cleaned = clean_code(code_str)
    vector = vectorizer.transform([cleaned]).toarray()
    probability = float(model.predict(vector, verbose=0).flatten()[0])

    return {
        'label': 'VULNERABLE' if probability > 0.5 else 'SAFE',
        'confidence': probability,
        'cleaned': cleaned,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. REAL DATASET LOADER (CodeXGLUE & VDISC)
# ─────────────────────────────────────────────────────────────────────────────

def load_real_datasets(data_dir: str = 'dataset', sample_size: int = 50000):
    """
    Load, parse, and merge the CodeXGLUE and OSF VDISC datasets.
    
    Args:
        data_dir: Path to the directory containing function.json and .hdf5 files.
        sample_size: Maximum number of samples to randomly select (to avoid OOM).
                     Will attempt to balance 50/50 vulnerable/safe.

    Returns:
        pandas DataFrame with columns 'code_snippet' and 'label'.
    """
    import os
    import json
    import pandas as pd
    import numpy as np

    print(f"  [INFO] Loading real datasets from {data_dir}...")
    vuln_records = []
    safe_records = []

    # 1. Parse CodeXGLUE (Devign) dataset
    cg_path = os.path.join(data_dir, 'function.json')
    if os.path.exists(cg_path):
        print("  [INFO] Parsing CodeXGLUE (function.json)...")
        with open(cg_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data:
                code = item.get('func', '')
                label = item.get('target', 0)
                if label == 1:
                    vuln_records.append(code)
                else:
                    safe_records.append(code)

    # 2. Parse OSF VDISC dataset
    vdisc_path = os.path.join(data_dir, 'VDISC_train.hdf5')
    if os.path.exists(vdisc_path):
        print("  [INFO] Parsing OSF VDISC (VDISC_train.hdf5)...")
        try:
            import h5py
            with h5py.File(vdisc_path, 'r') as f:
                # To save time and memory, read a subset of the 1M rows
                chunk_size = min(200000, f['functionSource'].shape[0])
                sources = f['functionSource'][:chunk_size]
                
                # Check for any vulnerability across the 5 CWE flags
                is_vuln = (
                    f['CWE-119'][:chunk_size] |
                    f['CWE-120'][:chunk_size] |
                    f['CWE-469'][:chunk_size] |
                    f['CWE-476'][:chunk_size] |
                    f['CWE-other'][:chunk_size]
                )
                
                for idx in range(chunk_size):
                    code = sources[idx].decode('utf-8', errors='ignore')
                    if is_vuln[idx]:
                        vuln_records.append(code)
                    else:
                        safe_records.append(code)
        except ImportError:
            print("  [WARN] h5py not installed, skipping VDISC.")

    print(f"  [INFO] Found {len(vuln_records)} vulnerable, {len(safe_records)} safe raw snippets.")

    # 3. Balance and Sample
    np.random.seed(42)
    target_each = sample_size // 2
    
    if len(vuln_records) > target_each:
        vuln_records = np.random.choice(vuln_records, target_each, replace=False).tolist()
    if len(safe_records) > target_each:
        safe_records = np.random.choice(safe_records, target_each, replace=False).tolist()

    df_vuln = pd.DataFrame({'code_snippet': vuln_records, 'label': 1})
    df_safe = pd.DataFrame({'code_snippet': safe_records, 'label': 0})
    
    df = pd.concat([df_vuln, df_safe], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 7. SYNTHETIC DATA GENERATOR (Fallback)
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_dataset(n_repeats: int = 15, seed: int = 42):
    """
    Generate a balanced synthetic dataset of vulnerable and safe code snippets.
    Useful when the real 'vuln_data.csv' is not available.

    Args:
        n_repeats: How many times to repeat the base patterns.
        seed:      Random seed for reproducibility.

    Returns:
        pandas DataFrame with columns 'code_snippet' and 'label'.
    """
    import pandas as pd

    vuln_snippets = [
        'void func(char *input) { char buf[64]; strcpy(buf, input); }',
        'char *p = (char *)malloc(100); free(p); printf("%s", p);',
        'int arr[10]; for(int i=0; i<=10; i++) arr[i] = i;',
        'import os\nuser = input("cmd: ")\nos.system(user)',
        'import subprocess\nsubprocess.call(input(), shell=True)',
        'query = "SELECT * FROM users WHERE id=" + user_id',
        'eval(input("Enter expression: "))',
        'exec(user_input)',
        'import pickle\npickle.loads(untrusted_data)',
        'password = "admin123"',
        'void login(char *pw) { char buf[16]; gets(buf); }',
        'sprintf(buffer, user_format_string);',
        'int *p = NULL; *p = 42;',
        'char *s = malloc(10); s[15] = 0;',
        'system("rm -rf " + filename);',
        'yaml.load(user_data)',
        'void f() { char b[8]; scanf("%s", b); }',
        'import xml.etree.ElementTree\nxml.etree.ElementTree.parse(untrusted)',
        'os.popen("cat " + user_file)',
        'cursor.execute("DELETE FROM t WHERE id=%s" % uid)',
    ]

    safe_snippets = [
        'def add(a, b): return a + b',
        'int max(int a, int b) { return a > b ? a : b; }',
        'def factorial(n):\n    if n <= 1: return 1\n    return n * factorial(n-1)',
        'class Node:\n    def __init__(self, val):\n        self.val = val\n        self.next = None',
        'import hashlib\nhashlib.sha256(password.encode()).hexdigest()',
        'with open("file.txt", "r") as f:\n    data = f.read()',
        'void swap(int *a, int *b) { int t = *a; *a = *b; *b = t; }',
        'std::vector<int> v = {1, 2, 3};\nstd::sort(v.begin(), v.end());',
        'def binary_search(arr, target):\n    lo, hi = 0, len(arr)-1',
        'result = [x**2 for x in range(10)]',
        'try:\n    val = int(input())\nexcept ValueError:\n    print("Invalid")',
        'import logging\nlogger = logging.getLogger(__name__)',
        'def is_prime(n):\n    if n < 2: return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0: return False\n    return True',
        'cursor.execute("SELECT * FROM t WHERE id=%s", (uid,))',
        'import secrets\ntoken = secrets.token_hex(32)',
        'class Config:\n    DEBUG = False\n    TESTING = False',
        'int fib(int n) { if(n<=1) return n; return fib(n-1)+fib(n-2); }',
        'from pathlib import Path\npath = Path("data") / "file.csv"',
        'def validate_email(email):\n    import re\n    return bool(re.match(r"[^@]+@[^@]+", email))',
        'struct Point { int x; int y; };',
    ]

    np.random.seed(seed)
    rows = []
    for _ in range(n_repeats):
        for s in vuln_snippets:
            rows.append({'code_snippet': s, 'label': 1})
        for s in safe_snippets:
            rows.append({'code_snippet': s, 'label': 0})

    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 8. MODULE SELF-TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("core_engine.py loaded successfully.")
    print(f"  Functions  : clean_code, train_vectorizer, build_ann_model,")
    print(f"               get_callbacks, predict_vulnerability,")
    print(f"               load_real_datasets, generate_synthetic_dataset")
    print("\n  Quick test — clean_code():")
    sample = 'void f(char *in) { /* copy */ strcpy(buf, in); // danger }'
    print(f"    Input  : {sample}")
    print(f"    Output : {clean_code(sample)}")
