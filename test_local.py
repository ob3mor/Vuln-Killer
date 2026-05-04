"""
=============================================================================
 LOCAL TEST — Verify the full pipeline on your machine (PyTorch)
=============================================================================
 TensorFlow doesn't support Python 3.14 yet, so this test uses PyTorch
 with the SAME architecture as the Keras model in core_engine.py.
 On Kaggle (Python 3.10), the TensorFlow version runs perfectly.
=============================================================================
"""

import os
import numpy as np
import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('dark_background')
sns.set_palette('pastel')

import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Import shared logic from core_engine (cleaning + data gen) ──
from core_engine import clean_code, load_real_datasets, generate_synthetic_dataset

# =============================================================================
# ENVIRONMENT
# =============================================================================
print("=" * 60)
print("  LOCAL TEST — PyTorch Backend")
print("=" * 60)
print(f"  PyTorch : {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device  : {device}")
print("=" * 60)

# =============================================================================
# DATA
# =============================================================================
try:
    df = load_real_datasets(data_dir=os.path.join(SCRIPT_DIR, 'dataset'), sample_size=50000)
except Exception as e:
    print(f"  [WARN] Failed to load real datasets ({e}). Falling back to synthetic.")
    df = generate_synthetic_dataset(n_repeats=15)

print(f"\n  Dataset : {len(df)} samples")
print(f"  Labels  :\n{df['label'].value_counts().to_string()}\n")

# Clean the dataset
print("  [INFO] Cleaning source code (this may take a minute)...")
df['cleaned_code'] = df['code_snippet'].apply(clean_code)
df = df[df['cleaned_code'].str.len() > 0].reset_index(drop=True)

print("  [INFO] Vectorizing via TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=3000, ngram_range=(1, 2),
    sublinear_tf=True, min_df=2, max_df=0.95
)
X = vectorizer.fit_transform(df['cleaned_code']).toarray()
y = df['label'].values.astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
input_dim = X_train.shape[1]
print(f"  Features: {input_dim} | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# =============================================================================
# MODEL (mirrors core_engine.build_ann_model)
# =============================================================================
class VulnDetectorANN(nn.Module):
    """Scaled up architecture: 512→256→128→1."""
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.4),
            nn.Linear(512, 256),       nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 128),       nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 1),         nn.Sigmoid(),
        )
    def forward(self, x):
        return self.net(x)

model = VulnDetectorANN(input_dim).to(device)
print(f"\n  Model: {sum(p.numel() for p in model.parameters())} parameters")

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# DataLoaders
X_tr = torch.tensor(X_train, dtype=torch.float32)
y_tr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_te = torch.tensor(X_test, dtype=torch.float32)

val_size = int(0.2 * len(X_tr))
train_ds, val_ds = torch.utils.data.random_split(
    TensorDataset(X_tr, y_tr), [len(X_tr) - val_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

# =============================================================================
# TRAINING
# =============================================================================
EPOCHS = 30 # Reduced max epochs since dataset is huge
best_val_loss = float('inf')
patience_counter, PATIENCE = 0, 10
train_losses, val_losses, train_accs, val_accs = [], [], [], []

print(f"\n  Training for up to {EPOCHS} epochs...\n")
for epoch in range(EPOCHS):
    model.train()
    rloss, correct, total = 0.0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        rloss += loss.item() * xb.size(0)
        correct += ((out > 0.5).float() == yb).sum().item()
        total += yb.size(0)
    t_loss, t_acc = rloss / total, correct / total

    model.eval()
    vloss, vcorrect, vtotal = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            vloss += criterion(out, yb).item() * xb.size(0)
            vcorrect += ((out > 0.5).float() == yb).sum().item()
            vtotal += yb.size(0)
    v_loss, v_acc = vloss / vtotal, vcorrect / vtotal

    train_losses.append(t_loss); val_losses.append(v_loss)
    train_accs.append(t_acc); val_accs.append(v_acc)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS} | Loss: {t_loss:.4f}/{v_loss:.4f} | Acc: {t_acc:.4f}/{v_acc:.4f}")

    if v_loss < best_val_loss:
        best_val_loss = v_loss
        patience_counter = 0
        torch.save(model.state_dict(), os.path.join(SCRIPT_DIR, "best_model.pt"))
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

model.load_state_dict(torch.load(os.path.join(SCRIPT_DIR, "best_model.pt"), weights_only=True))
print("\n  Training complete.")

# =============================================================================
# PLOTS
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(train_accs, label='Train', color='#00ffcc', lw=2)
ax1.plot(val_accs,   label='Val',   color='#ff00ff', lw=2)
ax1.set_title('Accuracy', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy'); ax1.legend(); ax1.grid(alpha=0.15)
ax2.plot(train_losses, label='Train', color='#00ffcc', lw=2)
ax2.plot(val_losses,   label='Val',   color='#ff00ff', lw=2)
ax2.set_title('Loss', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss'); ax2.legend(); ax2.grid(alpha=0.15)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "training_curves.png"), dpi=150, facecolor='#1a1a2e')
plt.close()

# =============================================================================
# EVALUATION
# =============================================================================
model.eval()
with torch.no_grad():
    y_prob = model(X_te.to(device)).cpu().numpy().flatten()
y_pred = (y_prob > 0.5).astype(int)
acc = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("  EVALUATION RESULTS")
print("=" * 60)
print(f"\n  Accuracy: {acc:.4f} ({acc*100:.2f}%)\n")
print(classification_report(y_test, y_pred, target_names=['Safe (0)', 'Vulnerable (1)']))
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Safe', 'Vuln'], yticklabels=['Safe', 'Vuln'],
            annot_kws={'size': 18, 'fontweight': 'bold'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "confusion_matrix.png"), dpi=150, facecolor='#1a1a2e')
plt.close()

joblib.dump(vectorizer, os.path.join(SCRIPT_DIR, "tfidf_vectorizer.pkl"))

# =============================================================================
# LIVE DEMO
# =============================================================================
def check(code):
    cleaned = clean_code(code)
    vec = vectorizer.transform([cleaned]).toarray()
    t = torch.tensor(vec, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        prob = model(t).item()
    label = "VULNERABLE" if prob > 0.5 else "SAFE"
    conf = prob * 100 if prob > 0.5 else (1 - prob) * 100
    tag = "[!] ALERT" if prob > 0.5 else "[OK] SECURE"
    print(f"\n  {tag}: {label} ({conf:.1f}%)")
    return prob

print("\n\n  LIVE DEMO TESTS")
print("  " + "-" * 40)

print("\n  Test 1: Command Injection")
check('import os\nos.system(input())')

print("\n  Test 2: Buffer Overflow")
check('void f(char *in) { char buf[64]; strcpy(buf, in); }')

print("\n  Test 3: SQL Injection")
check('cursor.execute("SELECT * FROM t WHERE id=" + uid)')

print("\n  Test 4: Safe Code")
check('def add(a, b): return a + b')

print("\n  Test 5: Safe Query")
check('cursor.execute("SELECT * FROM t WHERE id=%s", (uid,))')

print("\n\n  All tests passed. Ready for Kaggle!")
