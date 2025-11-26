"""
Quick smoke test that mirrors the notebook's smoke-test cell.
Performs a small 2-fold CV on a random subset (<=300 samples) using SVC + SMOTE,
computes accuracy, F1, and Pearson r between predicted probability and true labels.

Run: python scripts/smoke_test.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import pearsonr

repo_root = Path(__file__).resolve().parents[1]
data_path = repo_root / 'Quantum_Informatics_Summer_2025' / 'covid_sp_dataset.xlsx'
if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found at {data_path}")

df = pd.read_excel(data_path)
# Notebook's feature list
features = [
    'Hematocrit', 'Hemoglobin', 'Platelets', 'Mean platelet volume',
    'Red blood Cells', 'Lymphocytes', 'Mean corpuscular hemoglobin concentration (MCHC)',
    'Leukocytes', 'Basophils', 'Mean corpuscular hemoglobin (MCH)',
    'Eosinophils', 'Mean corpuscular volume (MCV)', 'Monocytes', 'Neutrophils'
]
# Filter features present in dataset
available = [f for f in features if f in df.columns]
if len(available) == 0:
    # fallback: use first 10 numeric columns excluding Patient ID
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    available = [c for c in num_cols if 'Patient ID' not in c][:10]
print(f"Using features: {available}")

# target column
if 'SARS-Cov-2 exam result' in df.columns:
    target_col = 'SARS-Cov-2 exam result'
else:
    # try to find typical names
    cand = [c for c in df.columns if c.lower() in ('target','label','class','result','covid')]
    target_col = cand[0] if cand else df.columns[-1]
print(f"Using target column: {target_col}")

# Prepare data
df_sub = df[available + [target_col]].dropna(subset=[target_col])
# Map target
y = df_sub[target_col].map(lambda v: 1 if str(v).lower().strip() in ('positive','detected','pos','1','true','yes') else 0)
X = df_sub[available]

import argparse

# sample (default 300; can be overridden with --n)
parser = argparse.ArgumentParser(description='Smoke test parameters')
parser.add_argument('--n', type=int, default=300, help='Number of samples to use (max)')
args = parser.parse_args()
n = min(args.n, len(y))
idx = np.random.RandomState(0).choice(len(y), size=n, replace=False)
X_s = X.iloc[idx].reset_index(drop=True)
y_s = y.iloc[idx].reset_index(drop=True)

# 2-fold CV
skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
fold = 0
for train_idx, test_idx in skf.split(X_s, y_s):
    fold += 1
    print(f"Smoke fold {fold}: train {len(train_idx)}, test {len(test_idx)}")
    X_train, X_test = X_s.iloc[train_idx].copy(), X_s.iloc[test_idx].copy()
    y_train, y_test = y_s.iloc[train_idx].copy(), y_s.iloc[test_idx].copy()

    imp = SimpleImputer(strategy='median')
    X_tr = pd.DataFrame(imp.fit_transform(X_train), columns=X_train.columns)
    X_te = pd.DataFrame(imp.transform(X_test), columns=X_test.columns)

    sc = StandardScaler()
    X_trs = pd.DataFrame(sc.fit_transform(X_tr), columns=X_tr.columns)
    X_tes = pd.DataFrame(sc.transform(X_te), columns=X_te.columns)

    try:
        X_tr_res, y_tr_res = SMOTE(random_state=0).fit_resample(X_trs, y_train)
    except Exception as e:
        print('SMOTE failed:', e)
        try:
            print('Trying RandomOverSampler fallback')
            X_tr_res, y_tr_res = RandomOverSampler(random_state=0).fit_resample(X_trs, y_train)
        except Exception as e2:
            print('RandomOverSampler failed too:', e2)
            print('Using original training set without oversampling')
            X_tr_res, y_tr_res = X_trs, y_train

    clf = SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced', random_state=0)
    clf.fit(X_tr_res, y_tr_res)
    y_pred = clf.predict(X_tes)
    y_proba = clf.predict_proba(X_tes)[:,1] if hasattr(clf, 'predict_proba') else np.zeros(len(y_test))

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")
    try:
        r, p = pearsonr(y_proba, y_test.astype(float))
        print(f"Pearson r (pred_prob vs true): {r:.4f} (p={p:.3g})")
    except Exception as e:
        print('Pearson error:', e)

print('Smoke test complete')
