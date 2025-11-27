"""
Extract top-k features (SelectKBest with f_classif) for k=2..11 on the full numeric dataset (median imputation).
Saves:
 - results_cpu/selected_features_per_k.csv (columns: k, selected_features (semicolon-separated))
 - results_cpu/feature_selection_freq_heatmap.png (heatmap of selection frequency across ks)

This script is intentionally lightweight and does NOT train models or run CV.
Usage: python scripts/extract_selected_features.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

repo_root = Path(__file__).resolve().parents[1]
data_dir = repo_root / 'Quantum_Informatics_Summer_2025'
out_dir = data_dir / 'results_cpu'
out_dir.mkdir(parents=True, exist_ok=True)

# Try common dataset filenames
candidates = [data_dir / 'covid_sp_dataset.xlsx',
              data_dir / 'covid_sp_dataset.csv',
              data_dir / 'covid_classification_results.csv',
              data_dir / 'covid_dataset.xlsx',
              data_dir / 'covid.csv']

data_path = next((p for p in candidates if p.exists()), None)
if data_path is None:
    # fallback: search for any file with 'covid' in name
    for p in data_dir.iterdir():
        if 'covid' in p.name.lower() and p.is_file():
            data_path = p
            break

if data_path is None:
    raise FileNotFoundError(f"Could not find a covid dataset under {data_dir}. Checked candidates.")

print(f"Loading dataset: {data_path}")
if data_path.suffix.lower() in ('.xlsx', '.xls'):
    df = pd.read_excel(data_path)
else:
    df = pd.read_csv(data_path)

# Identify target column
if 'SARS-Cov-2 exam result' in df.columns:
    target_col = 'SARS-Cov-2 exam result'
else:
    cand = [c for c in df.columns if c.lower() in ('target','label','class','result','covid','sars-cov-2 exam result')]
    target_col = cand[0] if cand else df.columns[-1]

y_series = df[target_col]
if y_series.dtype == object or y_series.dtype.name.startswith('category'):
    y = y_series.map(lambda v: 1 if str(v).lower().strip() in ('positive','detected','pos','1','true','yes') else 0)
else:
    y = y_series

# numeric features
X = df.select_dtypes(include=[np.number]).copy()
# drop all-NA columns
X = X.dropna(axis=1, how='all')

# align with non-NA targets
mask = y.notna()
X = X.loc[mask].reset_index(drop=True)
y = y.loc[mask].reset_index(drop=True).astype(int)

if X.empty:
    raise ValueError('No numeric features found after preprocessing.')

# Impute median on full data
imp = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

feature_names = list(X_imp.columns)
ks = list(range(2,12))
rows = []
selection_matrix = pd.DataFrame(0, index=[str(k) for k in ks], columns=feature_names)

from sklearn.exceptions import ConvergenceWarning

for k in ks:
    k_sel = min(k, X_imp.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k_sel)
    try:
        skb.fit(X_imp, y)
        sel_mask = skb.get_support()
        sel_features = [f for f, s in zip(feature_names, sel_mask) if s]
    except Exception as e:
        print(f"SelectKBest failed for k={k}: {e}")
        sel_features = []

    rows.append({'k': k, 'selected_features': ';'.join(sel_features)})
    for f in sel_features:
        selection_matrix.at[str(k), f] = 1

res_df = pd.DataFrame(rows)
csv_path = out_dir / 'selected_features_per_k.csv'
res_df.to_csv(csv_path, index=False)
print(f"Saved selected features per k to: {csv_path}")

# Create a heatmap of selection frequency across ks
plt.figure(figsize=(max(8, len(feature_names)*0.25), max(4, len(ks)*0.4)))
sns.heatmap(selection_matrix.astype(int), cmap='Blues', cbar_kws={'label': 'Selected (1)'} , linewidths=0.5)
plt.xlabel('Feature')
plt.ylabel('k')
plt.title('Feature selection (SelectKBest f_classif) across k=2..11')
plt.tight_layout()
heatmap_path = out_dir / 'feature_selection_freq_heatmap.png'
plt.savefig(heatmap_path, dpi=200)
plt.close()
print(f"Saved feature selection heatmap to: {heatmap_path}")
