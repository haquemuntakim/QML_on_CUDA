"""
Run stratified 10-fold cross-validation for classical SVC with SMOTE,
compute Pearson correlations (feature-feature and predicted probability vs true label),
and save results and plots to `Quantum_Informatics_Summer_2025/results_cpu/`.

Run from repo root: python scripts/run_10fold_cv.py
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# Paths
repo_root = Path(__file__).resolve().parents[1]
data_path = repo_root / "Quantum_Informatics_Summer_2025" / "covid_sp_dataset.xlsx"
results_dir = repo_root / "Quantum_Informatics_Summer_2025" / "results_cpu"
results_dir.mkdir(parents=True, exist_ok=True)

# Load dataset
if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found at {data_path}")

df = pd.read_excel(data_path)
target_candidates = [c for c in df.columns if c.lower() in ("target","label","class","covid","result")]
# Assumption: target column name is 'target' or 'label' or similar — try common names
target_candidates = [c for c in df.columns if c.lower() in ("target","label","class","covid","result")]
if target_candidates:
    target_col = target_candidates[0]
else:
    # fallback: assume last column is target
    target_col = df.columns[-1]

# Prefer explicit SARS-Cov-2 exam result column if present
if 'SARS-Cov-2 exam result' in df.columns:
    target_col = 'SARS-Cov-2 exam result'

print(f"Using target column: {target_col}")

# Keep numeric features separate from target; avoid coercing target into numeric early
X = df.select_dtypes(include=[np.number]).copy()

# Map target from original df to binary 0/1
y_series = df[target_col]
if y_series.dtype == object or y_series.dtype.name.startswith('category'):
    y = y_series.map(lambda v: 1 if str(v).lower().strip() in ('positive','detected','pos','1','true','yes') else 0)
else:
    y = y_series

# Drop rows where target is NaN
mask = y.notna()
X = X.loc[mask].copy()
y = y.loc[mask].astype(int)

print(f"X shape before dropping empty columns: {X.shape}")
empty_cols = [c for c in X.columns if X[c].isna().all()]
print(f"Number of entirely-empty columns: {len(empty_cols)}")
if len(empty_cols)>0:
    print("Empty columns (first 20):", empty_cols[:20])

# Drop columns that are entirely empty (all NaN) before imputation
X = X.dropna(axis=1, how='all')
print(f"X shape after dropping empty columns: {X.shape}")

# Impute missing values with median
imp = SimpleImputer(strategy='median')
X_imputed_arr = imp.fit_transform(X)
# If imputer skipped cols (shouldn't after dropna), ensure columns match
X_imputed = pd.DataFrame(X_imputed_arr, columns=X.columns)

# We'll select top-k features (k=11) using SelectKBest on training folds later.

# Prepare CV
n_splits = 10
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

fold_metrics = []
confusion_sum = np.zeros((2,2), dtype=int)
pearson_preds = []  # per-fold Pearson between predicted prob and true labels

fold_idx = 0
for train_idx, test_idx in skf.split(X_imputed, y):
    fold_idx += 1
    X_train, X_test = X_imputed.iloc[train_idx].copy(), X_imputed.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

    # SMOTE on training set
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    # Feature selection on training
    k = min(11, X_train_res.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k)
    X_train_sel = pd.DataFrame(skb.fit_transform(X_train_res, y_train_res), columns=X_train.columns[skb.get_support()])
    X_test_sel = pd.DataFrame(skb.transform(X_test), columns=X_train.columns[skb.get_support()])

    # Scale classical features (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_sel), columns=X_train_sel.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_sel), columns=X_test_sel.columns)

    # Train classical SVC with probability=True
    clf = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    clf.fit(X_train_scaled, y_train_res)

    # Predict
    y_pred = clf.predict(X_test_scaled)
    y_proba = clf.predict_proba(X_test_scaled)[:,1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0,1])

    confusion_sum += cm

    # Pearson correlation between predicted probability and true label
    try:
        r, pval = pearsonr(y_proba, y_test.astype(float))
    except Exception:
        r, pval = np.nan, np.nan

    pearson_preds.append(r)

    fold_metrics.append({
        'fold': fold_idx,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'pearson_pred_true': r,
        'pearson_pval': pval,
        'tp': int(cm[1,1]),
        'tn': int(cm[0,0]),
        'fp': int(cm[0,1]),
        'fn': int(cm[1,0])
    })

# Aggregate
results_df = pd.DataFrame(fold_metrics)
agg = results_df[['accuracy','precision','recall','f1','pearson_pred_true']].agg(['mean','std']).T
agg.columns = ['mean','std']

# Save CSVs
results_csv = repo_root / 'Quantum_Informatics_Summer_2025' / 'svc_10fold_results.csv'
results_df.to_csv(results_csv, index=False)

agg_csv = repo_root / 'Quantum_Informatics_Summer_2025' / 'svc_10fold_agg.csv'
agg.to_csv(agg_csv)

# Save confusion matrix plot
plt.figure(figsize=(5,4))
sns.heatmap(confusion_sum, annot=True, fmt='d', cmap='Blues', xticklabels=[0,1], yticklabels=[0,1])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('SVC Confusion Matrix (10-fold sum)')
plt.tight_layout()
plt.savefig(results_dir / 'cm_svc_10fold.png')
plt.close()

# Save Pearson per-fold plot
plt.figure(figsize=(6,4))
plt.plot(range(1, len(pearson_preds)+1), pearson_preds, marker='o')
plt.xlabel('Fold')
plt.ylabel("Pearson's r (pred_prob vs true)")
plt.title("Pearson correlation per fold")
plt.grid(True)
plt.tight_layout()
plt.savefig(results_dir / 'pearson_pred_true_10fold.png')
plt.close()

# Compute Pearson correlation matrix for selected features (global selection using entire dataset top-k)
k_global = min(11, X_imputed.shape[1])
skb_global = SelectKBest(score_func=f_classif, k=k_global)
X_sel_global = pd.DataFrame(skb_global.fit_transform(X_imputed, y), columns=X_imputed.columns[skb_global.get_support()])

corr = X_sel_global.corr(method='pearson')
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title("Feature Pearson Correlation (top-k)")
plt.tight_layout()
plt.savefig(results_dir / 'pearson_feature_corr.png')
plt.close()

# Save performance table latex
perf_tex = repo_root / 'Quantum_Informatics_Summer_2025' / 'results_cpu' / 'performance_table_10fold.tex'
with open(perf_tex, 'w', encoding='utf8') as f:
    f.write(agg.to_latex(float_format="%.3f"))

print(f"10-fold CV completed. Results saved:")
print(f" - per-fold CSV: {results_csv}")
print(f" - aggregated CSV: {agg_csv}")
print(f" - confusion matrix image: {results_dir / 'cm_svc_10fold.png'}")
print(f" - pearson per-fold image: {results_dir / 'pearson_pred_true_10fold.png'}")
print(f" - feature correlation image: {results_dir / 'pearson_feature_corr.png'}")
print(f" - LaTeX table: {perf_tex}")
