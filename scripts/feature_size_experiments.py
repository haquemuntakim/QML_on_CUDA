"""
Run experiments varying number of features (k) from 2 to 11.
Per k: perform Stratified 10-fold CV with SMOTE on train folds, SelectKBest(k) on train, StandardScaler, SVC(class_weight='balanced', probability=True),
collect per-fold metrics and pearson r between predicted probability and true label. Save aggregated metrics and plots to results_cpu/.

Run: python scripts/feature_size_experiments.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE, RandomOverSampler
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import os

repo_root = Path(__file__).resolve().parents[1]
data_path = repo_root / 'Quantum_Informatics_Summer_2025' / 'covid_sp_dataset.xlsx'
out_dir = repo_root / 'Quantum_Informatics_Summer_2025' / 'results_cpu'
out_dir.mkdir(parents=True, exist_ok=True)

if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found at {data_path}")

df = pd.read_excel(data_path)
# target
if 'SARS-Cov-2 exam result' in df.columns:
    target_col = 'SARS-Cov-2 exam result'
else:
    cand = [c for c in df.columns if c.lower() in ('target','label','class','result','covid')]
    target_col = cand[0] if cand else df.columns[-1]

# build numeric feature matrix
num_df = df.select_dtypes(include=[np.number]).copy()
# Remove columns that are entirely NA
num_df = num_df.dropna(axis=1, how='all')

# If target is not numeric map it
y_series = df[target_col]
if y_series.dtype == object or y_series.dtype.name.startswith('category'):
    y = y_series.map(lambda v: 1 if str(v).lower().strip() in ('positive','detected','pos','1','true','yes') else 0)
else:
    y = y_series

# align shapes: drop rows where target is NaN
mask = y.notna()
X = num_df.loc[mask].copy()
y = y.loc[mask].astype(int)

# Subsample stratified to 2000 training samples if dataset larger
n_train = 2000
if X.shape[0] > n_train:
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_train, random_state=42)
    train_idx, _ = next(sss.split(X, y))
    X = X.iloc[train_idx].reset_index(drop=True)
    y = y.iloc[train_idx].reset_index(drop=True)
    print(f"Subsampled to {len(y)} stratified samples for experiments")

# If feature names are not the original clinical names (some pipelines used 'available_features'), we will use X.columns
feature_names = list(X.columns)
print(f"Using {len(feature_names)} numeric features for experiments")

results = []
metrics_per_k = {}
pearson_per_k = {}
confusion_per_k = {}

ks = list(range(2,12))
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

for k in ks:
    print(f"\nRunning experiments for k={k} features")
    fold_records = []
    pearson_fold = []
    conf_sum = np.zeros((2,2), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train_full = X.iloc[train_idx].copy()
        X_test_full = X.iloc[test_idx].copy()

        # Drop columns that are entirely NA in the training fold to avoid imputer shape mismatches
        cols_keep = X_train_full.columns[X_train_full.notna().any()]
        X_train_full = X_train_full[cols_keep].copy()
        X_test_full = X_test_full.reindex(columns=cols_keep).copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        # Impute
        imp = SimpleImputer(strategy='median')
        X_train_imp = pd.DataFrame(imp.fit_transform(X_train_full), columns=X_train_full.columns)
        X_test_imp = pd.DataFrame(imp.transform(X_test_full), columns=X_test_full.columns)

        # Feature selection on training
        k_sel = min(k, X_train_imp.shape[1])
        skb = SelectKBest(score_func=f_classif, k=k_sel)
        try:
            X_train_sel = pd.DataFrame(skb.fit_transform(X_train_imp, y_train), columns=X_train_imp.columns[skb.get_support()])
            X_test_sel = pd.DataFrame(skb.transform(X_test_imp), columns=X_train_imp.columns[skb.get_support()])
        except Exception as e:
            print(f"Feature selection failed on fold {fold} for k={k}: {e}")
            continue

        # Scale
        scaler = StandardScaler()
        X_train_s = pd.DataFrame(scaler.fit_transform(X_train_sel), columns=X_train_sel.columns)
        X_test_s = pd.DataFrame(scaler.transform(X_test_sel), columns=X_test_sel.columns)

        # Oversample training (SMOTE then RandomOverSampler fallback)
        try:
            X_tr_res, y_tr_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
        except Exception as e:
            try:
                X_tr_res, y_tr_res = RandomOverSampler(random_state=42).fit_resample(X_train_s, y_train)
            except Exception:
                X_tr_res, y_tr_res = X_train_s, y_train

        # Train SVC
        clf = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, class_weight='balanced', random_state=42)
        clf.fit(X_tr_res, y_tr_res)

        # Predict
        y_pred = clf.predict(X_test_s)
        y_proba = clf.predict_proba(X_test_s)[:,1] if hasattr(clf, 'predict_proba') else np.zeros(len(y_test))

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[0,1])
        conf_sum += cm

        # Pearson
        try:
            r, pval = pearsonr(y_proba, y_test.astype(float))
        except Exception:
            r, pval = np.nan, np.nan

        pearson_fold.append(r)

        fold_records.append({'k':k, 'fold':fold, 'accuracy':acc, 'precision':prec, 'recall':rec, 'f1':f1, 'pearson_r':r, 'pearson_p':pval, 'tp':int(cm[1,1]), 'tn':int(cm[0,0]), 'fp':int(cm[0,1]), 'fn':int(cm[1,0])})

    # aggregate
    df_folds = pd.DataFrame(fold_records)
    if df_folds.empty:
        print(f"No valid folds for k={k}, skipping")
        continue
    agg = df_folds[['accuracy','precision','recall','f1','pearson_r']].agg(['mean','std']).T
    agg.columns = ['mean','std']
    metrics_per_k[k] = agg
    pearson_per_k[k] = {'mean': np.nanmean(pearson_fold), 'std': np.nanstd(pearson_fold)}
    confusion_per_k[k] = conf_sum

    # Save per-k per-fold csv
    df_folds.to_csv(out_dir / f'svc_k_{k}_folds.csv', index=False)
    print(f"Saved per-fold results to: {out_dir / f'svc_k_{k}_folds.csv'}")

# Consolidate aggregated metrics into a single DataFrame
rows = []
for k in sorted(metrics_per_k.keys()):
    agg = metrics_per_k[k]
    rows.append({'k':k, 'accuracy_mean': agg.loc['accuracy','mean'], 'accuracy_std': agg.loc['accuracy','std'],
                 'precision_mean': agg.loc['precision','mean'], 'precision_std': agg.loc['precision','std'],
                 'recall_mean': agg.loc['recall','mean'], 'recall_std': agg.loc['recall','std'],
                 'f1_mean': agg.loc['f1','mean'], 'f1_std': agg.loc['f1','std'],
                 'pearson_mean': pearson_per_k[k]['mean'], 'pearson_std': pearson_per_k[k]['std']})

results_df = pd.DataFrame(rows).sort_values('k')
results_csv = out_dir / 'svc_feature_size_results.csv'
results_df.to_csv(results_csv, index=False)
print(f"Aggregated results saved to: {results_csv}")

# Plot metrics vs k
plt.figure()
plt.errorbar(results_df['k'], results_df['accuracy_mean'], yerr=results_df['accuracy_std'], marker='o', label='Accuracy')
plt.errorbar(results_df['k'], results_df['f1_mean'], yerr=results_df['f1_std'], marker='o', label='F1')
plt.xlabel('Number of features (k)')
plt.ylabel('Score')
plt.title('SVC performance vs feature count')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / 'svc_feature_size_perf.png')
plt.close()

# Pearson plot
plt.figure()
plt.errorbar(results_df['k'], results_df['pearson_mean'], yerr=results_df['pearson_std'], marker='o')
plt.xlabel('Number of features (k)')
plt.ylabel("Pearson's r (pred_prob vs true)")
plt.title("Pearson r vs feature count")
plt.grid(True)
plt.tight_layout()
plt.savefig(out_dir / 'svc_feature_size_pearson.png')
plt.close()

print('Experiment complete. Plots saved in results_cpu/')
