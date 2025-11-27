"""
Collect results from `results_cpu/` into a new timestamped folder and create additional infographics.
Does NOT retrain models. Uses only saved CSVs and PNGs.

Usage: python scripts/collect_and_visualize_results.py
"""
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

sns.set(style='whitegrid')

repo_root = Path(__file__).resolve().parents[1]
data_dir = repo_root / 'Quantum_Informatics_Summer_2025'
results_cpu = data_dir / 'results_cpu'
if not results_cpu.exists():
    raise FileNotFoundError(f"Expected results directory not found: {results_cpu}")

# create timestamped summary dir
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
summary_dir = data_dir / f'results_summary_{ts}'
summary_dir.mkdir(parents=True, exist_ok=True)

# copy all CSV and PNG/TIFF/PDF from results_cpu
exts = ('.csv', '.png', '.pdf', '.svg', '.tif', '.tiff')
copied = []
for p in results_cpu.iterdir():
    if p.suffix.lower() in exts:
        dest = summary_dir / p.name
        shutil.copy2(p, dest)
        copied.append(dest)

print(f"Copied {len(copied)} files to {summary_dir}")

# Helper: safe load CSV if exists
def load_csv(path):
    p = results_cpu / path
    if p.exists():
        return pd.read_csv(p)
    return None

# 1) Consolidated feature-size aggregated metrics
fs_df = load_csv('svc_feature_size_results.csv')
if fs_df is not None:
    plt.figure(figsize=(8,5))
    plt.errorbar(fs_df['k'], fs_df['accuracy_mean'], yerr=fs_df['accuracy_std'], marker='o', label='Accuracy')
    plt.errorbar(fs_df['k'], fs_df['f1_mean'], yerr=fs_df['f1_std'], marker='s', label='F1')
    plt.xlabel('k (number of features)')
    plt.ylabel('Score')
    plt.title('SVC: Accuracy and F1 vs feature count')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    outp = summary_dir / 'svc_feature_size_accuracy_f1_summary.png'
    plt.savefig(outp, dpi=200)
    plt.close()
    print(f"Saved: {outp}")

# 2) Load per-k per-fold CSVs and create boxplots of per-fold metrics across k
per_fold_list = []
for k in range(2,12):
    p = results_cpu / f'svc_k_{k}_folds.csv'
    if p.exists():
        dfk = pd.read_csv(p)
        dfk['k'] = k
        per_fold_list.append(dfk)

if per_fold_list:
    all_pf = pd.concat(per_fold_list, ignore_index=True)
    # boxplot accuracy per k
    plt.figure(figsize=(10,5))
    sns.boxplot(x='k', y='accuracy', data=all_pf)
    plt.title('Per-fold Accuracy distribution across k')
    plt.tight_layout()
    outp = summary_dir / 'per_fold_accuracy_boxplot.png'
    plt.savefig(outp, dpi=200)
    plt.close()
    print(f"Saved: {outp}")

    # boxplot f1 per k
    plt.figure(figsize=(10,5))
    sns.boxplot(x='k', y='f1', data=all_pf)
    plt.title('Per-fold F1 distribution across k')
    plt.tight_layout()
    outp = summary_dir / 'per_fold_f1_boxplot.png'
    plt.savefig(outp, dpi=200)
    plt.close()
    print(f"Saved: {outp}")

    # Compute confusion matrix aggregate per k
    cms = []
    for k, g in all_pf.groupby('k'):
        tn = g['tn'].sum() if 'tn' in g.columns else 0
        fp = g['fp'].sum() if 'fp' in g.columns else 0
        fn = g['fn'].sum() if 'fn' in g.columns else 0
        tp = g['tp'].sum() if 'tp' in g.columns else 0
        total = tn+fp+fn+tp
        if total == 0:
            continue
        cm_norm = np.array([[tn, fp],[fn, tp]]) / total
        cms.append({'k':k, 'tn':tn, 'fp':fp, 'fn':fn, 'tp':tp, 'cm_norm':cm_norm})

    if cms:
        # heatmap: rows=k, columns=[tn,fp,fn,tp]
        cm_df = pd.DataFrame([{'k':c['k'],'tn':c['tn'],'fp':c['fp'],'fn':c['fn'],'tp':c['tp']} for c in cms]).sort_values('k')
        cm_df2 = cm_df.set_index('k')
        plt.figure(figsize=(10, max(2, len(cm_df2)*0.4)))
        sns.heatmap(cm_df2, annot=True, fmt='d', cmap='magma')
        plt.title('Aggregated confusion matrix counts per k (tn,fp,fn,tp)')
        plt.tight_layout()
        outp = summary_dir / 'confusion_counts_per_k_heatmap.png'
        plt.savefig(outp, dpi=200)
        plt.close()
        print(f"Saved: {outp}")

# 3) Feature selection frequency (if we have selected_features_per_k.csv or heatmap)
sel_csv = results_cpu / 'selected_features_per_k.csv'
sel_heat = results_cpu / 'feature_selection_freq_heatmap.png'
if sel_csv.exists():
    df_sel = pd.read_csv(sel_csv)
    # expand to counts
    feat_counts = {}
    for _, row in df_sel.iterrows():
        feats = str(row.get('selected_features','')).split(';') if pd.notna(row.get('selected_features','')) else []
        for f in feats:
            if f:
                feat_counts[f] = feat_counts.get(f,0)+1
    if feat_counts:
        fc = pd.Series(feat_counts).sort_values(ascending=False)
        plt.figure(figsize=(8, max(4, len(fc)*0.25)))
        sns.barplot(x=fc.values, y=fc.index)
        plt.xlabel('Selection count across ks')
        plt.title('Feature selection frequency (top features)')
        plt.tight_layout()
        outp = summary_dir / 'feature_selection_frequency_bar.png'
        plt.savefig(outp, dpi=200)
        plt.close()
        print(f"Saved: {outp}")
    # copy original csv
    shutil.copy2(sel_csv, summary_dir / sel_csv.name)

elif sel_heat.exists():
    shutil.copy2(sel_heat, summary_dir / sel_heat.name)

# 4) Copy existing summary images (svc_feature_size_pearson.png, svc_feature_size_perf.png, svc_cv_performance_summary.png, cm_svc_10fold.png etc.) already copied earlier.

# 5) Create a multi-panel infographic combining key plots if available
panels = []
# prefer the accuracy/f1 summary and feature selection frequency
acc_f1 = summary_dir / 'svc_feature_size_accuracy_f1_summary.png'
fs_freq = summary_dir / 'feature_selection_frequency_bar.png'
if acc_f1.exists() and fs_freq.exists():
    from PIL import Image
    a = Image.open(acc_f1)
    b = Image.open(fs_freq)
    # create combined width = max widths, height = sum
    w = max(a.width, b.width)
    h = a.height + b.height + 20
    combo = Image.new('RGB', (w, h), (255,255,255))
    combo.paste(a, (0,0))
    combo.paste(b, (0, a.height + 10))
    combo_path = summary_dir / 'infographic_metrics_and_selection.png'
    combo.save(combo_path)
    print(f"Saved combined infographic: {combo_path}")

print('\nSummary directory contents:')
for p in sorted(summary_dir.iterdir()):
    print(p.name)

print('\nCollection complete.')
