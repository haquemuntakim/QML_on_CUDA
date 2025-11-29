import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nbformat

# Configuration
ROOT = os.path.dirname(os.path.dirname(__file__))
NOTEBOOK = os.path.join(ROOT, 'svc_qsvc_pegasos_clean_comparison.ipynb')
SUMMARY = os.path.join(ROOT, 'results_summary_auto_20251128_152623')

os.makedirs(SUMMARY, exist_ok=True)

def read_model_folds(pattern):
    files = sorted(glob.glob(os.path.join(SUMMARY, pattern)))
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
            frames.append(df)
        except Exception:
            continue
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()

def build_aggregates():
    svc = read_model_folds('svc_k_*_folds_per_fold.csv')
    peg = read_model_folds('pegasos_k_*_folds_per_fold.csv')
    zz = read_model_folds('qsvc_zz_k_*_folds_per_fold.csv')
    pauli = read_model_folds('qsvc_pauli_k_*_folds_per_fold.csv')

    # Ensure model column
    for df, name in [(svc,'SVC'), (peg,'Pegasos'), (zz,'QSVC-ZZ'), (pauli,'QSVC-Pauli')]:
        if not df.empty:
            if 'model' not in df.columns:
                df['model'] = name

    all_df = pd.concat([d for d in [svc, peg, zz, pauli] if not d.empty], ignore_index=True)
    return all_df

def plot_accuracy_f1(all_df):
    out_acc = os.path.join(SUMMARY, 'accuracy_vs_k.png')
    out_f1 = os.path.join(SUMMARY, 'f1_vs_k.png')

    if all_df.empty:
        return None, None

    agg = all_df.groupby(['model','k']).agg({'accuracy':['mean','std'], 'f1':['mean','std']})
    agg.columns = ['_'.join(col).strip() for col in agg.columns.values]
    agg = agg.reset_index()

    plt.figure(figsize=(8,5))
    sns.lineplot(data=agg, x='k', y='accuracy_mean', hue='model', marker='o')
    for _, row in agg.iterrows():
        plt.fill_between([row['k']], row['accuracy_mean'] - (row['accuracy_std'] if pd.notna(row['accuracy_std']) else 0),
                         row['accuracy_mean'] + (row['accuracy_std'] if pd.notna(row['accuracy_std']) else 0), alpha=0.15)
    plt.title('Accuracy vs k')
    plt.savefig(out_acc, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8,5))
    sns.lineplot(data=agg, x='k', y='f1_mean', hue='model', marker='o')
    for _, row in agg.iterrows():
        plt.fill_between([row['k']], row['f1_mean'] - (row['f1_std'] if pd.notna(row['f1_std']) else 0),
                         row['f1_mean'] + (row['f1_std'] if pd.notna(row['f1_std']) else 0), alpha=0.15)
    plt.title('F1 vs k')
    plt.savefig(out_f1, bbox_inches='tight')
    plt.close()
    return out_acc, out_f1

def plot_f1_boxplots(all_df):
    out = os.path.join(SUMMARY, 'f1_boxplots_by_model.png')
    if all_df.empty:
        return None
    plt.figure(figsize=(10,6))
    sns.boxplot(data=all_df, x='k', y='f1', hue='model')
    plt.title('Per-fold F1 by k and model')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    return out

def append_cells_to_notebook(images):
    try:
        nb = nbformat.read(NOTEBOOK, as_version=4)
    except Exception as e:
        print('Failed to read notebook:', e)
        return False

    md_source = ["## Auto-generated summary (QSVC + SVC + Pegasos)"]
    nb['cells'].append(nbformat.v4.new_markdown_cell('\n'.join(md_source)))

    for title, img in images.items():
        if img is None:
            continue
        rel = os.path.relpath(img, os.path.dirname(NOTEBOOK)).replace('\\', '/')
        md = f"### {title}\n![]({rel})"
        nb['cells'].append(nbformat.v4.new_markdown_cell(md))

    nbformat.write(nb, NOTEBOOK)
    return True

def main():
    all_df = build_aggregates()
    acc_img, f1_img = plot_accuracy_f1(all_df)
    box_img = plot_f1_boxplots(all_df)
    images = {'Accuracy vs k': acc_img, 'F1 vs k': f1_img, 'Per-fold F1 boxplots': box_img}
    ok = append_cells_to_notebook(images)
    if ok:
        print('Notebook updated and plots saved to', SUMMARY)
    else:
        print('Notebook update failed')

if __name__ == '__main__':
    main()
