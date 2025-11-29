import os, glob
import pandas as pd
import matplotlib.pyplot as plt

SUMMARY = os.path.join(os.path.dirname(__file__), '..', 'results_summary_auto_20251128_152623')
SUMMARY = os.path.normpath(SUMMARY)

def read_all():
    pats = ['svc_k_*_folds_per_fold.csv', 'pegasos_k_*_folds_per_fold.csv',
            'qsvc_zz_k_*_folds_per_fold.csv', 'qsvc_pauli_k_*_folds_per_fold.csv']
    dfs = []
    for pat in pats:
        for f in sorted(glob.glob(os.path.join(SUMMARY, pat))):
            try:
                df = pd.read_csv(f)
                if 'model' not in df.columns:
                    if 'qsvc_pauli' in f:
                        df['model'] = 'QSVC-Pauli'
                    elif 'qsvc_zz' in f:
                        df['model'] = 'QSVC-ZZ'
                    elif 'pegasos' in f:
                        df['model'] = 'Pegasos'
                    else:
                        df['model'] = 'SVC'
                dfs.append(df)
            except Exception:
                continue
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)

def plot_styled(all_df):
    out_acc = os.path.join(SUMMARY, 'accuracy_vs_k.png')
    out_f1 = os.path.join(SUMMARY, 'f1_vs_k.png')

    if all_df.empty:
        print('No data')
        return

    agg = all_df.groupby(['model','k']).agg({'accuracy':'mean','f1':'mean'}).reset_index()
    models = agg['model'].unique()
    styles = {
        'SVC': ('o','-'),
        'Pegasos': ('s','--'),
        'QSVC-ZZ': ('^','-.'),
        'QSVC-Pauli': ('v',':')
    }

    plt.figure(figsize=(8,5))
    for m in models:
        sub = agg[agg['model']==m]
        marker, ls = styles.get(m, ('o','-'))
        plt.plot(sub['k'], sub['accuracy'], marker=marker, linestyle=ls, label=m)
    plt.xlabel('k')
    plt.ylabel('Accuracy (mean)')
    plt.title('Accuracy vs k (styled)')
    plt.legend()
    plt.savefig(out_acc, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8,5))
    for m in models:
        sub = agg[agg['model']==m]
        marker, ls = styles.get(m, ('o','-'))
        plt.plot(sub['k'], sub['f1'], marker=marker, linestyle=ls, label=m)
    plt.xlabel('k')
    plt.ylabel('F1 (mean)')
    plt.title('F1 vs k (styled)')
    plt.legend()
    plt.savefig(out_f1, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    df = read_all()
    plot_styled(df)
