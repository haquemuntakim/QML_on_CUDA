import os, glob
import pandas as pd

ROOT = os.path.dirname(__file__)
SUMMARY = os.path.normpath(os.path.join(ROOT, '..', 'results_summary_auto_20251128_152623'))
OUT = os.path.join(SUMMARY, 'model_summary_table.csv')

patterns = {
    'SVC': 'svc_k_*_folds_per_fold.csv',
    'Pegasos': 'pegasos_k_*_folds_per_fold.csv',
    'QSVC-ZZ': 'qsvc_zz_k_*_folds_per_fold.csv',
    'QSVC-Pauli': 'qsvc_pauli_k_*_folds_per_fold.csv'
}

def read_and_label(pattern, model_name):
    files = sorted(glob.glob(os.path.join(SUMMARY, pattern)))
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df['model'] = model_name
            dfs.append(df)
        except Exception:
            continue
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

dfs = [read_and_label(pat, name) for name, pat in patterns.items()]
all_df = pd.concat([d for d in dfs if not d.empty], ignore_index=True)

if all_df.empty:
    print('No per-fold CSVs found to aggregate.')
else:
    metrics = ['accuracy','precision','recall','f1']
    agg = all_df.groupby(['model','k'])[metrics].agg(['mean','std','count'])
    # flatten columns
    agg.columns = ['_'.join(col).strip() for col in agg.columns.values]
    agg = agg.reset_index()
    agg.to_csv(OUT, index=False)
    print('Wrote', OUT)
