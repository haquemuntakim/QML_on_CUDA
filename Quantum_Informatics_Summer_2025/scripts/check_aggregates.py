import os, glob
import pandas as pd

SUMMARY = os.path.join(os.path.dirname(__file__), '..', 'results_summary_auto_20251128_152623')
SUMMARY = os.path.normpath(SUMMARY)

def read(pattern):
    files = sorted(glob.glob(os.path.join(SUMMARY, pattern)))
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            # if model not present, infer from filename
            if 'model' not in df.columns:
                if 'qsvc_pauli' in os.path.basename(f):
                    df['model'] = 'QSVC-Pauli'
                elif 'qsvc_zz' in os.path.basename(f):
                    df['model'] = 'QSVC-ZZ'
                elif 'pegasos' in os.path.basename(f):
                    df['model'] = 'Pegasos'
                elif 'svc' in os.path.basename(f):
                    df['model'] = 'SVC'
            dfs.append(df)
        except Exception as e:
            print('Failed reading', f, e)
    if not dfs:
        print('No files for', pattern)
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)

svc = read('svc_k_*_folds_per_fold.csv')
peg = read('pegasos_k_*_folds_per_fold.csv')
zz = read('qsvc_zz_k_*_folds_per_fold.csv')
pauli = read('qsvc_pauli_k_*_folds_per_fold.csv')

all_df = pd.concat([d for d in [svc, peg, zz, pauli] if not d.empty], ignore_index=True)

print('Unique models in combined DF:', all_df['model'].unique() if 'model' in all_df.columns else 'no model column')
print('\nCounts by model:')
print(all_df['model'].value_counts() if 'model' in all_df.columns else 'no model column')

print('\nSample aggregated means (model,k -> mean f1):')
if not all_df.empty:
    agg = all_df.groupby(['model','k']).agg({'f1':'mean'})
    print(agg)
else:
    print('Empty aggregated df')
